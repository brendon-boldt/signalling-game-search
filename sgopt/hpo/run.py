from typing import Callable, Any
import functools
import sys
from pathlib import Path
import tempfile
import json
import random
import os

import optuna
import torch
import numpy as np

from ..game import play
from ..config import GameParams, SearchParams
from .. import config
from . import util as hpo_util
from ..util import write_corpus, RunConfig, RunArguments, build_game_params
from .util import load_study
from .. import xferbench
from ..analysis import analysis, summary

EXIT_MAX_TRIALS = 10
ARTIFIACT_DIR = Path("artifacts")
CORPUS_BASE_DIR = Path("corpora")


def _is_repro_test() -> bool:
    return bool(os.environ.get("SGOPT_REPRO_TEST", 0))


def run(rc: RunConfig) -> None:
    study = load_study(rc)

    def objective(trial: optuna.trial.Trial) -> float:
        game_params = build_game_params(trial, rc.search_params)
        try:
            result = play.main(game_params)
        except Exception as e:
            raise optuna.TrialPruned(f"Trial pruned due to:{e}")
        for k, v in result.dict().items():
            if k in ["game_model"]:
                continue
            trial.set_user_attr(k, v)
        trial.set_user_attr("game_params", game_params.dict())

        ARTIFIACT_DIR.mkdir(parents=True, exist_ok=True)
        assert result.game_model
        with tempfile.NamedTemporaryFile(delete_on_close=False) as fo:
            torch.save(result.game_model.state_dict(), fo)
            game_state_dict_artifact_id = optuna.artifacts.upload_artifact(
                artifact_store=get_artifact_store(),
                file_path=fo.name,
                study_or_trial=trial,
                mimetype="application/zip",
            )
        trial.set_user_attr("game_state_dict_artifact_id", game_state_dict_artifact_id)

        match rc.search_params.meta_objective:
            case "entropy":
                return result.entropy
            case "xferbench":
                corpus_size = 16_000_000 if not _is_repro_test() else 15_000
                game_state_dict = result.game_model.state_dict()
                corpus = play.generate_corpus(game_params, game_state_dict, corpus_size)
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                xferbench_score = xferbench.get_score(rc.search_params, corpus)
                trial.set_user_attr("xferbench", xferbench_score)
                return xferbench_score
            case _:
                raise ValueError()

    while True:
        successful_trials = len(
            [None for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        )
        if successful_trials >= rc.search_params.meta_max_trials:
            print("Max trials reached. Exiting.")
            sys.exit(EXIT_MAX_TRIALS)
        study.optimize(objective, n_trials=1)


def get_state_dict(trial: optuna.trial.FrozenTrial) -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpfile = tmpdir + "/state_dict"
        optuna.artifacts.download_artifact(
            artifact_store=get_artifact_store(),
            file_path=tmpfile,
            artifact_id=trial.user_attrs["game_state_dict_artifact_id"],
        )
        return torch.load(tmpfile, weights_only=True)


def set_user_attr(
    study: optuna.study.Study, trial: optuna.trial.FrozenTrial, key: str, value: Any
) -> None:
    def dummy(*args, **kwargs):
        pass

    orig = optuna.storages._base.BaseStorage.check_trial_is_updatable
    try:
        optuna.storages._base.BaseStorage.check_trial_is_updatable = dummy  # type: ignore
        study._storage.set_trial_user_attr(trial._trial_id, key, value)
    finally:
        optuna.storages._base.BaseStorage.check_trial_is_updatable = orig  # type: ignore


def compute_entropy_full(rc: RunConfig) -> None:
    study = load_study(rc)
    trials = [t for t in study.trials if t.value is not None]
    match rc.extra_args:
        case (_mod, _offset):
            mod = int(_mod)
            offset = int(_offset)
        case _:
            raise ValueError
    for i in range(offset, len(trials), mod):
        trial = trials[i]
        game_params = GameParams(**trial.user_attrs["game_params"])
        if trial.user_attrs.get("entropy_full", None) is not None:
            continue
        game_state_dict = get_state_dict(trial)
        corpus_size = 15_000_000 if not _is_repro_test() else 15_000
        corpus = play.generate_corpus(game_params, game_state_dict, corpus_size)
        arr = np.concatenate(corpus)
        counts = np.unique(arr, return_counts=True)[1]
        ps = counts / counts.sum()
        ent = -(ps * np.log2(ps)).sum()
        set_user_attr(study, trial, "entropy_full", ent)


def compute_quantiles(rc: RunConfig) -> None:
    study = load_study(rc)
    trials = [t for t in study.trials if t.value is not None]
    match rc.extra_args:
        case (_mod, _offset):
            mod = int(_mod)
            offset = int(_offset)
        case _:
            raise ValueError()
    for i in range(offset, len(trials), mod):
        trial = trials[i]
        game_params = GameParams(**trial.user_attrs["game_params"])
        if trial.user_attrs.get("quantiles", None) is not None:
            continue
        game_state_dict = get_state_dict(trial)
        quantiles = play.get_quantiles(game_params, game_state_dict, 15_000)
        set_user_attr(study, trial, "quantiles", quantiles)


def generate(rc: RunConfig) -> None:
    study = load_study(rc)
    trials = [t for t in study.trials if t.value is not None]
    if study.directions[0] == optuna.study._study_direction.StudyDirection.MAXIMIZE:
        sign = -1
    else:
        sign = 1
    trials = sorted(trials, key=lambda x: sign * x.value)  # type: ignore
    k = len(trials)
    j = 0
    match rc.extra_args:
        case ("best",):
            k = 1
        case ("top", _k, *_):
            k = int(_k)
        case ("rank", _k, *_):
            k = int(_k)
            assert k > 0, '"rank" must be greater than 0.'
            j = k - 1
        case ("long", _k, *_):
            k = int(_k)
            assert k > 0, '"rank" must be greater than 0.'
            j = k - 1
            trials = [t for t in trials if t.user_attrs["game_params"]["max_len"] >= 20]
        case ("zero-ent", *_):
            trials = [t for t in trials if t.user_attrs["entropy"] < 1e-10]
    selected = trials[j:k]
    study_dir = CORPUS_BASE_DIR / rc.name
    study_dir.mkdir(exist_ok=True, parents=True)
    with (study_dir / "search_params.json").open("w") as fo:
        json.dump(rc.search_params.dict(), fo, indent=2)
    for trial in selected:
        gp_dict = trial.user_attrs["game_params"]
        if "distribution" not in gp_dict:
            gp_dict["distribution"] = "Uniform"
        game_params = GameParams(**gp_dict)
        trial.set_user_attr("game_params", gp_dict)
        # Distinguish trials with identical hyperpameter settings (excl. random
        # seed)
        gp_hash = hpo_util.get_hash({"number": trial.number, **game_params.dict()})
        corpus_dir = study_dir / gp_hash
        corpus_dir.mkdir(exist_ok=True, parents=True)
        game_state_dict = get_state_dict(trial)

        corpus_size = 16_000_000 if not _is_repro_test() else 15_000
        corpus = play.generate_corpus(game_params, game_state_dict, corpus_size)
        with (corpus_dir / "game_params.json").open("w") as fo:
            json.dump(game_params.dict(), fo, indent=2)
        with (corpus_dir / "game_results.json").open("w") as fo:
            json.dump(trial.user_attrs, fo, indent=2)
        write_corpus(corpus, corpus_dir / "corpus.jsonl")


def get_artifact_store() -> optuna.artifacts.FileSystemArtifactStore:  # type: ignore
    return optuna.artifacts.FileSystemArtifactStore(ARTIFIACT_DIR)


def delete(rc: RunConfig) -> None:
    study = load_study(rc, should_check_config_change=False)
    storage = hpo_util.get_storage()
    artifact_store = get_artifact_store()
    for trial in study.trials:
        art_metas = optuna.artifacts.get_all_artifact_meta(trial, storage=storage)
        for art_meta in art_metas:
            artifact_store.remove(art_meta.artifact_id)
    optuna.delete_study(
        storage=storage,
        study_name=rc.name,
    )


def rename(rc: RunConfig) -> None:
    assert rc.extra_args[0]
    new_name = rc.extra_args[0]
    storage = hpo_util.get_storage()
    optuna.copy_study(
        from_study_name=rc.name,
        from_storage=storage,
        to_study_name=new_name,
        to_storage=storage,
    )
    optuna.delete_study(
        storage=storage,
        study_name=rc.name,
    )


def build_run_config(args: RunArguments) -> RunConfig:
    search_params = getattr(config, args.config)()
    return RunConfig(
        search_params=search_params,
        name=args.config,
        allow_config_change=args.allow_config_change,
        extra_args=args.extra_args,
    )


def main(args: RunArguments) -> None:
    if _is_repro_test():
        args.config = f"Test{args.config}"
    run_config = build_run_config(args)
    globals()[args.command](run_config)
