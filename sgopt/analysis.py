"""Contains analyses used in the paper."""

from pathlib import Path
import json
import re
from typing import Any, TypeVar, Callable
import pickle
import sys
import argparse
import os
import ast

from optuna import visualization as viz
import functools
import numpy as np
import optuna
import pandas as pd
import plotly
import plotly.express as px
import seaborn as sns
from matplotlib import pyplot as plt
import matplotlib
import scipy.stats

from .util import RunConfig
from .hpo.util import load_study
from .config import SearchParams
from . import config


out_dir = Path("analysis-output/analysis")
out_dir.mkdir(parents=True, exist_ok=True)

COL_WIDTH = 3.0
DATA_DIR = Path("data/")
HPO_DATA_DIR = DATA_DIR / "hpo"

HPO_DATA_DIR.mkdir(parents=True, exist_ok=True)


def savefig(name: str, fig: plotly.graph_objects.Figure, output_dir: Path) -> None:
    fig.write_image(output_dir / f"{name}.png")
    fig.write_html(output_dir / f"{name}.html")


def make_histograms() -> None:
    sns.set_theme()
    sns.set_context("paper", font_scale=1.0)
    matplotlib.rcParams.update(
        {
            # "figure.constrained_layout.use": True
            # "pgf.texsystem": "pdflatex",
            "font.family": "serif",
            "text.usetex": True,
            "pgf.rcfonts": False,
            "pgf.preamble": "\\usepackage{amsmath}\n\\usepackage{newtxtext,newtxmath}",
        }
    )

    base_path = Path("misc/data/corpora/")
    dss = {}
    include = [
        "zh",
        "hi",
        "fr",
        "OptXB1-IvrOmq",
        "OptXB1-d26Ald",
        "OptXB1-eM0pkS",
    ]
    for p in base_path.glob("*/corpus.jsonl"):
        if p.parents[0].name not in include:
            continue
        name = p.parents[0].name
        data = []
        TOKENS = 1_000_000
        count = 0
        with p.open() as fo:
            for i, line in enumerate(fo):
                arr = json.loads(line)
                data.append(arr)
                count += len(arr)
                if count >= TOKENS:
                    break
        dss[name] = data

    rows = []
    for k, v in dss.items():
        type_ = "Human" if len(k) == 2 else "Emergent"
        data = np.concatenate(v)
        counts = np.unique(data, return_counts=True)[1]
        counts = np.sort(counts)[::-1]
        ps = counts / counts.sum()
        for rank, p in enumerate(ps):
            rows.append((k, type_, np.log10(rank + 1), np.log10(p)))
            # rows.append((k, rank + 1, -p * np.log10(p)))
    df = pd.DataFrame(rows, columns=["dataset", "Type", "rank", "p"])
    fig = px.line(df, x="rank", y="p", color="dataset")
    fig.write_html(out_dir / "rank.html")
    fig.write_image(out_dir / "rank.png")

    mpl_fig = sns.lineplot(df, x="rank", y="p", style="Type", hue="Type", units="dataset", estimator=None, errorbar=None)
    mpl_fig.set_xlabel(r"$\log_{10}$ Rank")
    mpl_fig.set_ylabel(r"$\log_{10}$ Frequency")
    mpl_fig.figure.set_size_inches([COL_WIDTH, 2.5])

    paper_out_dir = Path(f"paper-output/")
    save_paper_figure(
        name="rank-frequency",
        fig=mpl_fig.get_figure(),
        output_dir=paper_out_dir,
    )


def get_entropy(dss: dict[str, list]) -> None:
    for k, v in dss.items():
        data = np.concatenate(v)
        counts = np.unique(data, return_counts=True)[1]
        ps = counts / counts.sum()
        entropy = -(ps * np.log2(ps)).sum()
        print(f"{k:<20s} {entropy:.2f}")


def summary(rc: RunConfig) -> bool:
    study = load_study(rc)
    optuna.storages.fail_stale_trials(study)
    print(f"=== Summary for {rc.name} ===")
    search_params = SearchParams(**study.user_attrs["search_params"])
    # print(black.format_str(repr(search_params), mode=black.FileMode()))

    trials = study.trials_dataframe()
    if len(trials) == 0:
        print("No trials found in study. Exiting.")
        return False

    print("== State count ==")
    print(trials.groupby("state").count()["number"])
    print()
    if not (trials["state"] == "COMPLETE").any():
        print("No completed trials found in study. Exiting.")
        return False

    is_mo = study._is_multi_objective()

    if not is_mo:
        print("== Best value ==")
        print(f"{study.best_value:.3f}")
        print()
    return True


def analysis(rc: RunConfig) -> None:
    study_status = summary(rc)
    if not study_status:
        return

    study = load_study(rc)
    is_mo = study._is_multi_objective()
    trials = study.trials_dataframe()
    trials = trials.loc[trials.state == "COMPLETE"]
    output_dir = Path(f"analysis-output/{rc.name}")
    output_dir.mkdir(parents=True, exist_ok=True)

    _savefig = functools.partial(savefig, output_dir=output_dir)

    if not is_mo:
        trials.insert(0, "top1pct_acc", None)
        trials["top1pct_acc"] = trials["user_attrs_quantiles"].map(
            lambda x: (np.array(x) <= 0.002).mean()
        )
        _savefig(
            "top1pct-acc-vs-score",
            px.scatter(trials, x="user_attrs_entropy_full", y="top1pct_acc"),
        )
        _savefig(
            "t1pa-vs-xferbench",
            px.scatter(trials, x="top1pct_acc", y="user_attrs_xferbench"),
        )

        _savefig("opt-history", fig=viz.plot_optimization_history(study))
        _savefig("parallel", fig=viz.plot_parallel_coordinate(study))
        _savefig("edf", optuna.visualization.plot_edf(study))
        _savefig(
            "ent-vs-score",
            px.scatter(trials, x="user_attrs_entropy", y="user_attrs_rank_score"),
        )
        _savefig(
            "ent_full-vs-score",
            px.scatter(trials, x="user_attrs_entropy_full", y="user_attrs_rank_score"),
        )
        _savefig(
            "ent-vs-acc",
            px.scatter(trials, x="user_attrs_entropy", y="user_attrs_accuracy"),
        )
        _savefig(
            "ent-vs-xb",
            px.scatter(trials, x="user_attrs_entropy", y="user_attrs_xferbench"),
        )
        _savefig(
            "ent_full-vs-xb",
            px.scatter(trials, x="user_attrs_entropy_full", y="user_attrs_xferbench"),
        )
        _savefig(
            "acc-vs-xb",
            px.scatter(trials, x="user_attrs_accuracy", y="user_attrs_xferbench"),
        )
        _savefig(
            "score-vs-xb",
            px.scatter(trials, x="user_attrs_rank_score", y="user_attrs_xferbench"),
        )
    else:
        _savefig(
            "pareto",
            viz.plot_pareto_front(
                study,
                target_names=["entropy", "log time_cost"],
                targets=lambda t: (t.values[0], np.log10(t.values[1])),
            ),
        )

    _savefig("importances", optuna.visualization.plot_param_importances(study))

    def _slice(key: str) -> None:
        _savefig(
            f"slice-{key}",
            viz.plot_slice(study, target_name=key, target=lambda t: t.user_attrs[key]),
        )

    _slice("entropy")
    _slice("time_cost")
    _slice("rank_score")
    _slice("accuracy")
    _slice("xferbench")


def save_paper_figure(
    name: str,
    fig: matplotlib.figure.Figure,
    output_dir: Path,
    tight: bool = True,
    pdf: bool = False,
) -> None:
    if tight:
        fig.tight_layout(pad=0.0)
    fig.savefig(output_dir / f"{name}.png")
    plt.close()
    if pdf:
        fig.savefig(output_dir / f"{name}.pdf")
        plt.close()
    else:
        try:
            matplotlib.use("pgf")
            fig.savefig(output_dir / f"{name}.pgf")
            plt.close()
        except RuntimeError as e:
            pass
        matplotlib.use("agg")


def entropy_scatter(output_dir: Path) -> None:
    trials_3r = get_trials("Search5r")
    trials_3c = get_trials("Search4")

    xb_elcc_df = pd.read_csv("data/elcc-synth-xb-da.csv")
    xb_elcc_df = xb_elcc_df.loc[xb_elcc_df["type"].isin(["human", "synthetic"])]
    xb_elcc_df.rename(
        inplace=True,
        columns={
            "score": "xferbench",
            "1-gram Entropy": "entropy",
            "type": "source",
        },
    )

    trials_df = pd.concat([trials_3c, trials_3r]).reset_index()
    trials_df["source"] = "emergent"
    trials_df.rename(
        inplace=True,
        columns={
            "user_attrs_xferbench": "xferbench",
            "user_attrs_entropy": "entropy",
        },
    )

    df = pd.concat([xb_elcc_df, trials_df])
    df.reset_index(inplace=True)

    df.sort_values(
        by="source",
        inplace=True,
        key=lambda s: s.map(["emergent", "synthetic", "human"].index),
    )
    df["source"] = df["source"].replace(
        {
            "human": "Human",
            "synthetic": "Synthetic",
            "emergent": "Emergent",
        }
    )

    matplotlib.use("agg")
    plot = sns.scatterplot(
        df,
        x="entropy",
        y="xferbench",
        alpha=0.5,
        hue="source",
        style="source",
        # markers={"TPE": "D", "Random": "o"},
    )
    plot.figure.set_size_inches([COL_WIDTH, 2.5])
    plt.plot([0, 12.5], [5.91, 5.66], alpha=0.5, color="gray", linestyle="dashed")
    plt.ylabel("XferBench-da")
    plt.xlabel("Entropy (bits)")
    plot.axes.legend(
        title=None, loc="lower left", prop={"size": 8}, borderpad=0.3, handletextpad=0.3
    )
    save_paper_figure("ent-vs-xb", plot.get_figure(), output_dir)


def success_scatters(output_dir: Path) -> None:
    trials = get_trials("Search5r")
    trials = trials.loc[trials.state == "COMPLETE"]

    def f(x):
        arr = np.array(ast.literal_eval(x))
        return (arr <= 0.01).mean()

    trials["top1pct_acc"] = trials["user_attrs_quantiles"].map(f)

    var_pairs = [
        ("user_attrs_entropy", "top1pct_acc"),
        ("user_attrs_entropy", "user_attrs_xferbench"),
        ("top1pct_acc", "user_attrs_xferbench"),
    ]
    for xv, yv in var_pairs:
        results = scipy.stats.linregress(trials[xv], trials[yv])
        print(f"{xv:<22} vs {yv:<22}: {results.rvalue ** 1:+.2f}")

    plot = sns.scatterplot(
        trials,
        x="user_attrs_entropy",
        y="top1pct_acc",
        alpha=0.5,
    )
    plot.figure.set_size_inches([COL_WIDTH, 1.8])
    plt.ylabel("Top 1\\% Accuracy")
    plt.xlabel("Entropy (bits)")
    save_paper_figure("ent-vs-acc", plot.get_figure(), output_dir)
    plt.close()

    plot = sns.scatterplot(
        trials,
        y="user_attrs_xferbench",
        x="top1pct_acc",
        alpha=0.5,
    )
    # plt.ylim([None, 6.03])
    plot.figure.set_size_inches([COL_WIDTH, 2.0])
    plt.ylabel("XferBench-da")
    plt.xlabel("Top 1% Accuracy")
    save_paper_figure("acc-vs-xb", plot.get_figure(), output_dir)


def xferbench_bar(output_dir: Path) -> None:
    rows = []
    for path in Path("data/xferbench").glob("*.json"):
        with path.open() as fo:
            data = json.load(fo)
        name, run_id = path.stem.split("_")
        match name:
            case x if x[:3] == "Big":
                _type = "HPO"
            case "Yao+" | "Mu+" | "EC-at-scale":
                _type = "ELCC"
            case _:
                _type = "Human"
        rows.append((name, _type, run_id, data["score"]))
    df = pd.DataFrame(rows, columns=["name", "Type", "run", "score"])

    names = {
        "zh": "Mandarin",
        "ar": "Arabic",
        "fr": "French",
        "hi": "Hindi",
        "Big3c-z3yvVZ": "XB 1",
        "Big3c-TfrjLW": "XB 2",
        "Big3c-CI28pu": "XB 3",
        "Big2bd-BkTF9A": "Entropy 1",
        "Big2bd-PGkCck": "Entropy 2",
        "Big2bd-dgPUzm": "Entropy 3",
        "Yao+": "Yao+",
        "Mu+": "Mu+",
        "EC-at-scale": "Chaabouni+",
    }
    df["key"] = df["name"].map(list(names).index)
    df = df.sort_values("key")
    df.replace(inplace=True, to_replace={"name": names})

    matplotlib.use("agg")
    plot = sns.catplot(
        df,
        x="name",
        y="score",
        hue="Type",
        jitter=False,
        marker="D",
        alpha=0.5,
        aspect=0.82,
        height=2.7,
    )
    plt.legend([], [], frameon=True)
    plot._legend.remove()
    plot.axes[0, 0].legend(title=None, loc="lower right", prop={"size": 8})
    plt.xlabel("Language")
    plt.ylabel("XferBench")
    plt.xticks(rotation=45, ha="right", rotation_mode="anchor")
    save_paper_figure("xb-bar", plot._figure, output_dir)


def hpo_examples(output_dir: Path) -> None:
    trial_list = [get_trials(x) for x in ("Search1", "Search2", "Search3")]

    for i, ts in enumerate(trial_list):
        ts = ts.loc[ts.state == "COMPLETE"]
        xb = ts["user_attrs_xferbench"]
        ts.insert(0, "yval", None)
        ts.insert(0, "xval", None)
        ts.insert(0, "param", None)
        ts.loc[:, "yval"] = (xb - xb.min()) / (xb.max() - xb.min())
        ts = ts.loc[ts.yval < 0.8]
        trial_list[i] = ts.loc[ts.state == "COMPLETE"]

    trials_3, trials_3a, trials_3b = trial_list

    trials_3["xval"] = trials_3["params_temperature"]
    trials_3["param"] = 0
    trials_3_copy = trials_3.copy()
    trials_3_copy["xval"] = trials_3_copy["params_vocab_size"]
    trials_3_copy["param"] = 1
    trials_3b["xval"] = trials_3b["params_sender_hidden"]
    trials_3b.loc[:, "param"] = 2
    trials_3a["xval"] = trials_3a["params_vocab_size"]
    trials_3a["param"] = 3
    all_trials = pd.concat([trials_3, trials_3a, trials_3b, trials_3_copy])

    matplotlib.use("agg")
    plot = sns.lmplot(
        all_trials,
        x="xval",
        y="yval",
        col="param",
        col_order=range(4),
        fit_reg=False,
        facet_kws=dict(
            sharex=False,
        ),
        scatter_kws=dict(
            alpha=0.5,
            s=4,
        ),
        height=2,
        aspect=0.75,
    )
    metadatas = [
        ("(a) S1, Temperature", 10),
        ("(b) S1, Vocab Size", 10),
        ("(c) S3, Hidden Size", 2),
        ("(d) S2, Vocab Size", 10),
    ]
    for md, ax in zip(metadatas, plot.axes[0, :]):
        ax.set_xscale("log", base=md[1])
        ax.set_title("")
        ax.set_xlabel(md[0])
        ax.set_ylabel("XferBench-da*")
        ax.set_yticks([])
    save_paper_figure("hpo-slice", plot._figure, output_dir)


def slices(output_dir: Path) -> None:
    trial_list = [get_trials(x) for x in ("Search1", "Search2", "Search3", "Search4", "Search7")]

    for i, ts in enumerate(trial_list):
        df = ts.loc[ts.state == "COMPLETE"]
        cat_vars = {}
        for col in ["params_distribution", "params_sender_cell"]:
            if col in df:
                sr = df[col]
                vals = sr.unique().tolist()
                cat_vars[col] = vals
                df = df.assign(**{col: sr.map(vals.index)})
        param_cols = df.filter(regex="^params_").columns.tolist()
        df = df.melt(
            id_vars=["number", "user_attrs_xferbench"],
            value_vars=param_cols,
            value_name="param_value",
        )
        plot = sns.lmplot(
            df,
            col_wrap=4,
            y="user_attrs_xferbench",
            x="param_value",
            col="variable",
            fit_reg=False,
            facet_kws=dict(
                sharex=False,
            ),
            scatter_kws=dict(
                alpha=0.5,
                s=4,
            ),
            height=2,
            aspect=0.78,
        )

        every_sub = {"subs": np.arange(1, 10) / 10}
        n_epochs_extra = {"subs": [0.2, 0.4]} if i == 4 else {}
        mds: dict[str, dict] = {
            "distribution": {"name": "Distribution"},
            "lr": {"name": "Learning rate", "subs": [1]},
            "max_len": {"name": "Message length"},
            "n_attributes": {"name": "$n$ attributes", **every_sub},
            "n_distractors": {"name": "$n$ distractors", "no_minor": True},
            "n_values": {"name": "$n$ values", **every_sub},
            "sender_embedding": {"name": "Embedding size"},
            "sender_hidden": {"name": "Hidden size"},
            "temperature": {"name": "Temperature"},
            "vocab_size": {"name": "Vocab size", "subs": [1]},
            "n_epochs": {"name": "$n$ epochs", **n_epochs_extra},
            "n_fc_layers": {"name": "$n$ FC layers"},
            "n_rnn_layers": {"name": "$n$ RNN layers"},
            "sender_cell": {"name": "RNN type"},
        }
        mds = {"params_" + k: v for k, v in mds.items()}
        for name, ax in zip(plot.col_names, plot.axes):
            md = mds[name]
            if name in cat_vars:
                vals = cat_vars[name]
                if col == "params_sender_cell":
                    vals = [x.upper() for x in vals]
                ax.set_xticks(list(range(len(vals))))
                ax.set_xticklabels(vals)
            else:
                ax.set_xscale("log", base=10)
                subs = md.get("subs", [0.3, 1.0])
                locator = matplotlib.ticker.LogLocator(base=10, subs=subs)
                ax.xaxis.set_major_locator(locator)
                ax.xaxis.set_major_formatter("{x:g}")
                ax.xaxis.set_minor_formatter("")

            ax.set_xlabel(md["name"])
            if i in [0, 4]:
                ax.set_ylabel("XferBench-da, small")
            elif i == 1:
                ax.set_ylabel("XferBench-da, medium")
            else:
                ax.set_ylabel("XferBench-da")
            ax.set_title(None)
        plot.figure.subplots_adjust(hspace=0.4)
        save_paper_figure(
            f"slices-{i}", plot._figure, output_dir, tight=False, pdf=True
        )


def create_synth_df() -> None:
    out_path = Path("data/elcc-synth-xb-da.csv.new")

    records = []
    for path in Path("xferbench/save-clm/").glob("*/results.json"):
        match = re.match(
            r"^xferbench-([-a-z]+)_(.*)_seed-([0-9]+)$", path.parents[0].stem
        )
        if match is None:
            continue
        system = match[1]
        variant = match[2]
        run_id = match[3]
        if system not in ("unigram", "dyck", "shuffle-dyck", "concat"):
            continue
        with path.open() as fo:
            results = json.load(fo)
        records.append(
            {
                "system": system,
                "variant": variant,
                "run_id": run_id,
                "type": "synthetic",
                "1-gram Entropy": results["analysis"]["1-gram Entropy"],
                "score": results["by_target"]["da"],
            }
        )
    df = pd.DataFrame.from_records(records)
    df.to_csv(out_path)


def paper() -> None:
    sns.set_theme()
    sns.set_context("paper", font_scale=1.0)
    matplotlib.rcParams.update(
        {
            # "figure.constrained_layout.use": True
            # "pgf.texsystem": "pdflatex",
            "font.family": "serif",
            # "text.usetex": True,
            "pgf.rcfonts": False,
        }
    )
    output_dir = Path(f"paper-output/")
    output_dir.mkdir(parents=True, exist_ok=True)

    entropy_scatter(output_dir)
    xferbench_bar(output_dir)
    success_scatters(output_dir)
    hpo_examples(output_dir)
    slices(output_dir)


def fail_summary(rc: RunConfig) -> None:
    study = load_study(rc)
    print(f"=== Summary for {rc.name} ===")
    trials = study.trials_dataframe()
    print(trials.groupby("state").count()["number"])
    print()

    output_dir = Path(f"analysis-output/{rc.name}")
    output_dir.mkdir(parents=True, exist_ok=True)

    target_names = "Vocab Size", "Max Length", "n Distractors"

    _savefig = functools.partial(savefig, output_dir=output_dir)

    _savefig(
        "parallel",
        fig=viz.plot_parallel_coordinate(
            study,
            target=lambda t: t.values[0] < 1e-10,
        ),
    )


def get_trials(cfg_name: str) -> pd.DataFrame:
    return pd.read_csv(HPO_DATA_DIR / f"{cfg_name}.csv")


def export() -> None:
    """Export the run results from the database to CSV files."""
    cfgs = [
        config.Search1,
        config.Search2,
        config.Search3,
        config.Search4,
        config.Search5r,
        config.Search6e,
        config.Search7,
    ]
    for cfg in cfgs:
        if os.environ.get("SGOPT_REPRO_TEST", 0):
            cfg = getattr(config, "Test" + cfg.__name__)
        study = load_study(
            RunConfig(
                search_params=cfg(),
                name=cfg.__name__,
            )
        )
        df = study.trials_dataframe()
        df.to_csv(HPO_DATA_DIR / f"{cfg.__name__}.csv")


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("command", type=str, choices=["paper", "export", "synth-df", "histogram"])
    return p.parse_args()


def main() -> None:
    args = get_args()
    match args.command:
        case "export":
            export()
        case "paper":
            paper()
        case "synth-df":
            create_synth_df()
        case "histogram":
            make_histograms()


if __name__ == "__main__":
    main()
    print("Done.")
