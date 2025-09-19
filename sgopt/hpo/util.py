import hashlib
import base64
import argparse
import os

import optuna
import sqlalchemy
import dictdiffer

from ..config import GameParams, SearchParams
from ..util import RunConfig


def get_hash(d: dict) -> str:
    m = hashlib.blake2b()
    for k in sorted(d.keys()):
        m.update(bytes(str(k).encode("utf-8")))
        m.update(bytes(str(d[k]).encode("utf-8")))
    raw = base64.b64encode(m.digest()).decode()
    filtered = raw.replace("+", "").replace("/", "")
    return filtered[:6]


def get_storage() -> optuna.storages.RDBStorage:
    env = os.environ
    if "SGOPT_STORAGE_DRIVER" in env:
        with open(".dbpassword", "r") as fo:
            password = fo.read().strip()
        url = sqlalchemy.URL.create(
            env["SGOPT_STORAGE_DRIVER"],
            username=env["SGOPT_STORAGE_USERNAME"],
            password=password,
            host=env["SGOPT_STORAGE_HOST"],
            database=env["SGOPT_STORAGE_DB"],
        )
        return optuna.storages.RDBStorage(
            url.render_as_string(hide_password=False),
            heartbeat_interval=60,
        )
    else:
        return optuna.storages.RDBStorage("sqlite:///hpo.sqlite3")


def load_study(rc: RunConfig, should_check_config_change: bool = True) -> optuna.study.Study:
    sampler_class = getattr(optuna.samplers, rc.search_params.meta_sampler)
    dir_kwarg: dict
    if isinstance(rc.search_params.meta_direction, tuple):
        dir_kwarg = {"directions": rc.search_params.meta_direction}
    else:
        dir_kwarg = {"direction": rc.search_params.meta_direction}
    study = optuna.create_study(
        study_name=rc.name,
        sampler=sampler_class(),
        storage=get_storage(),
        load_if_exists=True,
        **dir_kwarg,
    )
    if should_check_config_change:
        check_config_change(rc, study)
    return study


def check_config_change(rc: RunConfig, study: optuna.study.Study) -> None:
    raw_loaded_sp = study.user_attrs.get("search_params", {})
    # Handle fact that tuples get JSON-loaded as lists
    loaded_sp = SearchParams.model_validate(raw_loaded_sp).dict()
    current_sp = rc.search_params.dict()
    diff = list(dictdiffer.diff(loaded_sp, current_sp))
    if rc.allow_config_change or len(raw_loaded_sp) == 0:
        study.set_user_attr("search_params", rc.search_params.dict())
    elif diff:
        msg = "\nThe current config differs from the loaded config as follows:\n"
        for action, path, items in diff:
            msg += f'"{action}" to path "{path}":\n'
            for item in items:
                msg += f"    {item}\n"
        msg += "If these changes are intentional, pass --allow-config-change."
        raise ValueError(msg)
