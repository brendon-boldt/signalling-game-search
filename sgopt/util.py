from pathlib import Path
from typing import Callable
import json

import pydantic
import pandas as pd
import dictdiffer
import numpy as np
import black
import optuna
import numpy as np
from optuna import visualization as viz

from .config import GameParams, SearchParams


class RunArguments(pydantic.BaseModel):
    command: str
    extra_args: list[str]
    config: str
    allow_config_change: bool


class RunConfig(pydantic.BaseModel):
    search_params: SearchParams
    name: str
    extra_args: list[str] = []
    allow_config_change: bool = False


def write_corpus(corpus: list[list[int]], path: Path) -> None:
    with path.open("w") as fo:
        for line in corpus:
            s = json.dumps(line, separators=(",", ":"))
            fo.write(s)
            fo.write("\n")


def build_game_params(
    trial: optuna.trial.Trial, search_params: SearchParams
) -> GameParams:
    gparams = {}
    for key, field in search_params.model_fields.items():
        if key.startswith("meta_"):
            continue
        params = getattr(search_params, key)
        typ = params[0]
        if typ == "cat":
            vals = params[1]
            if len(vals) == 1:
                gparams[key] = vals[0]
            else:
                gparams[key] = trial.suggest_categorical(key, vals)
        else:
            typ, bounds, kwargs = getattr(search_params, key)
            if bounds[0] == bounds[1]:
                gparams[key] = bounds[0]
            else:
                suggest: Callable
                match typ:
                    case "int":
                        suggest = trial.suggest_int
                    case "float":
                        suggest = trial.suggest_float
                    case x:
                        raise ValueError(f'Could not handle search for "{x}".')
                gparams[key] = suggest(key, *bounds, **kwargs)

        for dest in search_params.meta_copy_param.get(key, []):
            gparams[dest] = gparams[key]
    game_params = GameParams(**gparams)
    return game_params
