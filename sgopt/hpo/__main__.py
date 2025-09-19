import argparse

import optuna

from . import util, run
from .. import config

ap = argparse.ArgumentParser()
ap.add_argument("command", type=str)
ap.add_argument("extra_args", nargs="*", type=str)
ap.add_argument("--config", "-c", type=str)
ap.add_argument("--allow-config-change", action="store_true")
raw_args = ap.parse_args()
args = run.RunArguments(**vars(raw_args))
run.main(args)
