"""Interface to XferBench metric."""

from pathlib import Path
import os
import subprocess
import tempfile
import sys
import time

from . import util
from . import config


def get_score(
    search_params: config.SearchParams,
    input_data: list[list[int]],
) -> float:
    python_exe = os.environ["XFERBENCH_PYTHON_EXE"]
    result_ctx = lambda: tempfile.NamedTemporaryFile(mode="r", delete_on_close=False)
    input_ctx = lambda: tempfile.NamedTemporaryFile(mode="w+", delete_on_close=False)
    with result_ctx() as result_fo, input_ctx() as input_fo:
        util.write_corpus(input_data, Path(input_fo.name))
        # Uncomment if needed for slow NFS.
        # time.sleep(10)
        # fmt: off
        cmd: list[str | Path] = [
            python_exe,
            "-m", "xferbench",
            "benchmark_reduced",
            "--source", input_fo.name,
            "--result-path", result_fo.name,
            "--base-path", "./xferbench",
            "--config", search_params.meta_xferbench_config,
        ]
        # fmt: on
        env = {"PYTHONPATH": "./xferbench"}
        result = subprocess.run(cmd, capture_output=True, env=env)

        if result.returncode != 0:
            err = result.stderr.decode()
            raise ValueError(
                f"The XferBench subprocess failed with the following:\n{err}"
            )
        score = float(result_fo.read())
    return score
