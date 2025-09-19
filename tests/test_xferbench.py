import os

from sgopt.xferbench import *

dummy_path = Path("/dev/null")


def test_xferbench() -> None:
    data = [[0] * 20] * 300
    score = get_score(data)
    assert isinstance(score, float)
