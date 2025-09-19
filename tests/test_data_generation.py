import time

import pytest

from sgopt.game import data_readers


def test_performance() -> None:
    t0 = time.perf_counter()
    # data_readers.AttValDiscriDataset(
    data_readers.RampJoint(
        n_attributes=7,
        n_values=7,
        n_distractors=2**5 - 1,
        n_examples=1000,
    )
    t1 = time.perf_counter()
    elapsed = t1 - t0
    print(f"time: {elapsed:.2f}")
