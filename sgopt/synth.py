import argparse
from typing import Any, Iterator, TypeVar, ParamSpec, Callable, Concatenate, Literal
from collections import deque, Counter
from pathlib import Path
import json
import itertools
import os

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm


BOS_TOKEN = 0
EOS_TOKEN = BOS_TOKEN + 1
N_SPECIAL_TOKENS = 2
N_TOKENS_DEFAULT = 20_000_000
if os.environ.get("SGOPT_REPRO_TEST", 0):
    N_TOKENS_DEFAULT = 20_000

P = ParamSpec("P")


def lang_gen(func: Callable[P, np.ndarray]) -> Callable[P, np.ndarray]:
    def inner(*args: Any, **kwargs: Any):
        out_dir = kwargs["out_dir"]
        out_path = out_dir / "corpus.jsonl"
        out_dir.mkdir(parents=True, exist_ok=True)
        params = {
            **func.__kwdefaults__,
            **kwargs,
            "lang": func.__name__,
        }
        with open(Path(out_dir) / "args.json", "w") as fo:
            json.dump(params, fo, default=str)
        if out_path.exists():
            return

        buffer = func(*args, **kwargs)

        with open(out_path, "w") as fo:
            for i, x in enumerate(buffer):
                if i == len(buffer) - 1:
                    s = f"{x}]"
                elif x == BOS_TOKEN:
                    s = f"[{BOS_TOKEN},"
                elif x == EOS_TOKEN:
                    s = f"{EOS_TOKEN}]\n"
                else:
                    s = f"{x},"
                fo.write(s)

    return inner


@lang_gen
def dyck(
    *,
    out_dir: Path,
    seed: int,
    open_prob: float = 0.4,
    n_tokens: int = N_TOKENS_DEFAULT,
    vocab_size: int = 30_000 - 10,
    # https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4176592/
    zm_alpha: float = 1,
    zm_beta: float = 2.7,
) -> np.ndarray:

    buffer = np.empty(n_tokens, dtype=np.int32)

    # Each open token has a corresponding close token, e.g., 100 ... 101, 232
    # ... 233; thus, we only generate probabilities for open tokens.
    n_open_tokens = vocab_size // 2 - N_SPECIAL_TOKENS
    token_probs = (np.arange(n_open_tokens) + 1 + zm_beta) ** -zm_alpha
    token_probs /= sum(token_probs)

    rng = np.random.default_rng(seed)

    open_deque: deque[int] = deque()
    open_decision = rng.random(len(buffer)) < open_prob
    samples = (
        rng.choice(n_open_tokens, len(buffer), p=token_probs) * 2 + N_SPECIAL_TOKENS
    )
    for i in range(len(buffer)):
        if len(open_deque) == 0:
            buffer[i] = BOS_TOKEN
            open_deque.append(BOS_TOKEN)
        elif open_decision[i] or buffer[i - 1] == BOS_TOKEN:
            buffer[i] = samples[i]
            open_deque.append(buffer[i])
        else:
            last_open = open_deque.pop()
            # Odd tokens are closing tokens
            buffer[i] = last_open + 1
    return buffer


@lang_gen
def shuffle_dyck(
    *,
    out_dir: Path,
    seed: int,
    open_prob: float = 0.4,
    n_tokens: int = N_TOKENS_DEFAULT,
    vocab_size: int = 30_000 - 10,
    # https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4176592/
    zm_alpha: float = 1,
    zm_beta: float = 2.7,
) -> np.ndarray:

    buffer = np.empty(n_tokens, dtype=np.int32)

    # Each open token has a corresponding close token, e.g., 100 ... 101, 232
    # ... 233; thus, we only generate probabilities for open tokens.
    n_open_tokens = vocab_size // 2 - N_SPECIAL_TOKENS
    token_probs = (np.arange(n_open_tokens) + 1 + zm_beta) ** -zm_alpha
    token_probs /= sum(token_probs)

    rng = np.random.default_rng(seed)

    open_decision = rng.random(len(buffer)) < open_prob
    samples = (
        rng.choice(n_open_tokens, len(buffer), p=token_probs) * 2 + N_SPECIAL_TOKENS
    )
    shuffle_samples = rng.choice(n_open_tokens, len(buffer))
    # counter: Counter[int] = Counter()
    opened: list[int] = []

    for i in range(len(buffer)):
        if i == 0 or buffer[i - 1] == EOS_TOKEN:
            buffer[i] = BOS_TOKEN
        elif len(opened) == 0 and not buffer[i - 1] == BOS_TOKEN:
            buffer[i] = EOS_TOKEN
        elif open_decision[i] or buffer[i - 1] == BOS_TOKEN:
            buffer[i] = samples[i]
            opened.append(buffer[i])
        else:
            last_open = opened.pop(shuffle_samples[i] % len(opened))
            buffer[i] = last_open + 1
    return buffer


@lang_gen
def concat(
    *,
    out_dir: Path,
    seed: int,
    repeat_prob: float = 0.5,
    n_classes: int = 10,
    n_tokens: int = N_TOKENS_DEFAULT,
    vocab_size: int = 30_000 - 10,
    # https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4176592/
    zm_alpha: float = 1,
    zm_beta: float = 2.7,
) -> np.ndarray:

    buffer = np.empty(n_tokens, dtype=np.int32)
    rng = np.random.default_rng(seed)

    __ = np.newaxis
    unique_tokens = vocab_size - N_SPECIAL_TOKENS
    token_probs = (np.arange(unique_tokens) + 1 + zm_beta) ** -zm_alpha

    all_populated = False
    while not all_populated:
        token_classes = rng.choice(n_classes, unique_tokens)
        class_matrix = np.arange(n_classes)[:, __] == token_classes[__, :]
        all_populated = class_matrix.sum(-1).all()

    token_probs_by_class = class_matrix * token_probs[__, :]
    token_probs_by_class /= token_probs_by_class.sum(-1, keepdims=True)

    repeat_decision = rng.random(len(buffer)) < repeat_prob

    # css = token_probs_by_class.cumsum(-1)[__]
    # tokens = np.diff(rng.random((len(buffer), 1, 1)) < css).argmax(-1)
    tokens = np.empty((len(buffer), n_classes))
    for i in range(n_classes):
        p = token_probs_by_class[i]
        tokens[:, i] = rng.choice(unique_tokens, len(buffer), p=p) + N_SPECIAL_TOKENS

    current_class = 0
    for i in range(len(buffer)):
        if i == 0 or buffer[i - 1] == EOS_TOKEN:
            buffer[i] = BOS_TOKEN
        elif current_class == n_classes:
            buffer[i] = EOS_TOKEN
            current_class = 0
        else:
            p = token_probs_by_class[current_class]
            # buffer[i] = N_SPECIAL_TOKENS + rng.choice(unique_tokens, p=p)
            buffer[i] = tokens[i, current_class]
            current_class += 1 - repeat_decision[i]
    if buffer[-1] == BOS_TOKEN:
        buffer = np.concat([buffer, [EOS_TOKEN]])  # type: ignore
    else:
        buffer[-1] = EOS_TOKEN
    return buffer


@lang_gen
def unigram(
    *,
    out_dir: Path,
    seed: int,
    stop_prob: float = 0.1,
    n_tokens: int = N_TOKENS_DEFAULT,
    vocab_size: int = 30_000 - 10,
    zm_alpha: float = 1,
    zm_beta: float = 2.7,
) -> np.ndarray:

    rng = np.random.default_rng(seed)

    unique_tokens = vocab_size - N_SPECIAL_TOKENS
    token_probs = (np.arange(unique_tokens) + 1 + zm_beta) ** -zm_alpha
    token_probs /= token_probs.sum()
    buffer = rng.choice(unique_tokens, size=n_tokens, p=token_probs) + N_SPECIAL_TOKENS

    stop = rng.random(len(buffer)) < stop_prob

    for i in range(len(buffer)):
        if i == 0 or buffer[i - 1] == EOS_TOKEN:
            buffer[i] = BOS_TOKEN
        elif stop[i]:
            buffer[i] = EOS_TOKEN
    if buffer[-1] == BOS_TOKEN:
        buffer = np.concat([buffer, [EOS_TOKEN]])
    else:
        buffer[-1] = EOS_TOKEN
    return buffer


def get_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    return ap.parse_args()


N_SEEDS = 3


def sweep_dyck(which: Literal["dyck", "shuffle-dyck"]) -> Iterator:
    # args = get_args()

    # n_tokens (5): 1k, 10k, 100k, 1m, 5m, (15M)
    # vocab_size (5): 10, 100, 1k, 5k, 10k, (30k)
    # open_prob (5): 0.2, 0.3, (0.4), 0.45, 0.5, 0.6
    # zm_alpha (5): 0, 0.25, 0.5, (1), 2, 4

    match which:
        case "dyck":
            func = dyck
        case "shuffle-dyck":
            func = shuffle_dyck

    out_path = Path(f"synth-out/{which}")
    for seed in range(N_SEEDS):
        yield delayed(func)(
            seed=seed,
            out_dir=out_path / f"default_seed-{seed}",
        )
    for n_tokens in [1e3, 1e4, 1e5, 1e6, 5e6]:
        for seed in range(N_SEEDS):
            yield delayed(func)(
                n_tokens=int(n_tokens),
                seed=seed,
                out_dir=out_path / f"n_tokens-{n_tokens:.0e}_seed-{seed}",
            )
    for vocab_size in [10, 100, 1000, 5000, 10000]:
        for seed in range(N_SEEDS):
            yield delayed(func)(
                vocab_size=vocab_size,
                seed=seed,
                out_dir=out_path / f"vocab_size-{vocab_size}_seed-{seed}",
            )
    for open_prob in [0.2, 0.3, 0.45, 0.5, 0.6]:
        if which == "shuffle-dyck" and open_prob > 0.5:
            # Computational constraints
            break
        for seed in range(N_SEEDS):
            yield delayed(func)(
                open_prob=open_prob,
                seed=seed,
                out_dir=out_path / f"open_prob-{open_prob}_seed-{seed}",
            )
    for zm_alpha in [0, 0.25, 0.5, 2, 4]:
        for seed in range(N_SEEDS):
            yield delayed(func)(
                zm_alpha=zm_alpha,
                seed=seed,
                out_dir=out_path / f"zm_alpha-{zm_alpha}_seed-{seed}",
            )


def sweep_concat() -> Iterator:
    # n_tokens (5): 1k, 10k, 100k, 1m, 5m, (15M)
    # vocab_size (5): 10, 100, 1k, 5k, 10k, (30k)
    # zm_alpha (5): 0, 0.25, 0.5, (1), 2, 4
    # n_classes (5): 0, 0.25, 0.5, (1), 2, 4
    # repeat_prob (5): 0.2, 0.3, (0.4), 0.45, 0.5, 0.6

    out_path = Path("synth-out/concat")
    for seed in range(N_SEEDS):
        yield delayed(concat)(
            seed=seed,
            out_dir=out_path / f"default_seed-{seed}",
        )
    for n_tokens in [1e3, 1e4, 1e5, 1e6, 5e6]:
        for seed in range(N_SEEDS):
            yield delayed(concat)(
                n_tokens=int(n_tokens),
                seed=seed,
                out_dir=out_path / f"n_tokens-{n_tokens:.0e}_seed-{seed}",
            )
    for vocab_size in [100, 1000, 5000, 10000]:
        for seed in range(N_SEEDS):
            yield delayed(concat)(
                vocab_size=vocab_size,
                seed=seed,
                out_dir=out_path / f"vocab_size-{vocab_size}_seed-{seed}",
            )
    for repeat_prob in [0.0, 0.2, 0.4, 0.6]:
        for seed in range(N_SEEDS):
            yield delayed(concat)(
                repeat_prob=repeat_prob,
                seed=seed,
                out_dir=out_path / f"repeat_prob-{repeat_prob}_seed-{seed}",
            )
    for n_classes in [5, 20, 40]:
        for seed in range(N_SEEDS):
            yield delayed(concat)(
                n_classes=n_classes,
                seed=seed,
                out_dir=out_path / f"n_classes-{n_classes}_seed-{seed}",
            )
    for zm_alpha in [0, 0.25, 0.5, 2, 4]:
        for seed in range(N_SEEDS):
            yield delayed(concat)(
                zm_alpha=zm_alpha,
                seed=seed,
                out_dir=out_path / f"zm_alpha-{zm_alpha}_seed-{seed}",
            )


def sweep_unigram() -> Iterator:
    out_path = Path("synth-out/unigram")
    for seed in range(N_SEEDS):
        yield delayed(unigram)(
            seed=seed,
            out_dir=out_path / f"default_seed-{seed}",
        )
    for vocab_size in [100, 1000, 5000, 10000]:
        for seed in range(N_SEEDS):
            yield delayed(unigram)(
                vocab_size=vocab_size,
                seed=seed,
                out_dir=out_path / f"vocab_size-{vocab_size}_seed-{seed}",
            )
    for stop_prob in [0.05, 0.2]:
        for seed in range(N_SEEDS):
            yield delayed(unigram)(
                stop_prob=stop_prob,
                seed=seed,
                out_dir=out_path / f"stop_prob-{stop_prob}_seed-{seed}",
            )
    for zm_alpha in [0, 0.25, 0.5, 2, 4]:
        for seed in range(N_SEEDS):
            yield delayed(unigram)(
                zm_alpha=zm_alpha,
                seed=seed,
                out_dir=out_path / f"zm_alpha-{zm_alpha}_seed-{seed}",
            )


def main() -> None:
    funcs = list(
        itertools.chain(
            sweep_unigram(),
            sweep_concat(),
            sweep_dyck("dyck"),
            sweep_dyck("shuffle-dyck"),
        )
    )
    Parallel(n_jobs=-1)(tqdm(funcs))


if __name__ == "__main__":
    main()
