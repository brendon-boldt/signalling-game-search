from functools import partial
from typing import TypedDict, Generic, TypeVar, Literal

import pydantic
from optuna.trial import Trial


class GameParams(pydantic.BaseModel):
    n_values: int
    n_attributes: int
    n_epochs: int
    n_examples_per_epoch: int
    n_distractors: int
    distribution: str
    temperature: float
    mode: str
    receiver_embedding: int
    sender_embedding: int
    receiver_hidden: int
    sender_hidden: int
    receiver_cell: str
    sender_cell: str
    sender_entropy_coeff: float
    batch_size: int
    optimizer: str
    lr: float
    lr_scheduler: str
    weight_decay: float
    update_freq: int
    vocab_size: int
    max_len: int
    fp16: bool
    n_fc_layers: int = 1
    n_rnn_layers: int = 1


Num = TypeVar("Num", bound=int | float)
T = TypeVar("T", bound=int | float | str | bool)


class SearchKwargs(TypedDict, Generic[Num], total=False):
    log: bool
    step: Num


# Search = tuple[type[Num], tuple[Num, Num], SearchKwargs[Num]]
SearchInt = tuple[Literal["int"], tuple[int, int], SearchKwargs[int]]
SearchFloat = tuple[Literal["float"], tuple[float, float], SearchKwargs[float]]
SearchCat = tuple[Literal["cat"], tuple[T, ...]]


class SearchParams(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", validate_default=True)
    # It is important that some of these param names do not change since they
    # are used internally by EGG at initialization.

    n_values: SearchInt = "int", (6, 6), {"log": True}
    # Number of values for each attribute (must match data set)
    n_attributes: SearchInt = "int", (6, 6), {"log": True}
    # Number of attributes in Sender input
    n_distractors: SearchInt = "int", (7, 7), {"log": True}

    distribution: SearchCat = "cat", ("Uniform",)

    n_epochs: SearchInt = "int", (50, 50), {"log": True}
    n_examples_per_epoch: SearchInt = "int", (10_000, 10_000), {"log": True}
    temperature: SearchFloat = "float", (1, 1), {"log": True}
    # Only relevant for GS mode
    mode: SearchCat[str] = "cat", ("gs",)
    # Selects whether Reinforce or Gumbel-Softmax relaxation is used for
    # training {rf, gs}; original default rf
    receiver_embedding: SearchInt = "int", (10, 10), {"log": True}
    # Output dimensionality of the layer that embeds the message symbols for
    # Receiver
    sender_embedding: SearchInt = "int", (10, 10), {"log": True}
    # Output dimensionality of the layer that embeds symbols produced at
    # previous step in Sender
    receiver_hidden: SearchInt = "int", (10, 10), {"log": True}
    # Size of the hidden layer of Receiver
    sender_hidden: SearchInt = "int", (10, 10), {"log": True}
    # Size of the hidden layer of Sender
    receiver_cell: SearchCat = "cat", ("gru",)
    # Type of the cell used for Receiver {rnn, gru, lstm}; original default:
    # rnn
    sender_cell: SearchCat = "cat", ("gru",)
    # Type of the cell used for Sender {rnn, gru, lstm}; original default: rnn
    sender_entropy_coeff: SearchFloat = "float", (1e-1, 1e-1), {"log": True}
    # Reinforce entropy regularization coefficient for Sender, only relevant in
    # Reinforce (rf) mode

    batch_size: SearchInt = "int", (32, 32), {"log": True}
    optimizer: SearchCat = "cat", ("AdamW",)
    weight_decay: SearchFloat = "float", (1e-20, 1e-20), {"log": True}

    lr: SearchFloat = "float", (1e-2, 1e-2), {"log": True}
    update_freq: SearchInt = "int", (1, 1), {"log": True}
    # Learnable weights are updated every update_freq batches
    lr_scheduler: SearchCat = "cat", ("",)

    vocab_size: SearchInt = "int", (10, 10), {"log": True}
    # Includes EoS token
    max_len: SearchInt = "int", (10, 10), {"log": True}
    # Does NOT include EoS token; original default: 1

    n_fc_layers: SearchInt = "int", (1, 1), {}
    n_rnn_layers: SearchInt = "int", (1, 1), {}

    fp16: SearchCat = "cat", (False,)

    meta_copy_param: dict[str, list[str]] = {
        "sender_embedding": ["receiver_embedding"],
        "sender_hidden": ["receiver_hidden"],
        "sender_cell": ["receiver_cell"],
    }
    # Copy value from one parameter to another to "tie" them during search

    meta_max_trials: int = 1_000_000
    meta_sampler: str = "TPESampler"
    meta_direction: str | tuple[str, ...] = "maximize"
    meta_objective: str = "entropy"
    meta_xferbench_config: str = "ClmReduced1"


class XBBase(SearchParams):
    model_config = pydantic.ConfigDict(extra="forbid", validate_default=True)

    n_values: SearchInt = "int", (7, 7), {"log": True}
    n_attributes: SearchInt = "int", (7, 7), {"log": True}
    n_distractors: SearchInt = "int", (31, 31), {"log": True}
    distribution: SearchCat = "cat", ("Uniform",)
    n_epochs: SearchInt = "int", (100, 100), {"log": True}
    n_examples_per_epoch: SearchInt = "int", (1024, 1024), {"log": True}
    temperature: SearchFloat = "float", (2, 2), {"log": True}
    mode: SearchCat[str] = "cat", ("gs",)
    receiver_embedding: SearchInt = "int", (32, 32), {"log": True}
    sender_embedding: SearchInt = "int", (32, 32), {"log": True}
    receiver_hidden: SearchInt = "int", (32, 32), {"log": True}
    sender_hidden: SearchInt = "int", (32, 32), {"log": True}
    receiver_cell: SearchCat = "cat", ("gru",)
    sender_cell: SearchCat = "cat", ("gru",)
    batch_size: SearchInt = "int", (32, 32), {"log": True}
    optimizer: SearchCat = "cat", ("AdamW",)
    weight_decay: SearchFloat = "float", (1e-9, 1e-9), {"log": True}
    lr: SearchFloat = "float", (5e-3, 5e-3), {"log": True}
    update_freq: SearchInt = "int", (1, 1), {"log": True}
    lr_scheduler: SearchCat = "cat", ("CosineAnnealingLR",)
    vocab_size: SearchInt = "int", (5000, 5000), {"log": True}
    max_len: SearchInt = "int", (15, 15), {"log": True}
    meta_max_trials: int = 1_000_000
    meta_sampler: str = "TPESampler"
    meta_direction: str | tuple[str, ...] = "minimize"
    meta_objective: str = "xferbench"


class Search1(XBBase):
    n_values: SearchInt = "int", (3, 7), {"log": True}
    n_attributes: SearchInt = "int", (3, 7), {"log": True}
    n_distractors: SearchInt = "int", (1, 127), {"log": True}
    distribution: SearchCat = "cat", ("Uniform", "RampJoint")
    temperature: SearchFloat = "float", (0.1, 10), {"log": True}
    sender_embedding: SearchInt = "int", (8, 128), {"log": True}
    sender_hidden: SearchInt = "int", (8, 128), {"log": True}
    lr: SearchFloat = "float", (5e-4, 5e-2), {"log": True}
    vocab_size: SearchInt = "int", (10, 20000), {"log": True}
    max_len: SearchInt = "int", (1, 40), {"log": True}

    meta_max_trials: int = 578


class Search2(Search1):
    n_values: SearchInt = "int", (5, 10), {"log": True}
    n_attributes: SearchInt = "int", (5, 10), {"log": True}
    distribution: SearchCat = "cat", ("Uniform",)
    temperature: SearchFloat = "float", (0.5, 4), {"log": True}
    sender_embedding: SearchInt = "int", (64, 512), {"log": True}
    sender_hidden: SearchInt = "int", (64, 512), {"log": True}
    lr: SearchFloat = "float", (5e-4, 5e-3), {"log": True}
    vocab_size: SearchInt = "int", (1000, 29990), {"log": True}
    n_epochs: SearchInt = "int", (500, 500), {"log": True}
    meta_xferbench_config: str = "ClmReduced2"

    meta_max_trials: int = 171


class Search3(Search2):
    n_epochs: SearchInt = "int", (500, 5000), {"log": True}
    meta_xferbench_config: str = "Clm"

    meta_max_trials: int = 140


class Search4(Search3):
    n_values: SearchInt = "int", (6, 6), {"log": True}
    n_attributes: SearchInt = "int", (6, 20), {"log": True}
    n_distractors: SearchInt = "int", (23, 23), {"log": True}
    temperature: SearchFloat = "float", (2, 2), {"log": True}
    sender_embedding: SearchInt = "int", (128, 128), {"log": True}
    sender_hidden: SearchInt = "int", (256, 256), {"log": True}
    lr: SearchFloat = "float", (1e-3, 3e-3), {"log": True}
    vocab_size: SearchInt = "int", (500, 29990), {"log": True}

    meta_max_trials: int = 282


class Search5r(XBBase):
    n_values: SearchInt = "int", (3, 10), {"log": True}
    n_attributes: SearchInt = "int", (4, 20), {"log": True}
    n_distractors: SearchInt = "int", (1, 127), {"log": True}
    distribution: SearchCat = "cat", ("Uniform",)
    n_epochs: SearchInt = "int", (10, 3000), {"log": True}
    temperature: SearchFloat = "float", (0.1, 10), {"log": True}
    sender_embedding: SearchInt = "int", (8, 512), {"log": True}
    sender_hidden: SearchInt = "int", (8, 512), {"log": True}
    lr: SearchFloat = "float", (5e-4, 1e-2), {"log": True}
    vocab_size: SearchInt = "int", (2, 29990), {"log": True}
    max_len: SearchInt = "int", (1, 40), {"log": True}

    meta_sampler: str = "RandomSampler"
    meta_xferbench_config: str = "Clm"
    meta_max_trials: int = 411


class Search6e(SearchParams):
    temperature: SearchFloat = "float", (2, 2), {"log": True}
    max_len: SearchInt = "int", (15, 15), {"log": True}
    mode: SearchCat[str] = "cat", ("gs",)
    n_examples_per_epoch: SearchInt = "int", (1024, 1024), {"log": True}
    batch_size: SearchInt = "int", (32, 32), {"log": True}
    weight_decay: SearchFloat = "float", (1e-10, 1e-10), {"log": True}
    n_values: SearchInt = "int", (10, 10), {"log": True}
    n_attributes: SearchInt = "int", (10, 10), {"log": True}
    sender_embedding: SearchInt = "int", (32, 32), {"log": True}
    sender_hidden: SearchInt = "int", (32, 32), {"log": True}
    lr_scheduler: SearchCat = "cat", ("CosineAnnealingLR",)
    lr: SearchFloat = "float", (2.7e-3, 2.7e-3), {"log": True}
    n_epochs: SearchInt = "int", (5000, 5000), {"log": True}
    vocab_size: SearchInt = "int", (25_000, 25_000), {"log": True}
    n_distractors: SearchInt = "int", (63, 511), {"log": True}

    meta_max_trials: int = 109


class Search7(Search4):
    n_attributes: SearchInt = "int", (11, 11), {"log": True}
    lr: SearchFloat = "float", (1.79e-3, 1.79e-3), {"log": True}
    vocab_size: SearchInt = "int", (10000, 10000), {"log": True}
    max_len: SearchInt = "int", (16, 16), {"log": True}

    n_epochs: SearchInt = "int", (1700, 4000), {"log": True}
    sender_cell: SearchCat = "cat", ("rnn", "gru", "lstm")
    n_fc_layers: SearchInt = "int", (1, 5), {}
    n_rnn_layers: SearchInt = "int", (1, 5), {}

    meta_xferbench_config: str = "ClmReduced1"
    meta_max_trials: int = 1_000_000


class TestMixin(pydantic.BaseModel):
    n_epochs: SearchInt = "int", (1, 1), {}
    n_examples_per_epoch: SearchInt = "int", (1, 1), {}
    batch_size: SearchInt = "int", (1, 1), {}
    meta_max_trials: int = 5
    meta_xferbench_config: str = "ClmReducedTest"


# Auto generate Test versions of searches.
for suffix in ["1", "2", "3", "4", "5r", "6e"]:
    base_name = f"Search{suffix}"
    base_class = locals()[base_name]
    test_name = f"Test{base_name}"
    locals()[test_name] = pydantic.create_model(
        test_name, __base__=(TestMixin, base_class)
    )


# Old config names used before refactoring for reproucibility.
class Big3(Search1):
    pass


class Big3a(Search2):
    pass


class Big3b(Search3):
    pass


class Big3c(Search4):
    pass


class Big3r(Search5r):
    pass


class Big2bd(Search6e):
    pass
