# Copyright (c) Brendon Boldt, Facebook, Inc. and its affiliates.

import argparse
from typing import Any
import time
from pathlib import Path
import io

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import egg.core as core
from egg.core import Callback, Interaction
from sgopt.game import gs_wrappers
from .architectures import DiscriReceiver, RecoReceiver, Sender
from . import data_readers
from . import GameResult
from .. import config


def init_egg(cfg: config.GameParams) -> None:
    extra_params = {"validation_freq": 0}
    cl_params = [x for k, v in extra_params.items() for x in (f"--{k}", str(v))]
    cl_params.extend(
        [x for k in cfg.model_fields.keys() for x in (f"--{k}", str(getattr(cfg, k)))]
    )
    # Run for global side effects
    core.init(params=cl_params)


def make_dataset(cfg: config.GameParams) -> DataLoader:
    ds = getattr(data_readers, cfg.distribution)(
        n_values=cfg.n_values,
        n_attributes=cfg.n_attributes,
        n_examples=cfg.n_examples_per_epoch,
        n_distractors=cfg.n_distractors,
    )
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=1)


def create_game(cfg: config.GameParams) -> gs_wrappers.SenderReceiverRnnGS:
    def loss(
        _sender_input, _message, _receiver_input, receiver_output, labels, _aux_input
    ):
        acc = (receiver_output.argmax(dim=1) == labels).detach().float()
        loss = F.cross_entropy(receiver_output, labels, reduction="none")
        return loss, {"acc": acc}

    n_features = cfg.n_attributes

    # TODO Can these be commented out if we just assign over them?
    _receiver = DiscriReceiver(
        n_features=n_features,
        n_hidden=cfg.receiver_hidden,
        n_layers=cfg.n_fc_layers,
    )
    _sender = Sender(
        n_hidden=cfg.sender_hidden,
        n_features=n_features,
        n_layers=cfg.n_fc_layers,
    )

    sender_kwargs = {
        "vocab_size": cfg.vocab_size,
        "embed_dim": cfg.sender_embedding,
        "hidden_size": cfg.sender_hidden,
        "cell": cfg.sender_cell,
        "max_len": cfg.max_len,
    }
    receiver_kwargs = {
        "vocab_size": cfg.vocab_size,
        "embed_dim": cfg.receiver_embedding,
        "hidden_size": cfg.receiver_hidden,
        "cell": cfg.receiver_cell,
    }
    match cfg.mode:
        case "gs":
            sender = gs_wrappers.RnnSenderGS(
                _sender, **sender_kwargs, temperature=cfg.temperature, n_layers=cfg.n_rnn_layers,
            )
            receiver = gs_wrappers.RnnReceiverGS(_receiver, **receiver_kwargs, n_layers=cfg.n_rnn_layers)
            game = gs_wrappers.SenderReceiverRnnGS(sender, receiver, loss)
        # case "rf":
        #     sender = core.RnnSenderReinforce(sender, **sender_kwargs)
        #     receiver = core.RnnReceiverDeterministic(receiver, **receiver_kwargs)
        #     game = core.SenderReceiverRnnReinforce(
        #         sender,
        #         receiver,
        #         loss,
        #         sender_entropy_coeff=cfg.sender_entropy_coeff,
        #         receiver_entropy_coeff=0,
        #     )
    return game


def main(cfg: config.GameParams, debug: bool = False) -> GameResult:
    time_start = time.perf_counter()

    init_egg(cfg)
    game = create_game(cfg)

    # optimizer = core.build_optimizer(game.parameters())
    optimizer_class = getattr(torch.optim, cfg.optimizer)
    optimizer = optimizer_class(
        game.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    optimizer_scheduler: None | torch.optim.lr_scheduler._LRScheduler
    if cfg.lr_scheduler == "":
        optimizer_scheduler = None
    else:
        opt_sched_class = getattr(torch.optim.lr_scheduler, cfg.lr_scheduler)
        optimizer_scheduler = opt_sched_class(optimizer, T_max=cfg.n_epochs)

    valid_cfg = cfg.copy()
    validation_data = make_dataset(cfg)
    callbacks: list[Callback] = []
    if debug:
        callbacks.append(core.ConsoleLogger(print_train_loss=True, as_json=True))

    trainer = core.Trainer(
        game=game,
        optimizer=optimizer,
        optimizer_scheduler=optimizer_scheduler,
        train_data=validation_data,  # Just a placeholder; replaced below.
        validation_data=validation_data,
        callbacks=callbacks,
    )

    for epoch in range(cfg.n_epochs):
        trainer.train_data = make_dataset(cfg)
        trainer.start_epoch = epoch
        trainer.train(epoch + 1)

    loss, interaction = trainer.eval()

    accuracy = interaction.aux["acc"].mean().item()
    rank_score = accuracy ** (1 / cfg.n_distractors)
    counts = interaction.message.argmax(-1).unique(return_counts=True)[1]
    ps = counts / counts.sum()
    entropy = -(ps * ps.log2()).sum()

    time_cost = time.perf_counter() - time_start

    game_result = GameResult(
        time_cost=time_cost,
        accuracy=accuracy,
        entropy=entropy,
        rank_score=rank_score,
        game_model=game,
    )

    return game_result


def generate_corpus(
    game_params: config.GameParams,
    state_dict: dict,
    corpus_size: int = 16_000_000,
) -> list[list[int]]:
    game = create_game(game_params)
    game.load_state_dict(state_dict)
    game.eval()
    game = game.cuda()

    game_params = game_params.copy()
    init_batch_size = 2**15
    batch_size = init_batch_size
    corpus: list[list[int]] = []

    while True:
        game_params.n_examples_per_epoch = batch_size
        game_params.batch_size = batch_size
        try:
            while len(corpus) * game_params.max_len < corpus_size:
                ds = make_dataset(game_params)
                with torch.no_grad():
                    output = game.sender(ds.dataset.sender_obss.cuda())  # type: ignore
                    corpus += output.argmax(-1).tolist()
            break
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise torch.OutOfMemoryError()
            batch_size //= 2

    lens = [len(x) for x in corpus]
    total_tokens = 0
    idx = 0
    for idx in range(len(corpus)):
        total_tokens += lens[idx]
        if total_tokens >= corpus_size:
            break
    corpus = corpus[: idx + 1]
    return corpus


def get_quantiles(
    game_params: config.GameParams, state_dict: dict, n_samples: int = 10_000
) -> list[float]:
    game = create_game(game_params)
    game.load_state_dict(state_dict)
    game.eval()
    game = game.cuda()

    game_params = game_params.copy()
    game_params.n_distractors = min(
        1023, game_params.n_values**game_params.n_attributes - 1
    )
    init_batch_size = 2**13
    batch_size = init_batch_size
    quantiles: list[float] = []

    while True:
        game_params.n_examples_per_epoch = batch_size
        game_params.batch_size = batch_size
        try:
            for i in range(n_samples // batch_size + 1):
                ds = make_dataset(game_params)
                with torch.no_grad():
                    inp = [x.cuda() for x in next(iter(ds))]
                    output = game(*inp)
                    ro = output[1].receiver_output
                    n_cands = game_params.n_distractors + 1
                    topks = torch.topk(ro[:, -1], (n_cands))[1]
                    ranks = (topks == inp[1][:, None]).argwhere()[:, 1]
                    qs = ranks / n_cands
                    quantiles.extend(qs.tolist())

            break
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if batch_size == 1:
                raise e
            batch_size //= 2

    return quantiles
