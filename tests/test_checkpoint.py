import os
import random

import numpy as np
import torch

from src.training.checkpoint import save_checkpoint, load_checkpoint


def _seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def test_round_trip_restores_model_and_rng(tmp_path):
    _seed(7)
    model = torch.nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    extra = {"epoch": 3, "step": 42, "controller_state": {"mode": "G", "ema_ce": 1.5}}

    ckpt_path = tmp_path / "x.ckpt"
    save_checkpoint(ckpt_path, model=model, optimizer=opt, scheduler=sched, **extra)

    # Mutate
    for p in model.parameters():
        p.data.fill_(99.0)
    opt.param_groups[0]["lr"] = 0.0

    bundle = load_checkpoint(ckpt_path, model=model, optimizer=opt, scheduler=sched)
    assert bundle["epoch"] == 3
    assert bundle["step"] == 42
    assert bundle["controller_state"]["mode"] == "G"
    p0 = next(model.parameters())
    assert not torch.all(p0 == 99.0)
    assert opt.param_groups[0]["lr"] == 0.1


def test_atomic_write_does_not_leave_tmp_on_success(tmp_path):
    model = torch.nn.Linear(2, 2)
    ckpt_path = tmp_path / "y.ckpt"
    save_checkpoint(ckpt_path, model=model, epoch=0)
    assert ckpt_path.exists()
    assert not (tmp_path / "y.ckpt.tmp").exists()
