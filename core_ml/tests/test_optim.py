"""Optimizer groups: the learned relative-position table has its own learning rate.

Run from the repo root:  pytest core_ml/tests -q
"""
import pytest
import torch

import core_ml.train.trainer as trainer
from core_ml.models import GPT
from core_ml.tests.test_model import ATTENTION, BASE, PES
from core_ml.train.optim import build_optimizer


@pytest.mark.parametrize("pe", PES)
def test_every_parameter_is_in_exactly_one_group(pe):
    model = GPT(BASE, ATTENTION["vanilla"], dict(name=pe))
    opt = build_optimizer(model, 1e-3, 0.1, (0.9, 0.95), bias_table_lr_mult=30.0)
    grouped = [id(p) for g in opt.param_groups for p in g["params"]]
    assert sorted(grouped) == sorted(id(p) for p in model.parameters())

    boosted = [g for g in opt.param_groups if g["lr_mult"] != 1.0]
    assert len(boosted) == (pe == "relative")
    for g in boosted:
        assert len(g["params"]) == 1 and g["params"][0] is model.pe.bias_table
        assert g["weight_decay"] == 0.0


def _trained_table(tmp_path, mult):
    torch.manual_seed(0)
    model = GPT(BASE, ATTENTION["vanilla"], dict(name="relative"))
    ids = torch.randint(0, BASE["vocab_size"], (4, 17))
    loader = [(ids[:, :-1], ids[:, 1:])]
    cfg = dict(experiment_name="t", seed=0, output_dir=str(tmp_path), max_steps=20, mixed_precision=False, batch_size=4,
               context_length=16, eval_every=20, log_every=20, save_checkpoint=False,
               model=dict(BASE, name="tiny"), attention=ATTENTION["vanilla"], pe=dict(name="relative"),
               optim=dict(lr=1e-3, min_lr=1e-3, weight_decay=0.1, betas=[0.9, 0.95],
                          warmup_steps=1, grad_clip=1.0, bias_table_lr_mult=mult))
    trainer.train(model, loader, loader, cfg, torch.device("cpu"))
    return model.pe.bias_table.detach().abs().max().item()


def test_training_loop_applies_the_multiplier(tmp_path, monkeypatch):
    """The loop overwrites every group's lr each step, so it must keep lr_mult."""
    monkeypatch.setattr(trainer.wandb, "log", lambda *a, **k: None)
    slow, fast = _trained_table(tmp_path, 1.0), _trained_table(tmp_path, 30.0)
    assert slow < 0.03          # about 20 steps x 1e-3: the saturation seen in real runs
    assert fast > 5 * slow
