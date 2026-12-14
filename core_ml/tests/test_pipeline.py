"""Entry-point tests: data loading, train.py and eval.py, on synthetic tokens.

Nothing is downloaded and W&B is disabled.

Run from the repo root:  pytest core_ml/tests -q
"""
import csv
import json
import math
import runpy
import sys
import time
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

import core_ml.data
import core_ml.data.wikitext as wikitext
import core_ml.train.metrics as metrics
import core_ml.train.trainer as trainer
from core_ml.data import TokenWindowDataset


CORE_ML = Path(__file__).resolve().parent.parent
TINY = [
    "device=cpu", "max_steps=2", "context_length=16", "tokens_per_batch=64",
    "model.n_layers=1", "model.d_model=16", "model.d_ff=32", "model.vocab_size=50",
]


def _fake_loaders(vocab_size, context_length, batch_size, **_):
    ids = torch.randint(0, vocab_size, (400,), generator=torch.Generator().manual_seed(0))
    loader = DataLoader(TokenWindowDataset(ids, context_length), batch_size=batch_size,
                        drop_last=True)
    return loader, loader, None


def _run(script, args, monkeypatch):
    """Run core_ml/<script>.py as the command line would."""
    monkeypatch.setattr(core_ml.data, "build_wikitext2_loaders", _fake_loaders)
    monkeypatch.setattr(sys, "argv", [f"{script}.py", *args])
    runpy.run_path(str(CORE_ML / f"{script}.py"), run_name="__main__")


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")


def test_dataset_uses_namespaced_hub_id(tmp_path, monkeypatch):
    """Current `datasets` releases reject the bare name "wikitext"."""
    seen = []

    def fake_load(name, config):
        seen.append((name, config))
        return {s: {"text": ["the cat sat on the mat", ""] * 20} for s in ("train", "validation")}

    monkeypatch.setattr(wikitext, "load_dataset", fake_load)
    monkeypatch.setattr(wikitext, "CACHE", tmp_path)
    train_loader, _, _ = wikitext.build_wikitext2_loaders(60, 8, 2, num_workers=0)
    assert seen == [("Salesforce/wikitext", "wikitext-2-raw-v1")]
    x, y = next(iter(train_loader))
    assert torch.equal(x[:, 1:], y[:, :-1])


@pytest.mark.parametrize("split,words", [("validation", "b"), ("test", "c")])
def test_eval_split_selects_the_right_text(tmp_path, monkeypatch, split, words):
    """Each split is read and cached separately, and test is never the default."""
    texts = {"train": ["a b c"] * 40, "validation": ["b b b"] * 40, "test": ["c c c"] * 40}
    monkeypatch.setattr(wikitext, "load_dataset",
                        lambda *a: {s: {"text": t} for s, t in texts.items()})
    monkeypatch.setattr(wikitext, "CACHE", tmp_path)
    for _ in range(2):                        # the second time is read from the cache
        _, loader, tokenizer = wikitext.build_wikitext2_loaders(
            60, 8, 2, num_workers=0, eval_split=split)
        assert set(tokenizer.decode(next(iter(loader))[0][0].tolist()).split()) == {words}
    _, default, _ = wikitext.build_wikitext2_loaders(60, 8, 2, num_workers=0)
    assert set(tokenizer.decode(next(iter(default))[0][0].tolist()).split()) == {"b"}
    with pytest.raises(ValueError, match="eval_split"):
        wikitext.build_wikitext2_loaders(60, 8, 2, num_workers=0, eval_split="dev")


def test_test_scores_get_their_own_columns(tmp_path, monkeypatch):
    asked = []
    original = _fake_loaders
    monkeypatch.setattr(sys.modules[__name__], "_fake_loaders",
                        lambda *a, **k: asked.append(k.get("eval_split")) or original(*a, **k))
    for split in ("validation", "test"):
        _run("eval", [*TINY, f"split={split}", f"hydra.run.dir=outputs/{split}"], monkeypatch)
    assert asked == ["validation", "test"]
    val, test = (json.loads((tmp_path / "outputs" / s / "summary.json").read_text())
                 for s in ("validation", "test"))
    assert "val_ppl" in val and "test_ppl" not in val
    assert "test_ppl" in test and "val_ppl" not in test


def test_sweep_keeps_one_checkpoint_per_run_and_eval_loads_it(tmp_path, monkeypatch, capsys):
    _run("train", ["-m", "seed=1,2", *TINY], monkeypatch)
    ckpts = sorted(tmp_path.glob("multirun/**/model_best.pt"))
    assert len(ckpts) == 2
    assert not (tmp_path / "model_best.pt").exists()
    a, b = (torch.load(c) for c in ckpts)
    assert not torch.equal(a["tok_emb.weight"], b["tok_emb.weight"])

    # The README's command form: no '+' before checkpoint, longer context.
    loaded = []
    original = torch.nn.Module.load_state_dict
    monkeypatch.setattr(torch.nn.Module, "load_state_dict",
                        lambda self, sd, *a, **k: loaded.append(sd) or original(self, sd, *a, **k))
    _run("eval", [*TINY, "context_length=32", f"checkpoint='{ckpts[0]}'"], monkeypatch)
    assert torch.equal(loaded[0]["tok_emb.weight"], a["tok_emb.weight"])
    assert "context_length=32" in capsys.readouterr().out


@pytest.mark.parametrize("experiment,extra", [
    ("part4_hybrid_conv_attn", []),
    ("part4_hybrid_interleaved", ["model.n_layers=3"]),       # conv_layers is [0, 2]
])
def test_single_run_saves_checkpoint_in_its_run_dir(tmp_path, monkeypatch, experiment, extra):
    _run("train", [f"+experiment={experiment}", *TINY, *extra], monkeypatch)
    (ckpt,) = tmp_path.glob("**/model_best.pt")
    assert (ckpt.parent / ".hydra" / "config.yaml").exists()
    assert any(".conv.dw." in key for key in torch.load(ckpt))


def test_training_resets_peak_memory_before_first_step(monkeypatch):
    """Checked by call order so that it also runs on machines without a GPU."""
    events = []
    monkeypatch.setattr(trainer, "reset_peak_memory", lambda device: events.append("reset"))
    monkeypatch.setattr(trainer, "lr_at_step", lambda *a: events.append("step") or 1e-3)
    _run("train", TINY, monkeypatch)
    assert events == ["reset", "step", "step"]


def test_reset_peak_memory_resets_cuda_counter(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device=None: calls.append(device))
    metrics.reset_peak_memory(torch.device("cpu"))
    assert calls == []
    metrics.reset_peak_memory(torch.device("cuda"))
    assert calls == [torch.device("cuda")]


def _val_losses(monkeypatch, losses):
    """Script the validation losses and record the weights each one was given."""
    seen, remaining = [], iter(losses)

    def fake_evaluate(model, loader, device, max_batches=None):
        if max_batches is not None:      # the final train-loss measurement
            return 1.0
        seen.append(model.tok_emb.weight.detach().clone())
        return next(remaining)

    monkeypatch.setattr(trainer, "evaluate", fake_evaluate)
    return seen


def test_best_checkpoint_is_kept_not_the_last(tmp_path, monkeypatch):
    seen = _val_losses(monkeypatch, [3.0, 2.0, 2.5])
    _run("train", [*TINY, "max_steps=3", "eval_every=1", "optim.warmup_steps=1"], monkeypatch)
    (ckpt,) = tmp_path.glob("**/model_best.pt")
    saved = torch.load(ckpt)["tok_emb.weight"]
    assert torch.equal(saved, seen[1])
    assert not torch.equal(saved, seen[2])

    summary = json.loads((ckpt.parent / "summary.json").read_text())
    assert (summary["best_step"], summary["val_loss"], summary["last_val_loss"]) == (2, 2.0, 2.5)
    assert summary["val_ppl"] == pytest.approx(math.exp(2.0))
    assert summary["diverged"] is False


def test_diverged_run_is_reported(tmp_path, monkeypatch):
    _val_losses(monkeypatch, [math.nan])
    _run("train", TINY, monkeypatch)
    (path,) = tmp_path.glob("**/summary.json")
    summary = json.loads(path.read_text())
    assert summary["diverged"] is True and summary["best_step"] is None
    assert not list(tmp_path.glob("**/model_best.pt"))


def test_run_writes_metrics_and_results_table(tmp_path, monkeypatch, capsys):
    _run("train", [*TINY, "max_steps=4", "eval_every=2", "log_every=1"], monkeypatch)
    (path,) = tmp_path.glob("**/summary.json")
    summary = json.loads(path.read_text())
    for key in ("train_loss", "val_loss", "train_tok_per_s", "epoch_time_s",
                "inference_tok_per_s", "inference_latency_ms"):
        assert math.isfinite(summary[key]) and summary[key] > 0, key
    # 24 windows of 16 tokens at batch size 4 = 6 steps per epoch, 64 tokens each.
    assert summary["epoch_time_s"] == pytest.approx(6 * 64 / summary["train_tok_per_s"])

    rows = [json.loads(line) for line in (path.parent / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows if "train/loss" in r] == [1, 2, 3, 4]
    assert [r["step"] for r in rows if "val/loss" in r] == [2, 4]

    _run("eval", [*TINY, "context_length=32", "hydra.run.dir=outputs/eval",
                  f"checkpoint='{path.parent / 'model_best.pt'}'"],
         monkeypatch)
    _run("collect_results", [], monkeypatch)
    with open(tmp_path / "results" / "results.csv") as f:
        table = list(csv.DictReader(f))
    assert [(r["kind"], r["context_length"]) for r in table] == [("train", "16"), ("eval", "32")]
    assert "2 runs" in capsys.readouterr().out


def test_throughput_excludes_validation_time(tmp_path, monkeypatch):
    original = trainer.evaluate

    def slow_evaluate(*args, **kwargs):
        time.sleep(0.5)
        return original(*args, **kwargs)

    monkeypatch.setattr(trainer, "evaluate", slow_evaluate)
    _run("train", [*TINY, "max_steps=4", "eval_every=1"], monkeypatch)
    (path,) = tmp_path.glob("**/summary.json")
    summary = json.loads(path.read_text())
    assert summary["total_time_s"] > 2.0
    assert summary["epoch_time_s"] < 6 * 0.5   # 6 steps per epoch
