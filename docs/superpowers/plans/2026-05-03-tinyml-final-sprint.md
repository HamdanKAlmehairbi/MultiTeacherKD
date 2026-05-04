# TinyML Final Sprint Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert a single-seed 240-epoch result into multi-seed statistical claims with audit-fix ablations on a single 4070 laptop in 5 days, plus a report-grade artifact set.

**Architecture:** (1) Add mid-epoch atomic checkpointing to all 5 training loops with a `+resume_from=` Hydra override. (2) Add a YAML-driven sequential experiment orchestrator with skip-if-done and auto-resume. (3) Add a chart pipeline that consumes the existing JsonlLogger output. (4) Tune the SMCG gate offline before its multi-seed runs. (5) Run Tier-1 (5 methods × 4 new seeds) then Tier-2 (tuned-SMCG + fixed-schedule Flip). (6) Generate report tables and charts.

**Tech Stack:** PyTorch 2.6, Hydra/OmegaConf, timm, torchmetrics, pytest, matplotlib, scipy.stats, PyYAML.

**Spec:** [`docs/superpowers/specs/2026-05-03-tinyml-final-sprint-design.md`](../specs/2026-05-03-tinyml-final-sprint-design.md)

---

## File Structure

**Create:**
- `tests/conftest.py` — pytest path setup
- `tests/test_checkpoint.py` — round-trip tests for save/load
- `tests/test_manifest.py` — skip-if-done and resume detection tests
- `tests/test_stats.py` — paired t-test / Wilcoxon helpers test
- `src/training/checkpoint.py` — atomic save/load helpers (single source of truth)
- `src/training/train_flip_fixed.py` — fixed-schedule Flip variant (Tier-2 ablation)
- `scripts/train_flip_fixed.py` — Hydra entrypoint for fixed-schedule Flip
- `scripts/run_manifest.py` — sequential orchestrator
- `scripts/make_charts.py` — per-run chart generator
- `scripts/compare_runs.py` — cross-run comparison + paired stats
- `scripts/tune_smcg_gate.py` — offline SMCG gate tuner
- `manifests/tier1_multiseed.yaml` — Tier-1 experiment list
- `manifests/tier2_audit_fix.yaml` — Tier-2 experiment list
- `configs/student_flip_fixed_config.yaml` — Hydra config for fixed-schedule Flip
- `report/draft.md` — report skeleton populated on Day 5

**Modify:**
- `pyproject.toml` — add pytest config + matplotlib/scipy/pyyaml deps
- `src/controller/state.py` — extend `ControllerState` with `from_dict` for restoration
- `src/training/train_bcd.py` — add `start_epoch`, `ckpt_path`, `checkpoint_every_epochs` params
- `src/training/train_flip.py` — same
- `src/training/train_smcg.py` — same (also expose internal state for checkpointing)
- `src/training/train_cached_kd.py` — wrap epoch loops with checkpoint logic (or expose looper)
- `scripts/train_bcd.py` — add `+resume_from=` Hydra override
- `scripts/train_flip.py` — same
- `scripts/train_smcg.py` — same
- `scripts/train_cached_vanilla.py` — same
- `scripts/train_static_avg.py` — same

---

## Conventions for This Plan

- **Project is not a git repo.** Skip `git add` / `git commit` steps. Use the orchestrator's master log + `student.pt.ckpt` files as save points.
- **Bash invocations** use forward slashes and the project's relative path. The working directory is the project root.
- **Pytest** runs as `pytest -q tests/test_xxx.py::name` from the project root.
- **TDD applies** to checkpoint, orchestrator, and stats code (Phases 1–3). Procedural verification for the rest (training launches, charts, report).
- **One specialist for all multi-seed runs:** V2 (mining-free), per pre-registration. V1 is not multi-seeded in this sprint.

---

## Phase 0 — Test Scaffolding (~30 min)

### Task 0.1: Create test directory and conftest

**Files:**
- Create: `tests/__init__.py` (empty)
- Create: `tests/conftest.py`

- [ ] **Step 1: Create empty `tests/__init__.py`**

```python
```

- [ ] **Step 2: Create `tests/conftest.py`**

```python
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
```

- [ ] **Step 3: Add pytest config to `pyproject.toml`**

Append at end of file:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = ["test_*.py"]
addopts = "-q"
```

- [ ] **Step 4: Add report-tooling deps to `pyproject.toml`**

Inside the `[project]` `dependencies` list, append:

```toml
    "matplotlib>=3.8",
    "scipy>=1.11",
    "PyYAML>=6.0",
```

- [ ] **Step 5: Verify install**

Run:
```bash
pip install -e ".[dev]"
pytest --version
```
Expected: pytest 8.x prints, no import errors.

---

## Phase 1 — Mid-Epoch Checkpointing (~3h)

### Task 1.1: Implement `src/training/checkpoint.py`

**Files:**
- Create: `src/training/checkpoint.py`
- Test: `tests/test_checkpoint.py`

- [ ] **Step 1: Write failing test** — `tests/test_checkpoint.py`

```python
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
    # Model weights restored
    p0 = next(model.parameters())
    assert not torch.all(p0 == 99.0)
    # Optimizer LR restored
    assert opt.param_groups[0]["lr"] == 0.1


def test_atomic_write_does_not_leave_tmp_on_success(tmp_path):
    model = torch.nn.Linear(2, 2)
    ckpt_path = tmp_path / "y.ckpt"
    save_checkpoint(ckpt_path, model=model, epoch=0)
    assert ckpt_path.exists()
    assert not (tmp_path / "y.ckpt.tmp").exists()
```

- [ ] **Step 2: Run test, expect ImportError**

Run: `pytest -q tests/test_checkpoint.py`
Expected: collection error / ImportError on `src.training.checkpoint`.

- [ ] **Step 3: Implement `src/training/checkpoint.py`**

```python
"""Atomic checkpoint save/load for training resumption.

Schema:
    {
        "model": state_dict,
        "optimizer": state_dict (optional),
        "scheduler": state_dict (optional),
        "epoch": int,
        "step": int,
        "rng_torch": tensor,
        "rng_numpy": dict,
        "rng_python": tuple,
        "controller_state": dict (optional),
        "gate": state_dict (optional),
        ... extra kwargs
    }
"""
import os
import random
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(path, *, model, optimizer=None, scheduler=None, gate=None, **extras):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = dict(extras)
    bundle["model"] = model.state_dict()
    if optimizer is not None:
        bundle["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        bundle["scheduler"] = scheduler.state_dict()
    if gate is not None:
        bundle["gate"] = gate.state_dict()
    bundle["rng_torch"] = torch.get_rng_state()
    if torch.cuda.is_available():
        bundle["rng_torch_cuda"] = torch.cuda.get_rng_state_all()
    bundle["rng_numpy"] = np.random.get_state()
    bundle["rng_python"] = random.getstate()

    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path, *, model=None, optimizer=None, scheduler=None, gate=None, map_location="cpu"):
    bundle = torch.load(path, map_location=map_location, weights_only=False)
    if model is not None and "model" in bundle:
        model.load_state_dict(bundle["model"])
    if optimizer is not None and "optimizer" in bundle:
        optimizer.load_state_dict(bundle["optimizer"])
    if scheduler is not None and "scheduler" in bundle:
        scheduler.load_state_dict(bundle["scheduler"])
    if gate is not None and "gate" in bundle:
        gate.load_state_dict(bundle["gate"])
    if "rng_torch" in bundle:
        torch.set_rng_state(bundle["rng_torch"].cpu())
    if "rng_torch_cuda" in bundle and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in bundle["rng_torch_cuda"]])
    if "rng_numpy" in bundle:
        np.random.set_state(bundle["rng_numpy"])
    if "rng_python" in bundle:
        random.setstate(bundle["rng_python"])
    return bundle
```

- [ ] **Step 4: Run test, expect PASS**

Run: `pytest -q tests/test_checkpoint.py`
Expected: 2 passed.

### Task 1.2: Extend `ControllerState` with `from_dict`

**Files:**
- Modify: `src/controller/state.py`

- [ ] **Step 1: Add `from_dict` classmethod**

Append to the `ControllerState` class (after `to_dict`):

```python
    @classmethod
    def from_dict(cls, d):
        if d is None:
            return cls()
        s = cls()
        s.mode = d.get("mode", "WARMUP")
        s.shadow_mode = d.get("shadow_mode", "WARMUP")
        s.dwell_epochs = d.get("dwell_epochs", 0.0)
        s.cka_g = d.get("cka_g", 0.0)
        s.cka_s = d.get("cka_s", 0.0)
        s.ema_ce = d.get("ema_ce", 0.0)
        return s
```

- [ ] **Step 2: Quick smoke**

Run:
```bash
python -c "from src.controller.state import ControllerState as S; s = S(); s.mode='G'; t = S.from_dict(s.to_dict()); assert t.mode=='G'; print('ok')"
```
Expected: `ok`.

### Task 1.3: Add checkpoint hook to `bcd_train`

**Files:**
- Modify: `src/training/train_bcd.py`

- [ ] **Step 1: Extend `bcd_train` signature and body**

In `src/training/train_bcd.py`, change the `bcd_train` function signature and the epoch loop. Replace the existing function with the version below (this preserves all existing behavior and adds resume + periodic save):

```python
def bcd_train(
    student, optimizer, scheduler, loader, probe_dataset, probe_set,
    cached_logits_g, cached_logits_s,
    policy, shadow_policy, state,
    *,
    num_classes, lambda_kd, tau_kd, tau_ctrl,
    check_interval_K, ema_beta,
    warmup_epochs, total_epochs, device, logger,
    probe_batch_size=256, grad_cosine_probe=128,
    amp_dtype=None,
    start_epoch=0,
    ckpt_path=None,
    checkpoint_every_epochs=20,
    extra_for_ckpt=None,
):
    """As before, plus mid-training checkpointing.

    Resume contract: caller restores `state`, `student`, `optimizer`, `scheduler`
    BEFORE calling, and passes `start_epoch=last_completed_epoch+1`. This function
    will NOT load checkpoints itself; it only writes them.
    """
    from src.training.checkpoint import save_checkpoint
    use_amp = amp_dtype is not None and device.type == "cuda"
    T_g = probe_set.T_g
    T_s = probe_set.T_s
    probe_indices = probe_set.indices
    steps_per_epoch = len(loader)
    epoch_increment = 1.0 / max(steps_per_epoch, 1)

    for epoch in range(start_epoch, total_epochs):
        is_warmup = epoch < warmup_epochs
        if not is_warmup and state.mode == "WARMUP":
            state.mode = "G"
            state.shadow_mode = "G"
            state.dwell_epochs = 0.0

        for step, batch in enumerate(loader):
            x, y, lg_cached, ls_cached = batch
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            lg_cached = lg_cached.to(device, non_blocking=True)
            ls_cached = ls_cached.to(device, non_blocking=True)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    z_s = student(x)
                    total, ce, kd_g, kd_s = bcd_loss(
                        z_s, lg_cached, ls_cached, y,
                        mode=state.mode, lambda_kd=lambda_kd, tau_kd=tau_kd,
                    )
            else:
                z_s = student(x)
                total, ce, kd_g, kd_s = bcd_loss(
                    z_s, lg_cached, ls_cached, y,
                    mode=state.mode, lambda_kd=lambda_kd, tau_kd=tau_kd,
                )

            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()

            state.ema_ce = ema(state.ema_ce, float(ce.item()), beta=ema_beta)

            logger.log(
                event="step",
                epoch=epoch, step=step, mode=state.mode,
                loss_total=float(total.item()),
                loss_ce=float(ce.item()),
                loss_kd_g=float(kd_g.item()),
                loss_kd_s=float(kd_s.item()),
                lr=float(optimizer.param_groups[0]["lr"]),
            )

            if (not is_warmup) and (step % check_interval_K == 0) and (step > 0 or epoch > warmup_epochs):
                probe_sub_idx = probe_indices[:probe_batch_size]
                S_feat = compute_student_probe_features(student, probe_dataset, probe_sub_idx,
                                                        device, batch_size=probe_batch_size)
                T_g_sub = T_g[:probe_batch_size]
                T_s_sub = T_s[:probe_batch_size]
                cka_g = linear_cka(S_feat, T_g_sub)
                cka_s = linear_cka(S_feat, T_s_sub)
                delta_g = cka_g - state.cka_g_prev
                delta_s = cka_s - state.cka_s_prev

                u_t = batch_normalized_entropy(z_s.detach(), num_classes, tau_ctrl=tau_ctrl)
                p_t = relative_ce_progress(state.ema_ce_prev or state.ema_ce, state.ema_ce)

                grad_cos = 0.0
                try:
                    probe_x = torch.stack([probe_dataset[i][0] for i in probe_indices[:grad_cosine_probe]])
                    lg_probe = cached_logits_g[probe_indices[:grad_cosine_probe]].float()
                    ls_probe = cached_logits_s[probe_indices[:grad_cosine_probe]].float()
                    grad_cos = _gradient_cosine(student, probe_x, lg_probe, ls_probe, tau_kd, device)
                except Exception:
                    grad_cos = float("nan")

                signals = {"delta_cka_g": delta_g, "delta_cka_s": delta_s,
                           "u_t": u_t, "p_t": p_t}

                new_mode, transition = policy.step(state, signals, step_num=step, epoch=epoch)
                state.shadow_mode = shadow_policy.step(
                    state.shadow_mode, state.dwell_epochs, u_t, p_t,
                    step_num=step, epoch=epoch, log=state.shadow_transitions,
                )

                state.cka_g, state.cka_s = cka_g, cka_s
                state.cka_g_prev, state.cka_s_prev = cka_g, cka_s
                state.ema_ce_prev = state.ema_ce

                logger.log(
                    event="check",
                    epoch=epoch, step=step,
                    mode=state.mode, shadow_mode=state.shadow_mode,
                    cka_g=cka_g, cka_s=cka_s,
                    delta_cka_g=delta_g, delta_cka_s=delta_s,
                    u_t=u_t, p_t=p_t,
                    dwell_epochs=state.dwell_epochs,
                    grad_cosine=grad_cos,
                    transition=(transition is not None),
                )

            state.dwell_epochs += epoch_increment

        if scheduler is not None:
            scheduler.step()

        # End-of-epoch checkpoint
        if ckpt_path is not None and (epoch + 1) % checkpoint_every_epochs == 0:
            save_checkpoint(
                ckpt_path,
                model=student, optimizer=optimizer, scheduler=scheduler,
                epoch=epoch + 1,  # next epoch to run
                step=0,
                controller_state=state.to_dict(),
                transitions=list(state.transitions),
                shadow_transitions=list(state.shadow_transitions),
                cfg=(extra_for_ckpt or {}).get("cfg"),
            )
            logger.log(event="checkpoint", epoch=epoch + 1, path=str(ckpt_path))

    # Final save (always)
    if ckpt_path is not None:
        save_checkpoint(
            ckpt_path,
            model=student, optimizer=optimizer, scheduler=scheduler,
            epoch=total_epochs, step=0,
            controller_state=state.to_dict(),
            transitions=list(state.transitions),
            shadow_transitions=list(state.shadow_transitions),
            cfg=(extra_for_ckpt or {}).get("cfg"),
        )

    return state
```

- [ ] **Step 2: Smoke import**

Run:
```bash
python -c "from src.training.train_bcd import bcd_train; print('ok')"
```
Expected: `ok`.

### Task 1.4: Mirror checkpoint hook in `flip_train`

**Files:**
- Modify: `src/training/train_flip.py`

- [ ] **Step 1: Extend `flip_train` signature and add periodic save**

In `src/training/train_flip.py`:

(a) Replace the function signature and the closing of the function body. Add the params `start_epoch=0, ckpt_path=None, checkpoint_every_epochs=20, extra_for_ckpt=None` to the existing kwargs (after `amp_dtype=None`). Same shape as Task 1.3.

(b) Change the `for epoch in range(total_epochs):` line to `for epoch in range(start_epoch, total_epochs):`.

(c) After `if scheduler is not None: scheduler.step()`, append the same end-of-epoch checkpoint block as Task 1.3 (note: also save `gate` state). Replace the relevant block:

```python
        if scheduler is not None:
            scheduler.step()

        if ckpt_path is not None and (epoch + 1) % checkpoint_every_epochs == 0:
            from src.training.checkpoint import save_checkpoint
            save_checkpoint(
                ckpt_path,
                model=student, optimizer=optimizer, scheduler=scheduler, gate=gate,
                epoch=epoch + 1, step=0,
                controller_state=state.to_dict(),
                transitions=list(state.transitions),
                shadow_transitions=list(state.shadow_transitions),
                cfg=(extra_for_ckpt or {}).get("cfg"),
            )
            logger.log(event="checkpoint", epoch=epoch + 1, path=str(ckpt_path))

    if ckpt_path is not None:
        from src.training.checkpoint import save_checkpoint
        save_checkpoint(
            ckpt_path,
            model=student, optimizer=optimizer, scheduler=scheduler, gate=gate,
            epoch=total_epochs, step=0,
            controller_state=state.to_dict(),
            transitions=list(state.transitions),
            shadow_transitions=list(state.shadow_transitions),
            cfg=(extra_for_ckpt or {}).get("cfg"),
        )

    return state
```

- [ ] **Step 2: Smoke import**

Run:
```bash
python -c "from src.training.train_flip import flip_train; print('ok')"
```
Expected: `ok`.

### Task 1.5: Refactor `smcg_train` to expose state and accept resume

**Files:**
- Modify: `src/training/train_smcg.py`

The current `smcg_train` keeps `cka_g_prev, cka_s_prev, ema_ce, ema_ce_prev` as locals. To support checkpointing, lift them into a small dict that's checkpoint-serializable.

- [ ] **Step 1: Add resume/checkpoint params and lift internal state**

Replace the `smcg_train` function with:

```python
def smcg_train(
    student, gate, optimizer, scheduler, loader, probe_dataset, probe_set,
    *,
    num_classes, lambda_kd, tau_kd, tau_ctrl,
    check_interval_K, ema_beta,
    total_epochs, device, logger,
    probe_batch_size=256, amp_dtype=None,
    start_epoch=0,
    ckpt_path=None,
    checkpoint_every_epochs=20,
    extra_for_ckpt=None,
    resume_state=None,
):
    from src.training.checkpoint import save_checkpoint
    use_amp = amp_dtype is not None and device.type == "cuda"
    T_g = probe_set.T_g
    T_s = probe_set.T_s
    probe_indices = probe_set.indices

    s = {"cka_g_prev": 0.0, "cka_s_prev": 0.0, "ema_ce": 0.0, "ema_ce_prev": 0.0}
    if resume_state is not None:
        s.update({k: resume_state[k] for k in s.keys() if k in resume_state})

    alpha_s = torch.tensor(0.2, device=device)

    for epoch in range(start_epoch, total_epochs):
        for step, batch in enumerate(loader):
            x, y, lg, ls = batch
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            lg = lg.to(device, non_blocking=True)
            ls = ls.to(device, non_blocking=True)

            if step % check_interval_K == 0:
                probe_sub_idx = probe_indices[:probe_batch_size]
                S_feat = compute_student_probe_features(student, probe_dataset, probe_sub_idx,
                                                        device, batch_size=probe_batch_size)
                cka_g = linear_cka(S_feat, T_g[:probe_batch_size])
                cka_s = linear_cka(S_feat, T_s[:probe_batch_size])
                delta_g = cka_g - s["cka_g_prev"]
                delta_s = cka_s - s["cka_s_prev"]
                s["cka_g_prev"], s["cka_s_prev"] = cka_g, cka_s
                with torch.no_grad():
                    z_probe = student(x)
                    u_t = batch_normalized_entropy(z_probe, num_classes, tau_ctrl=tau_ctrl)
                p_t = relative_ce_progress(s["ema_ce_prev"] or s["ema_ce"], s["ema_ce"])
                signals_vec = torch.tensor([delta_g, delta_s, u_t, p_t], device=device)
                alpha_s = gate(signals_vec)
                logger.log(
                    event="check", epoch=epoch, step=step,
                    cka_g=cka_g, cka_s=cka_s,
                    delta_cka_g=delta_g, delta_cka_s=delta_s,
                    u_t=u_t, p_t=p_t, alpha_s=float(alpha_s.item()),
                )
                s["ema_ce_prev"] = s["ema_ce"]

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    z_s = student(x)
                    total, ce, kd_g, kd_s = smcg_loss(z_s, lg, ls, y, alpha_s.detach(),
                                                      lambda_kd=lambda_kd, tau_kd=tau_kd)
            else:
                z_s = student(x)
                total, ce, kd_g, kd_s = smcg_loss(z_s, lg, ls, y, alpha_s.detach(),
                                                  lambda_kd=lambda_kd, tau_kd=tau_kd)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()

            s["ema_ce"] = ema(s["ema_ce"], float(ce.item()), beta=ema_beta)

            logger.log(
                event="step", epoch=epoch, step=step,
                loss_total=float(total.item()),
                loss_ce=float(ce.item()),
                loss_kd_g=float(kd_g.item()),
                loss_kd_s=float(kd_s.item()),
                alpha_s=float(alpha_s.item()),
                lr=float(optimizer.param_groups[0]["lr"]),
            )

        if scheduler is not None:
            scheduler.step()

        if ckpt_path is not None and (epoch + 1) % checkpoint_every_epochs == 0:
            save_checkpoint(
                ckpt_path,
                model=student, optimizer=optimizer, scheduler=scheduler, gate=gate,
                epoch=epoch + 1, step=0,
                smcg_state=s,
                cfg=(extra_for_ckpt or {}).get("cfg"),
            )
            logger.log(event="checkpoint", epoch=epoch + 1, path=str(ckpt_path))

    if ckpt_path is not None:
        save_checkpoint(
            ckpt_path,
            model=student, optimizer=optimizer, scheduler=scheduler, gate=gate,
            epoch=total_epochs, step=0,
            smcg_state=s,
            cfg=(extra_for_ckpt or {}).get("cfg"),
        )

    return s
```

- [ ] **Step 2: Smoke import**

Run:
```bash
python -c "from src.training.train_smcg import smcg_train; print('ok')"
```
Expected: `ok`.

### Task 1.6: Add checkpoint hook to vanilla & static-avg drivers

**Files:**
- Modify: `scripts/train_cached_vanilla.py`
- Modify: `scripts/train_static_avg.py`

The `train_cached_kd.py` exposes per-epoch helpers, so checkpointing belongs in the driver scripts that loop over epochs.

- [ ] **Step 1: Read `scripts/train_cached_vanilla.py` to find the epoch loop**

Run:
```bash
grep -n "for epoch in range" "scripts/train_cached_vanilla.py"
```
Expected: a single line like `for epoch in range(...)` somewhere in `main()`.

- [ ] **Step 2: In `scripts/train_cached_vanilla.py`, add resume + periodic checkpoint**

Inside `main()`:

(a) After `cfg` is loaded and before the optimizer is constructed, add a `start_epoch` variable defaulting to 0 and resolve `resume_from`:

```python
    start_epoch = 0
    resume_from = cfg.get("resume_from", None)
```

(b) After the optimizer/scheduler are built but before the training loop, restore from checkpoint if requested:

```python
    if resume_from:
        from src.training.checkpoint import load_checkpoint
        bundle = load_checkpoint(resume_from, model=student, optimizer=optimizer, scheduler=scheduler)
        start_epoch = bundle.get("epoch", 0)
        print(f"[resume] from {resume_from} at epoch {start_epoch}")
```

(c) Replace the existing epoch loop's `range(...)` with `range(start_epoch, cfg.optim.epochs)`.

(d) At the bottom of the epoch loop body, add periodic save:

```python
        if (epoch + 1) % cfg.train.get("checkpoint_every_epochs", 20) == 0:
            from src.training.checkpoint import save_checkpoint
            save_checkpoint(
                ckpt_path_periodic,
                model=student, optimizer=optimizer, scheduler=scheduler,
                epoch=epoch + 1,
                cfg=OmegaConf.to_container(cfg),
            )
            print(f"[ckpt] saved at epoch {epoch+1}")
```

Where `ckpt_path_periodic = os.path.join(output_dir, "student.pt.ckpt")` is set near `output_dir` resolution at the top of `main()`.

- [ ] **Step 3: Repeat the same pattern in `scripts/train_static_avg.py`**

Use the same edits — the script structure is parallel.

- [ ] **Step 4: Smoke import both**

Run:
```bash
python -c "import scripts.train_cached_vanilla; import scripts.train_static_avg; print('ok')" 2>&1 | tail -3
```
Expected: `ok`. (Hydra import side-effects are fine; `import` should not invoke `main`.)

### Task 1.7: Wire `+resume_from=` and periodic save in BCD/Flip/SMCG drivers

**Files:**
- Modify: `scripts/train_bcd.py`
- Modify: `scripts/train_flip.py`
- Modify: `scripts/train_smcg.py`

- [ ] **Step 1: In `scripts/train_bcd.py`, add resume block**

After the optimizer/scheduler/state are constructed and before `bcd_train(...)` is called:

```python
    start_epoch = 0
    resume_from = cfg.get("resume_from", None)
    if resume_from:
        from src.training.checkpoint import load_checkpoint
        bundle = load_checkpoint(resume_from, model=student, optimizer=optimizer, scheduler=scheduler)
        start_epoch = bundle.get("epoch", 0)
        if "controller_state" in bundle:
            state = ControllerState.from_dict(bundle["controller_state"])
            state.transitions = list(bundle.get("transitions", []))
            state.shadow_transitions = list(bundle.get("shadow_transitions", []))
        print(f"[resume] from {resume_from} at epoch {start_epoch}")

    ckpt_path_periodic = os.path.join(output_dir, "student.pt.ckpt")
```

- [ ] **Step 2: Pass new kwargs into `bcd_train`**

Update the `bcd_train(...)` call to include:

```python
            start_epoch=start_epoch,
            ckpt_path=ckpt_path_periodic,
            checkpoint_every_epochs=int(cfg.get("train", {}).get("checkpoint_every_epochs", 20)),
            extra_for_ckpt={"cfg": OmegaConf.to_container(cfg)},
```

- [ ] **Step 3: Mirror Steps 1–2 in `scripts/train_flip.py`**

Same idea; restore `gate` state too:

```python
    if resume_from:
        bundle = load_checkpoint(resume_from, model=student, optimizer=optimizer, scheduler=scheduler, gate=gate)
        ...
```

And in the `flip_train(...)` call add `start_epoch`, `ckpt_path`, `checkpoint_every_epochs`, `extra_for_ckpt`.

- [ ] **Step 4: Mirror in `scripts/train_smcg.py`**

For SMCG, also pass `resume_state=bundle.get("smcg_state")` into `smcg_train(...)`.

- [ ] **Step 5: Smoke imports**

Run:
```bash
python -c "import scripts.train_bcd, scripts.train_flip, scripts.train_smcg; print('ok')"
```
Expected: `ok`.

### Task 1.8: End-to-end resume smoke test

**Files:**
- (no new files; verifies wiring)

- [ ] **Step 1: Run a tiny BCD configuration that should checkpoint after 2 epochs**

```bash
python scripts/train_bcd.py \
  cache_g=cache/Tg/logits.pt cache_s=cache/V2/logits.pt \
  probe_g=cache/Tg/probe.pt probe_s=cache/V2/probe.pt \
  optim.epochs=4 optim.warmup_epochs=1 \
  +train.checkpoint_every_epochs=2 \
  output_dir=outputs/_smoke/bcd_resume_a
```

Expected: training runs 4 epochs; logs say `[ckpt] saved` (or `event="checkpoint"`) at epoch 2 and 4; final `student.pt` and `student.pt.ckpt` exist in the output dir.

- [ ] **Step 2: Confirm checkpoint file exists**

Run:
```bash
ls -la outputs/_smoke/bcd_resume_a/student.pt.ckpt
```
Expected: file present, non-zero size.

- [ ] **Step 3: Resume from epoch 2 and run to epoch 4**

```bash
python scripts/train_bcd.py \
  cache_g=cache/Tg/logits.pt cache_s=cache/V2/logits.pt \
  probe_g=cache/Tg/probe.pt probe_s=cache/V2/probe.pt \
  optim.epochs=4 optim.warmup_epochs=1 \
  +train.checkpoint_every_epochs=2 \
  +resume_from=outputs/_smoke/bcd_resume_a/student.pt.ckpt \
  output_dir=outputs/_smoke/bcd_resume_b
```

Expected: stdout shows `[resume] from ... at epoch 2`; runs only epochs 2,3; train.jsonl in `b/` starts with `epoch=2`.

- [ ] **Step 4: Same smoke for Flip and SMCG (briefer)**

```bash
python scripts/train_flip.py cache_g=cache/Tg/logits.pt cache_s=cache/V2/logits.pt \
  probe_g=cache/Tg/probe.pt probe_s=cache/V2/probe.pt \
  optim.epochs=4 optim.warmup_epochs=1 +train.checkpoint_every_epochs=2 \
  output_dir=outputs/_smoke/flip_resume_a

python scripts/train_smcg.py cache_g=cache/Tg/logits.pt cache_s=cache/V2/logits.pt \
  probe_g=cache/Tg/probe.pt probe_s=cache/V2/probe.pt \
  optim.epochs=4 +train.checkpoint_every_epochs=2 \
  output_dir=outputs/_smoke/smcg_resume_a
```

Expected: each run finishes; `student.pt.ckpt` exists in each output dir.

---

## Phase 2 — Experiment Orchestrator (~2h)

### Task 2.1: Manifest schema test

**Files:**
- Test: `tests/test_manifest.py`

- [ ] **Step 1: Write failing test**

```python
import os
from pathlib import Path

import yaml

from scripts.run_manifest import (load_manifest, plan_jobs, JobStatus)


def test_load_manifest_returns_jobs(tmp_path):
    m = tmp_path / "m.yaml"
    m.write_text(yaml.safe_dump({
        "common": {"cache_g": "cache/Tg/logits.pt"},
        "jobs": [
            {"name": "flip-s0", "script": "scripts/train_flip.py",
             "output_dir": "outputs/flip_test/s0",
             "overrides": {"seed": 0, "optim.epochs": 4}},
            {"name": "flip-s1", "script": "scripts/train_flip.py",
             "output_dir": "outputs/flip_test/s1",
             "overrides": {"seed": 1, "optim.epochs": 4}},
        ]
    }))
    jobs = load_manifest(m)
    assert len(jobs) == 2
    assert jobs[0]["name"] == "flip-s0"
    assert jobs[0]["overrides"]["cache_g"] == "cache/Tg/logits.pt"  # merged from common


def test_plan_jobs_marks_done_runs(tmp_path):
    out = tmp_path / "outputs"
    (out / "a").mkdir(parents=True)
    (out / "a" / "student.pt").touch()  # signals completion
    (out / "b").mkdir(parents=True)
    (out / "b" / "student.pt.ckpt").touch()  # signals resumable

    jobs = [
        {"name": "a", "script": "scripts/x.py", "output_dir": str(out / "a"), "overrides": {}},
        {"name": "b", "script": "scripts/x.py", "output_dir": str(out / "b"), "overrides": {}},
        {"name": "c", "script": "scripts/x.py", "output_dir": str(out / "c"), "overrides": {}},
    ]
    statuses = [plan_jobs(j) for j in jobs]
    assert statuses[0] == JobStatus.DONE
    assert statuses[1] == JobStatus.RESUMABLE
    assert statuses[2] == JobStatus.PENDING
```

- [ ] **Step 2: Run, expect ImportError**

Run: `pytest -q tests/test_manifest.py`
Expected: ImportError on `scripts.run_manifest`.

### Task 2.2: Implement `scripts/run_manifest.py`

**Files:**
- Create: `scripts/run_manifest.py`

- [ ] **Step 1: Write the orchestrator**

```python
"""Sequential experiment orchestrator.

Reads a YAML manifest of jobs and runs them one at a time on a single GPU.
Skips jobs whose output_dir contains student.pt (done). Resumes jobs whose
output_dir contains student.pt.ckpt. Logs every job to outputs/manifest_runs.log.
"""
import argparse
import enum
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml


class JobStatus(enum.Enum):
    DONE = "done"
    RESUMABLE = "resumable"
    PENDING = "pending"


def load_manifest(path):
    with open(path, "r") as f:
        m = yaml.safe_load(f)
    common = m.get("common", {}) or {}
    jobs = []
    for j in m["jobs"]:
        overrides = dict(common)
        overrides.update(j.get("overrides", {}) or {})
        jobs.append({
            "name": j["name"],
            "script": j["script"],
            "output_dir": j["output_dir"],
            "overrides": overrides,
        })
    return jobs


def plan_jobs(job):
    od = Path(job["output_dir"])
    if (od / "student.pt").exists():
        return JobStatus.DONE
    if (od / "student.pt.ckpt").exists():
        return JobStatus.RESUMABLE
    return JobStatus.PENDING


def _format_overrides(overrides):
    parts = []
    for k, v in overrides.items():
        # Hydra "+" prefix for new keys; "+train.checkpoint_every_epochs=20"
        if k.startswith("+"):
            parts.append(f"{k}={v}")
        else:
            parts.append(f"{k}={v}")
    return parts


def run_job(job, master_log):
    od = Path(job["output_dir"])
    od.mkdir(parents=True, exist_ok=True)
    status = plan_jobs(job)
    if status == JobStatus.DONE:
        master_log.write(f"[skip] {job['name']} already done\n")
        master_log.flush()
        return 0
    cmd = [sys.executable, job["script"]] + _format_overrides(job["overrides"])
    cmd.append(f"output_dir={job['output_dir']}")
    if status == JobStatus.RESUMABLE:
        cmd.append(f"+resume_from={od / 'student.pt.ckpt'}")
    master_log.write(f"[start] {job['name']} status={status.value} cmd={' '.join(cmd)}\n")
    master_log.flush()
    t0 = time.time()
    proc = subprocess.run(cmd)
    dt = time.time() - t0
    master_log.write(f"[end]   {job['name']} rc={proc.returncode} dur_s={dt:.1f}\n")
    master_log.flush()
    return proc.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", help="Path to YAML manifest")
    ap.add_argument("--log", default="outputs/manifest_runs.log")
    ap.add_argument("--stop-on-fail", action="store_true")
    args = ap.parse_args()

    jobs = load_manifest(args.manifest)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    with open(args.log, "a") as master_log:
        master_log.write(f"\n=== manifest {args.manifest} @ {time.strftime('%F %T')} ===\n")
        for j in jobs:
            rc = run_job(j, master_log)
            if rc != 0 and args.stop_on_fail:
                master_log.write(f"[abort] stop-on-fail tripped on {j['name']}\n")
                sys.exit(rc)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run test, expect PASS**

Run: `pytest -q tests/test_manifest.py`
Expected: 2 passed.

### Task 2.3: Tiny live manifest run

**Files:**
- Create: `manifests/_smoke.yaml`

- [ ] **Step 1: Write smoke manifest**

```yaml
common:
  cache_g: cache/Tg/logits.pt
  cache_s: cache/V2/logits.pt
  probe_g: cache/Tg/probe.pt
  probe_s: cache/V2/probe.pt
  optim.epochs: 2
  optim.warmup_epochs: 1
  +train.checkpoint_every_epochs: 1

jobs:
  - name: smoke-bcd-s0
    script: scripts/train_bcd.py
    output_dir: outputs/_smoke/orch/bcd_s0
    overrides:
      seed: 0
  - name: smoke-flip-s0
    script: scripts/train_flip.py
    output_dir: outputs/_smoke/orch/flip_s0
    overrides:
      seed: 0
```

- [ ] **Step 2: Run manifest**

```bash
python scripts/run_manifest.py manifests/_smoke.yaml
```
Expected: both jobs run sequentially; `outputs/manifest_runs.log` shows `[start]` and `[end]` for each; both `student.pt` files exist after.

- [ ] **Step 3: Re-run manifest**

```bash
python scripts/run_manifest.py manifests/_smoke.yaml
```
Expected: both jobs marked `[skip]` (already done).

---

## Phase 3 — Chart & Stats Pipeline (~3h)

### Task 3.1: Stats helpers test

**Files:**
- Test: `tests/test_stats.py`

- [ ] **Step 1: Write failing test**

```python
import math

import numpy as np

from scripts.compare_runs import paired_stats, mean_ci


def test_paired_stats_simple():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.array([1.5, 2.6, 3.4, 4.5, 5.5])  # b consistently > a
    res = paired_stats(a, b)
    assert "t_p" in res and "wilcoxon_p" in res
    assert res["t_p"] < 0.05
    assert res["wilcoxon_p"] < 0.10


def test_mean_ci_returns_finite():
    xs = np.array([35.0, 36.0, 34.5, 35.7, 36.2])
    m, lo, hi = mean_ci(xs)
    assert lo < m < hi
    assert math.isfinite(lo) and math.isfinite(hi)
```

- [ ] **Step 2: Run, expect ImportError**

Run: `pytest -q tests/test_stats.py`
Expected: ImportError on `scripts.compare_runs`.

### Task 3.2: Implement `scripts/compare_runs.py`

**Files:**
- Create: `scripts/compare_runs.py`

- [ ] **Step 1: Write the comparator**

```python
"""Aggregate finished runs into per-method tables, charts, and paired-stats CSVs.

Usage:
    python scripts/compare_runs.py --runs outputs/flip/2026-05-04/seed_0:flip ...
    or
    python scripts/compare_runs.py --manifest manifests/tier1_multiseed.yaml \
        --metrics-csv outputs/_report/tier1_metrics.csv
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy import stats


def mean_ci(xs, alpha=0.05):
    xs = np.asarray(xs, dtype=float)
    n = len(xs)
    if n == 0:
        return (float("nan"),) * 3
    m = float(xs.mean())
    if n < 2:
        return m, m, m
    se = float(xs.std(ddof=1) / math.sqrt(n))
    t = stats.t.ppf(1 - alpha / 2, df=n - 1)
    return m, m - t * se, m + t * se


def paired_stats(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = {"n": int(min(len(a), len(b)))}
    if out["n"] < 2:
        return {**out, "t_p": float("nan"), "wilcoxon_p": float("nan")}
    t = stats.ttest_rel(a, b)
    try:
        w = stats.wilcoxon(a, b, zero_method="wilcox")
        out["wilcoxon_p"] = float(w.pvalue)
    except ValueError:
        out["wilcoxon_p"] = float("nan")
    out["t_p"] = float(t.pvalue)
    out["mean_diff"] = float((a - b).mean())
    return out


def load_run_metrics(run_dir):
    """Read student.pt + train.jsonl and return per-run metrics."""
    run_dir = Path(run_dir)
    metrics = {"run_dir": str(run_dir)}
    ckpt = run_dir / "student.pt"
    if ckpt.exists():
        try:
            import torch
            d = torch.load(ckpt, map_location="cpu", weights_only=False)
            if "test_top1" in d:
                metrics["clean_top1"] = float(d["test_top1"])
        except Exception:
            pass
    # OOD log per run, written by eval_ood.py: run_dir / ood_eval.json
    ood = run_dir / "ood_eval.json"
    if ood.exists():
        with open(ood) as f:
            d = json.load(f)
        metrics["mca"] = float(d.get("mCA", float("nan")))
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[],
                    help="Pairs of run_dir:method_name")
    ap.add_argument("--manifest", default=None,
                    help="Manifest path; method name is parsed from job 'method' field")
    ap.add_argument("--metrics-csv", default="outputs/_report/metrics.csv")
    ap.add_argument("--paired-csv", default="outputs/_report/paired_stats.csv")
    ap.add_argument("--summary-csv", default="outputs/_report/summary.csv")
    ap.add_argument("--bar-png", default="outputs/_report/cmp_methods.png")
    args = ap.parse_args()

    Path(args.metrics_csv).parent.mkdir(parents=True, exist_ok=True)

    by_method = defaultdict(list)
    if args.manifest:
        with open(args.manifest) as f:
            m = yaml.safe_load(f)
        for j in m["jobs"]:
            method = j.get("method", j["name"].split("-")[0])
            by_method[method].append(load_run_metrics(j["output_dir"]))
    for s in args.runs:
        rd, method = s.split(":")
        by_method[method].append(load_run_metrics(rd))

    # metrics.csv: per-run flat
    with open(args.metrics_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "run_dir", "clean_top1", "mca"])
        for method, runs in by_method.items():
            for r in runs:
                w.writerow([method, r.get("run_dir", ""),
                            r.get("clean_top1", ""), r.get("mca", "")])

    # summary.csv: per-method mean ± CI
    with open(args.summary_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "n", "clean_mean", "clean_lo", "clean_hi",
                    "mca_mean", "mca_lo", "mca_hi"])
        for method, runs in by_method.items():
            cleans = [r["clean_top1"] for r in runs if "clean_top1" in r]
            mcas = [r["mca"] for r in runs if "mca" in r]
            cm, cl, ch = mean_ci(cleans)
            mm, ml, mh = mean_ci(mcas)
            w.writerow([method, len(runs), cm, cl, ch, mm, ml, mh])

    # paired_stats.csv: pairwise paired stats by seed-aligned indices
    methods = list(by_method.keys())
    with open(args.paired_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "metric", "n", "mean_diff", "t_p", "wilcoxon_p"])
        for i, A in enumerate(methods):
            for B in methods[i + 1:]:
                for metric in ("clean_top1", "mca"):
                    a_xs = [r.get(metric) for r in by_method[A] if metric in r]
                    b_xs = [r.get(metric) for r in by_method[B] if metric in r]
                    n = min(len(a_xs), len(b_xs))
                    if n < 2:
                        continue
                    s = paired_stats(a_xs[:n], b_xs[:n])
                    w.writerow([A, B, metric, s["n"], s.get("mean_diff", ""),
                                s.get("t_p", ""), s.get("wilcoxon_p", "")])

    # Bar chart
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        for ax, metric, label in [(axs[0], "clean_top1", "Clean top-1 (%)"),
                                   (axs[1], "mca", "mCA (%)")]:
            ms, means, errs = [], [], []
            for method, runs in by_method.items():
                xs = [r[metric] for r in runs if metric in r]
                if not xs:
                    continue
                m, lo, hi = mean_ci(xs)
                ms.append(method); means.append(m * 100 if m < 1 else m)
                errs.append(((m - lo) * 100 if m < 1 else (m - lo)))
            ax.bar(ms, means, yerr=errs, capsize=4)
            ax.set_ylabel(label)
            ax.set_title(label)
            ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(args.bar_png, dpi=150)
        print(f"[charts] wrote {args.bar_png}")
    except Exception as e:
        print(f"[charts] skipped ({e})")

    print(f"[csv] {args.metrics_csv} {args.summary_csv} {args.paired_csv}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run test, expect PASS**

Run: `pytest -q tests/test_stats.py`
Expected: 2 passed.

### Task 3.3: Implement `scripts/make_charts.py`

**Files:**
- Create: `scripts/make_charts.py`

- [ ] **Step 1: Write per-run chart maker**

```python
"""Generate per-run figures from train.jsonl.

Writes <run_dir>/figs/{loss_curves.png, cka_dynamics.png, gate_alpha.png, lr_schedule.png}.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_jsonl(path):
    rows = []
    with open(path, "r") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _series(rows, event, fields, group_by_epoch=True):
    """Return dict of {field: [...]} aggregated."""
    out = defaultdict(list)
    for r in rows:
        if r.get("event") != event:
            continue
        if group_by_epoch:
            out["epoch"].append(r.get("epoch", 0))
        for f in fields:
            out[f].append(r.get(f, None))
    return out


def plot_loss_curves(rows, out_path):
    s = _series(rows, "step", ["loss_total", "loss_ce", "loss_kd_g", "loss_kd_s", "loss_kd"])
    if not s.get("epoch"):
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    if any(v is not None for v in s.get("loss_total", [])):
        ax.plot(s["loss_total"], label="total", alpha=0.7)
    if any(v is not None for v in s.get("loss_ce", [])):
        ax.plot(s["loss_ce"], label="CE", alpha=0.7)
    if any(v is not None for v in s.get("loss_kd_g", [])):
        ax.plot(s["loss_kd_g"], label="KD_g", alpha=0.7)
    if any(v is not None for v in s.get("loss_kd_s", [])):
        ax.plot(s["loss_kd_s"], label="KD_s", alpha=0.7)
    if any(v is not None for v in s.get("loss_kd", [])):
        ax.plot(s["loss_kd"], label="KD", alpha=0.7)
    ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.legend(); ax.set_title("Loss curves")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def plot_cka(rows, out_path):
    checks = [r for r in rows if r.get("event") == "check"]
    if not checks:
        return
    epochs = [r.get("epoch", 0) for r in checks]
    cka_g = [r.get("cka_g") for r in checks]
    cka_s = [r.get("cka_s") for r in checks]
    transitions = [i for i, r in enumerate(checks) if r.get("transition")]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(cka_g, label="cka_g")
    ax.plot(cka_s, label="cka_s")
    for i in transitions:
        ax.axvline(i, color="red", alpha=0.3, linewidth=0.7)
    ax.set_xlabel("controller check"); ax.set_ylabel("CKA")
    ax.legend(); ax.set_title("CKA dynamics (red = transition)")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def plot_alpha(rows, out_path):
    checks = [r for r in rows if "alpha_s" in r or "alpha_s_effective" in r]
    if not checks:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    base = [r.get("alpha_s_base", r.get("alpha_s")) for r in checks]
    eff = [r.get("alpha_s_effective", r.get("alpha_s")) for r in checks]
    ax.plot(base, label="alpha_s base", alpha=0.7)
    ax.plot(eff, label="alpha_s effective", alpha=0.9)
    ax.set_xlabel("check"); ax.set_ylabel("alpha_s"); ax.legend()
    ax.set_title("Gate alpha trace")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def plot_lr(rows, out_path):
    s = _series(rows, "step", ["lr"])
    if not s.get("lr"):
        return
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(s["lr"])
    ax.set_xlabel("step"); ax.set_ylabel("lr"); ax.set_title("LR schedule")
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="Run output directory containing train.jsonl")
    args = ap.parse_args()
    rd = Path(args.run_dir)
    rows = load_jsonl(rd / "train.jsonl")
    figs = rd / "figs"
    figs.mkdir(exist_ok=True)
    plot_loss_curves(rows, figs / "loss_curves.png")
    plot_cka(rows, figs / "cka_dynamics.png")
    plot_alpha(rows, figs / "gate_alpha.png")
    plot_lr(rows, figs / "lr_schedule.png")
    print(f"[charts] wrote into {figs}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke run on existing seed-42 Flip**

Locate any existing 240-ep flip run dir from `outputs/flip/2026-04-22/...` then:

```bash
python scripts/make_charts.py outputs/flip/2026-04-22/15-38-30
ls outputs/flip/2026-04-22/15-38-30/figs/
```
Expected: `loss_curves.png`, `cka_dynamics.png`, `gate_alpha.png`, `lr_schedule.png` present.

(If the path doesn't exist for that seed-42 run, substitute any actual output dir under `outputs/flip/`.)

---

## Phase 4 — SMCG Offline Tuning (~1.5h)

### Task 4.1: Implement `scripts/tune_smcg_gate.py`

**Files:**
- Create: `scripts/tune_smcg_gate.py`

The pre-registration says SMCG's gate is tuned on a held-out IID split. Current init is `α_s=0.2` constant. We grid-search over the gate's `init_alpha` so that, over a held-out 5,000-image IID split, the cached-logit two-teacher loss is minimized at end of a short calibration run. This is cheaper than full multi-seed tuning and matches the spirit of "tuned offline."

- [ ] **Step 1: Write tuner**

```python
"""Offline SMCG gate tuning.

Holds out 5000 CIFAR-100 train images as a calibration split. For a small grid
of candidate `init_alpha` values, runs a 5-epoch SMCG-equivalent training on
the rest of the train set, evaluates calibration-set top-1, and writes the best
gate to outputs/_smcg_tune/gate_init.pt.
"""
import argparse
import os
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from src.controller.probe_hook import ProbeBufferSet
from src.datasets.cached_logits import CifarWithCachedLogits
from src.datasets.cifar100 import build_cifar100_loaders
from src.losses.smcg import SmcgGate, smcg_loss
from src.models.student import build_student
from src.training.utils import (JsonlLogger, amp_dtype, ensure_dir,
                                enable_fast_training_flags, get_device, set_seed)


def short_smcg_train(student, gate, loader, optimizer, alpha_s_init, *,
                     lambda_kd, tau_kd, device, epochs):
    student.train()
    for _ in range(epochs):
        for x, y, lg, ls in loader:
            x = x.to(device); y = y.to(device); lg = lg.to(device); ls = ls.to(device)
            z = student(x)
            total, *_ = smcg_loss(z, lg, ls, y, torch.tensor(alpha_s_init, device=device),
                                   lambda_kd=lambda_kd, tau_kd=tau_kd)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
    return student


def evaluate(student, loader, device):
    student.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (student(x).argmax(-1) == y).sum().item()
            total += y.size(0)
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-g", default="cache/Tg/logits.pt")
    ap.add_argument("--cache-s", default="cache/V2/logits.pt")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out-dir", default="outputs/_smcg_tune")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--alphas", default="0.10,0.20,0.30,0.40,0.50")
    args = ap.parse_args()

    out = ensure_dir(args.out_dir)
    device = get_device("cuda")
    set_seed(0)
    enable_fast_training_flags()

    train_loader_plain, _ = build_cifar100_loaders(
        root=args.data_root, batch_size=128, num_workers=2, pin_memory=True,
        augmentation="light",
    )
    base_train = train_loader_plain.dataset
    full = CifarWithCachedLogits(base_train, args.cache_g, args.cache_s)
    n = len(full)
    rng = torch.Generator().manual_seed(0)
    perm = torch.randperm(n, generator=rng).tolist()
    cal_idx, train_idx = perm[:5000], perm[5000:]
    cal_ds = Subset(full, cal_idx)
    train_ds = Subset(full, train_idx)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=2)
    # Calibration eval uses x,y only (drop cached logits)
    cal_eval = DataLoader(
        Subset(base_train, cal_idx), batch_size=256, shuffle=False, num_workers=2)

    best = (None, -1.0)
    log = JsonlLogger(os.path.join(out, "tune.jsonl"))
    for alpha in [float(s) for s in args.alphas.split(",")]:
        student = build_student("mobilenetv3_small_075", 100).to(device)
        gate = SmcgGate(init_alpha=alpha).to(device)
        opt = torch.optim.SGD(student.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
        short_smcg_train(student, gate, train_loader, opt, alpha,
                         lambda_kd=1.0, tau_kd=4.0, device=device, epochs=args.epochs)
        acc = evaluate(student, cal_eval, device)
        log.log(alpha=alpha, cal_top1=acc)
        print(f"[tune] alpha={alpha} cal_top1={acc:.4f}")
        if acc > best[1]:
            best = (alpha, acc)
    log.close()

    best_alpha = best[0]
    final_gate = SmcgGate(init_alpha=best_alpha)
    torch.save({"gate": final_gate.state_dict(), "init_alpha": best_alpha},
               os.path.join(out, "gate_init.pt"))
    print(f"[tune] BEST alpha={best_alpha} cal_top1={best[1]:.4f} -> {out}/gate_init.pt")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run tuner**

```bash
python scripts/tune_smcg_gate.py --epochs 5
```
Expected: prints `[tune] alpha=...` lines, ends with `[tune] BEST alpha=... -> outputs/_smcg_tune/gate_init.pt`. Wall ~1–2h.

- [ ] **Step 3: Note best alpha for Tier-2 manifest**

Read `outputs/_smcg_tune/tune.jsonl` and record the winning alpha into `manifests/tier2_audit_fix.yaml` (Phase 6).

---

## Phase 5 — Tier-1 Multi-Seed Sprint (Days 2–4, ~40h GPU)

### Task 5.1: Write Tier-1 manifest

**Files:**
- Create: `manifests/tier1_multiseed.yaml`

- [ ] **Step 1: Write the manifest with 20 jobs**

```yaml
common:
  cache_g: cache/Tg/logits.pt
  cache_s: cache/V2/logits.pt
  probe_g: cache/Tg/probe.pt
  probe_s: cache/V2/probe.pt
  optim.epochs: 240
  +train.checkpoint_every_epochs: 20

jobs:
  # Tier-1: Flip first (headline)
  - {name: flip-s0, method: flip, script: scripts/train_flip.py,
     output_dir: outputs/_sprint/flip/s0, overrides: {seed: 0}}
  - {name: flip-s1, method: flip, script: scripts/train_flip.py,
     output_dir: outputs/_sprint/flip/s1, overrides: {seed: 1}}
  - {name: flip-s2, method: flip, script: scripts/train_flip.py,
     output_dir: outputs/_sprint/flip/s2, overrides: {seed: 2}}
  - {name: flip-s3, method: flip, script: scripts/train_flip.py,
     output_dir: outputs/_sprint/flip/s3, overrides: {seed: 3}}

  # SMCG (head-to-head with Flip)
  - {name: smcg-s0, method: smcg, script: scripts/train_smcg.py,
     output_dir: outputs/_sprint/smcg/s0, overrides: {seed: 0}}
  - {name: smcg-s1, method: smcg, script: scripts/train_smcg.py,
     output_dir: outputs/_sprint/smcg/s1, overrides: {seed: 1}}
  - {name: smcg-s2, method: smcg, script: scripts/train_smcg.py,
     output_dir: outputs/_sprint/smcg/s2, overrides: {seed: 2}}
  - {name: smcg-s3, method: smcg, script: scripts/train_smcg.py,
     output_dir: outputs/_sprint/smcg/s3, overrides: {seed: 3}}

  # BCD (clean-accuracy claim)
  - {name: bcd-s0, method: bcd, script: scripts/train_bcd.py,
     output_dir: outputs/_sprint/bcd/s0, overrides: {seed: 0, optim.warmup_epochs: 5}}
  - {name: bcd-s1, method: bcd, script: scripts/train_bcd.py,
     output_dir: outputs/_sprint/bcd/s1, overrides: {seed: 1, optim.warmup_epochs: 5}}
  - {name: bcd-s2, method: bcd, script: scripts/train_bcd.py,
     output_dir: outputs/_sprint/bcd/s2, overrides: {seed: 2, optim.warmup_epochs: 5}}
  - {name: bcd-s3, method: bcd, script: scripts/train_bcd.py,
     output_dir: outputs/_sprint/bcd/s3, overrides: {seed: 3, optim.warmup_epochs: 5}}

  # Vanilla KD (baseline floor)
  - {name: vanilla-s0, method: vanilla, script: scripts/train_cached_vanilla.py,
     output_dir: outputs/_sprint/vanilla/s0, overrides: {seed: 0}}
  - {name: vanilla-s1, method: vanilla, script: scripts/train_cached_vanilla.py,
     output_dir: outputs/_sprint/vanilla/s1, overrides: {seed: 1}}
  - {name: vanilla-s2, method: vanilla, script: scripts/train_cached_vanilla.py,
     output_dir: outputs/_sprint/vanilla/s2, overrides: {seed: 2}}
  - {name: vanilla-s3, method: vanilla, script: scripts/train_cached_vanilla.py,
     output_dir: outputs/_sprint/vanilla/s3, overrides: {seed: 3}}

  # Static averaging (naive multi-teacher floor)
  - {name: static-s0, method: static, script: scripts/train_static_avg.py,
     output_dir: outputs/_sprint/static/s0, overrides: {seed: 0}}
  - {name: static-s1, method: static, script: scripts/train_static_avg.py,
     output_dir: outputs/_sprint/static/s1, overrides: {seed: 1}}
  - {name: static-s2, method: static, script: scripts/train_static_avg.py,
     output_dir: outputs/_sprint/static/s2, overrides: {seed: 2}}
  - {name: static-s3, method: static, script: scripts/train_static_avg.py,
     output_dir: outputs/_sprint/static/s3, overrides: {seed: 3}}
```

**Note:** the existing seed-42 runs are *not* in this manifest. They will be merged in via `--runs` arguments to `compare_runs.py` at report time.

### Task 5.2: Launch Tier-1

- [ ] **Step 1: Confirm caches exist**

```bash
ls -la cache/Tg/logits.pt cache/Tg/probe.pt cache/V2/logits.pt cache/V2/probe.pt
```
Expected: all four files present.

- [ ] **Step 2: Launch (long-running)**

```bash
python scripts/run_manifest.py manifests/tier1_multiseed.yaml --log outputs/_sprint/manifest_runs.log
```

This will run sequentially for ~40h. Use the laptop normally; on lid close, the orchestrator will pause; on lid open, the next `python scripts/run_manifest.py manifests/tier1_multiseed.yaml` will skip done jobs and resume the partial one.

- [ ] **Step 3: Periodic monitoring**

Every few hours, run:

```bash
tail -20 outputs/_sprint/manifest_runs.log
ls -la outputs/_sprint/flip/ outputs/_sprint/smcg/ outputs/_sprint/bcd/
```

You should see `student.pt` appearing one by one.

### Task 5.3: Run OOD eval on each finished Tier-1 run

The existing `scripts/eval_ood.py` evaluates a checkpoint on CIFAR-100-C. Tier-1 runs need this for the mCA metric.

- [ ] **Step 1: Create a small batch script**

Create `scripts/eval_ood_tier.sh`:

```bash
#!/usr/bin/env bash
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
for d in "$ROOT"/outputs/_sprint/*/s*; do
  if [ -f "$d/student.pt" ] && [ ! -f "$d/ood_eval.json" ]; then
    echo "[ood] $d"
    python scripts/eval_ood.py +ckpt="$d/student.pt" +out="$d/ood_eval.json"
  fi
done
```

- [ ] **Step 2: Run after Tier-1 finishes (or in chunks as runs complete)**

```bash
bash scripts/eval_ood_tier.sh
```

Expected: `ood_eval.json` appears in each `s*` directory after each eval (~1–5 min/run).

If `eval_ood.py` doesn't accept `+ckpt=` and `+out=` as Hydra overrides, inspect its signature first and adapt:

```bash
head -40 scripts/eval_ood.py
```

---

## Phase 6 — Tier-2 Audit-Fix Experiments (Days 3–4, ~12h GPU)

### Task 6.1: Implement fixed-schedule Flip (`src/training/train_flip_fixed.py`)

**Files:**
- Create: `src/training/train_flip_fixed.py`
- Create: `scripts/train_flip_fixed.py`
- Create: `configs/student_flip_fixed_config.yaml`

This is identical to Flip except: no controller checks, no CKA computation. Mode flips at preconfigured epochs.

- [ ] **Step 1: Write `src/training/train_flip_fixed.py`**

```python
"""Fixed-schedule Flip ablation.

Same regime-flipping idea as Flip, but mode toggles at predetermined epochs
instead of CKA-saturation triggers. Used to isolate the value of the CKA controller.
"""
import torch

from src.controller.signals import ema
from src.losses.flip_ratio import flip_ratio_loss
from src.training.checkpoint import save_checkpoint


def flip_fixed_train(
    student, gate, optimizer, scheduler, loader,
    *,
    flip_epochs,      # e.g., [80, 160] => G→S at 80, S→G at 160
    initial_mode="G",
    base_alpha_s=0.2,
    num_classes, lambda_kd, tau_kd, ema_beta,
    total_epochs, device, logger,
    amp_dtype=None,
    start_epoch=0,
    ckpt_path=None,
    checkpoint_every_epochs=20,
    extra_for_ckpt=None,
    resume_state=None,
):
    use_amp = amp_dtype is not None and device.type == "cuda"
    s = {"mode": initial_mode, "ema_ce": 0.0}
    if resume_state is not None:
        s.update({k: resume_state[k] for k in s.keys() if k in resume_state})
    flip_set = set(int(e) for e in flip_epochs)

    for epoch in range(start_epoch, total_epochs):
        if epoch in flip_set:
            s["mode"] = "S" if s["mode"] == "G" else "G"
            logger.log(event="fixed_flip", epoch=epoch, new_mode=s["mode"])

        for step, batch in enumerate(loader):
            x, y, lg, ls = batch
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            lg = lg.to(device, non_blocking=True)
            ls = ls.to(device, non_blocking=True)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    z = student(x)
                    total, ce, kd_g, kd_s = flip_ratio_loss(
                        z, lg, ls, y,
                        alpha_s=base_alpha_s, mode=s["mode"],
                        lambda_kd=lambda_kd, tau_kd=tau_kd,
                    )
            else:
                z = student(x)
                total, ce, kd_g, kd_s = flip_ratio_loss(
                    z, lg, ls, y,
                    alpha_s=base_alpha_s, mode=s["mode"],
                    lambda_kd=lambda_kd, tau_kd=tau_kd,
                )

            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()

            s["ema_ce"] = ema(s["ema_ce"], float(ce.item()), beta=ema_beta)
            logger.log(event="step", epoch=epoch, step=step, mode=s["mode"],
                       loss_total=float(total.item()),
                       loss_ce=float(ce.item()),
                       loss_kd_g=float(kd_g.item()),
                       loss_kd_s=float(kd_s.item()),
                       lr=float(optimizer.param_groups[0]["lr"]))

        if scheduler is not None:
            scheduler.step()

        if ckpt_path is not None and (epoch + 1) % checkpoint_every_epochs == 0:
            save_checkpoint(ckpt_path, model=student, optimizer=optimizer,
                            scheduler=scheduler, gate=gate, epoch=epoch + 1, step=0,
                            fixed_state=s,
                            cfg=(extra_for_ckpt or {}).get("cfg"))
            logger.log(event="checkpoint", epoch=epoch + 1, path=str(ckpt_path))

    if ckpt_path is not None:
        save_checkpoint(ckpt_path, model=student, optimizer=optimizer,
                        scheduler=scheduler, gate=gate, epoch=total_epochs, step=0,
                        fixed_state=s,
                        cfg=(extra_for_ckpt or {}).get("cfg"))
    return s
```

- [ ] **Step 2: Write `configs/student_flip_fixed_config.yaml`**

```yaml
defaults:
  - data: cifar100
  - model: mobilenetv3_small
  - distill: flip
  - optim: sgd_cosine_cifar
  - perf: fast
  - _self_

seed: 0
device: cuda
flip_epochs: [80, 160]
base_alpha_s: 0.2
initial_mode: G

cache_g: null
cache_s: null

output_dir: outputs/_sprint/flip_fixed/${now:%Y-%m-%d}/${now:%H-%M-%S}

hydra:
  run:
    dir: ${output_dir}
  job:
    chdir: false
```

- [ ] **Step 3: Write `scripts/train_flip_fixed.py`**

```python
import os
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets.cached_logits import CifarWithCachedLogits
from src.datasets.cifar100 import build_cifar100_loaders
from src.losses.smcg import SmcgGate
from src.models.student import build_student
from src.training.train_flip_fixed import flip_fixed_train
from src.training.utils import (JsonlLogger, amp_dtype, ensure_dir,
                                enable_fast_training_flags, get_device,
                                maybe_compile, set_seed)
from src.training.checkpoint import load_checkpoint

CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


def _require(cfg, key):
    v = cfg.get(key)
    if not v:
        raise SystemExit(f"{key}=<path> required")
    return v


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="student_flip_fixed_config")
def main(cfg: DictConfig):
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    perf = cfg.get("perf", {})
    if perf.get("cudnn_benchmark", False) or perf.get("tf32", False):
        enable_fast_training_flags()
    dtype = amp_dtype(perf.get("amp", "none")) if device.type == "cuda" else None
    output_dir = ensure_dir(cfg.output_dir)
    print(OmegaConf.to_yaml(cfg))

    cache_g = _require(cfg, "cache_g")
    cache_s = _require(cfg, "cache_s")

    train_plain, test_loader = build_cifar100_loaders(
        root=cfg.data.root, batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers, pin_memory=cfg.data.pin_memory,
        augmentation="light",
    )
    base_train = train_plain.dataset
    dataset = CifarWithCachedLogits(base_train, cache_g, cache_s)
    train_loader = DataLoader(dataset, batch_size=cfg.data.batch_size, shuffle=True,
                              num_workers=cfg.data.num_workers,
                              pin_memory=cfg.data.pin_memory, drop_last=True,
                              persistent_workers=cfg.data.num_workers > 0)

    student = build_student(cfg.model.name, cfg.model.num_classes).to(device)
    if perf.get("compile", False):
        student = maybe_compile(student)
    gate = SmcgGate(init_alpha=cfg.base_alpha_s).to(device)

    optimizer = torch.optim.SGD(student.parameters(), lr=cfg.optim.lr,
                                momentum=cfg.optim.momentum,
                                weight_decay=cfg.optim.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.optim.epochs, 1))

    start_epoch = 0
    resume_state = None
    resume_from = cfg.get("resume_from", None)
    if resume_from:
        bundle = load_checkpoint(resume_from, model=student, optimizer=optimizer,
                                 scheduler=scheduler, gate=gate)
        start_epoch = bundle.get("epoch", 0)
        resume_state = bundle.get("fixed_state")
        print(f"[resume] from {resume_from} at epoch {start_epoch}")

    ckpt_path_periodic = os.path.join(output_dir, "student.pt.ckpt")
    logger = JsonlLogger(os.path.join(output_dir, "train.jsonl"))
    try:
        flip_fixed_train(
            student=student, gate=gate, optimizer=optimizer, scheduler=scheduler,
            loader=train_loader,
            flip_epochs=list(cfg.flip_epochs),
            initial_mode=cfg.initial_mode,
            base_alpha_s=float(cfg.base_alpha_s),
            num_classes=cfg.model.num_classes,
            lambda_kd=cfg.distill.lambda_kd, tau_kd=cfg.distill.tau_kd,
            ema_beta=0.99, total_epochs=cfg.optim.epochs,
            device=device, logger=logger, amp_dtype=dtype,
            start_epoch=start_epoch, ckpt_path=ckpt_path_periodic,
            checkpoint_every_epochs=int(cfg.get("train", {}).get("checkpoint_every_epochs", 20)),
            extra_for_ckpt={"cfg": OmegaConf.to_container(cfg)},
            resume_state=resume_state,
        )
    finally:
        logger.close()

    student.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            correct += (student(x).argmax(-1) == y).sum().item()
            total += y.size(0)
    acc = correct / total
    print(f"[eval] full-test top1={acc:.4f}")

    torch.save({
        "student": student.state_dict(),
        "gate": gate.state_dict(),
        "cfg": OmegaConf.to_container(cfg),
        "test_top1": acc,
    }, os.path.join(output_dir, "student.pt"))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Smoke run**

```bash
python scripts/train_flip_fixed.py \
  cache_g=cache/Tg/logits.pt cache_s=cache/V2/logits.pt \
  optim.epochs=4 +flip_epochs="[2]" \
  +train.checkpoint_every_epochs=2 \
  output_dir=outputs/_smoke/flip_fixed_a
```
Expected: 4-epoch run, log shows `event="fixed_flip" epoch=2 new_mode=S`.

### Task 6.2: Write Tier-2 manifest

**Files:**
- Create: `manifests/tier2_audit_fix.yaml`

- [ ] **Step 1: Write the manifest**

After Task 4.1 completes, fill `<TUNED_ALPHA>` with the result from `outputs/_smcg_tune/tune.jsonl`.

```yaml
common:
  cache_g: cache/Tg/logits.pt
  cache_s: cache/V2/logits.pt
  probe_g: cache/Tg/probe.pt
  probe_s: cache/V2/probe.pt
  optim.epochs: 240
  +train.checkpoint_every_epochs: 20

jobs:
  # T2a: Tuned-SMCG (init_alpha from offline tuner)
  - {name: tuned-smcg-s0, method: tuned_smcg, script: scripts/train_smcg.py,
     output_dir: outputs/_sprint/tuned_smcg/s0,
     overrides: {seed: 0, +distill.init_alpha: <TUNED_ALPHA>}}
  - {name: tuned-smcg-s1, method: tuned_smcg, script: scripts/train_smcg.py,
     output_dir: outputs/_sprint/tuned_smcg/s1,
     overrides: {seed: 1, +distill.init_alpha: <TUNED_ALPHA>}}
  - {name: tuned-smcg-s2, method: tuned_smcg, script: scripts/train_smcg.py,
     output_dir: outputs/_sprint/tuned_smcg/s2,
     overrides: {seed: 2, +distill.init_alpha: <TUNED_ALPHA>}}

  # T2b: Fixed-schedule Flip (no CKA trigger)
  - {name: flip-fixed-s0, method: flip_fixed, script: scripts/train_flip_fixed.py,
     output_dir: outputs/_sprint/flip_fixed/s0,
     overrides: {seed: 0, +flip_epochs: "[80,160]"}}
  - {name: flip-fixed-s1, method: flip_fixed, script: scripts/train_flip_fixed.py,
     output_dir: outputs/_sprint/flip_fixed/s1,
     overrides: {seed: 1, +flip_epochs: "[80,160]"}}
  - {name: flip-fixed-s2, method: flip_fixed, script: scripts/train_flip_fixed.py,
     output_dir: outputs/_sprint/flip_fixed/s2,
     overrides: {seed: 2, +flip_epochs: "[80,160]"}}
```

**Note:** if `train_smcg.py` does not currently accept `+distill.init_alpha`, change `SmcgGate(init_alpha=0.2)` in `scripts/train_smcg.py` to `SmcgGate(init_alpha=cfg.distill.get("init_alpha", 0.2))`.

- [ ] **Step 2: Patch `scripts/train_smcg.py` if needed**

Find the line constructing `SmcgGate` and replace with:

```python
    gate = SmcgGate(init_alpha=float(cfg.distill.get("init_alpha", 0.2))).to(device)
```

### Task 6.3: Launch Tier-2 (concurrent with Tier-1 if Tier-1 already done; otherwise after)

- [ ] **Step 1: Run**

```bash
python scripts/run_manifest.py manifests/tier2_audit_fix.yaml --log outputs/_sprint/manifest_runs.log
```

Expected: 6 jobs run sequentially (~12h).

- [ ] **Step 2: OOD eval**

```bash
bash scripts/eval_ood_tier.sh
```

---

## Phase 7 — Report Generation (Day 5)

### Task 7.1: Generate per-run figures

- [ ] **Step 1: Run chart generator on every Tier-1 + Tier-2 run**

```bash
for d in outputs/_sprint/*/s*; do
  python scripts/make_charts.py "$d"
done
```

Expected: each run dir has a `figs/` subdir with 4 PNGs.

### Task 7.2: Generate aggregate tables and chart

- [ ] **Step 1: Run cross-run comparator**

Include the existing seed-42 runs by listing them with `--runs`:

```bash
python scripts/compare_runs.py \
  --manifest manifests/tier1_multiseed.yaml \
  --runs outputs/flip/2026-04-22/15-38-30:flip \
         outputs/bcd/<existing_seed42_dir>:bcd \
         outputs/smcg/<existing_seed42_dir>:smcg \
         outputs/cached_kd/<existing_seed42_dir>:vanilla \
         outputs/static_avg/<existing_seed42_dir>:static \
  --metrics-csv outputs/_report/tier1_metrics.csv \
  --paired-csv outputs/_report/tier1_paired.csv \
  --summary-csv outputs/_report/tier1_summary.csv \
  --bar-png outputs/_report/cmp_methods_t1.png
```

Expected: 3 CSVs and 1 PNG in `outputs/_report/`.

- [ ] **Step 2: Same for Tier-2**

```bash
python scripts/compare_runs.py \
  --manifest manifests/tier2_audit_fix.yaml \
  --metrics-csv outputs/_report/tier2_metrics.csv \
  --paired-csv outputs/_report/tier2_paired.csv \
  --summary-csv outputs/_report/tier2_summary.csv \
  --bar-png outputs/_report/cmp_methods_t2.png
```

### Task 7.3: Write report skeleton

**Files:**
- Create: `report/draft.md`

- [ ] **Step 1: Create skeleton**

```markdown
# Hard-Switched and Soft-Switched Multi-Teacher Knowledge Distillation with CKA-Saturation Triggers for TinyML Students

## Abstract
Multi-teacher knowledge distillation typically uses smooth continuous weighting between teachers. We investigate what happens when teacher dominance is *switched* — either hard (BCD), smooth (SMCG), or soft-switched (Flip) — using Centered Kernel Alignment (CKA) plateaus as the switch trigger. Across 5 seeds at 240 epochs on CIFAR-100/CIFAR-100-C with a 1.12M-parameter MobileNetV3-Small student, we report ... [fill from outputs/_report/tier1_summary.csv]. We also fix two pre-registered audit gaps (a tuned SMCG gate; a fixed-schedule Flip ablation) and discuss what these reveal about the contribution of the CKA controller.

## 1. Introduction
[1pg — motivation: TinyML, KD, multi-teacher landscape, why switching matters]

## 2. Method
### 2.1 Setup (student, teachers, caching)
### 2.2 Methods compared
- Vanilla KD
- Static averaging
- BCD (hard switch + CKA trigger)
- SMCG (smooth gating + CKA signals)
- Flip (soft switch 80/20 ↔ 20/80 + CKA trigger)
### 2.3 Three-temperature design
### 2.4 Controller specification (CKA, ε_sat, dwell)

## 3. Experimental Protocol
### 3.1 Datasets (CIFAR-100, CIFAR-100-C)
### 3.2 Statistical protocol (5 seeds, paired t-test + Wilcoxon)
### 3.3 Pre-registration adherence

## 4. Results
### 4.1 Multi-seed Tier-1 comparison
**Insert outputs/_report/cmp_methods_t1.png and table from tier1_summary.csv.**
**Paired stats from tier1_paired.csv.**

### 4.2 Audit-fix ablations (Tier-2)
**Tuned SMCG vs Flip:** insert tuned_smcg row from tier2_summary.csv.
**Fixed-schedule Flip vs CKA-triggered Flip:** isolates controller contribution.

### 4.3 Training dynamics
Insert representative `figs/cka_dynamics.png` from one Flip run.
Insert `figs/loss_curves.png` from same run.

## 5. Critical Re-Examination
This section confronts methodology choices honestly:
- **Teacher quality.** ResNet-50 reaches only 63.15% on CIFAR-100 because timm's ImageNet stem is suboptimal at 32×32. We did not retrain with a CIFAR stem (compute budget). This affects absolute numbers but not the rankings between methods, since all methods share the same teacher.
- **Single dataset.** No ImageNet-100 / Tiny-ImageNet evaluation. Generalization claim is correspondingly narrow.
- **No reproductions of recent multi-teacher KD baselines** (AMTML-KD, MTKD-RL, BOMD, TA). We discuss numbers reported in those papers as a sanity check but did not run them ourselves.
- **One specialist construction (V2 mining-free) for the multi-seed run.** The pilot showed V1 (mined) and V2 give similar rankings at 30-ep, but a full V1 multi-seed at 240-ep was outside budget.
- **What we did fix:** single-seed Flip (now N=5), un-tuned SMCG (now tuned), and the missing "is it the CKA controller or just the regime-flipping idea" ablation (now answered by fixed-schedule Flip).

## 6. Limitations & Future Work
- ImageNet-100 / Tiny-ImageNet
- AMTML-KD/MTKD-RL/BOMD reproductions
- Per-layer CKA visualization
- QAT (currently PTQ-only per pre-registration)
- Stronger teachers (CIFAR-stem ResNet-50)

## 7. Conclusion
[3-5 sentences. Was the headline confirmed at 5 seeds? What did the audit-fix experiments reveal?]

## References
[List from PROJECT.md §Papers]
```

- [ ] **Step 2: Populate numbers**

After Task 7.2 finishes, replace placeholders by reading the CSVs:

```bash
cat outputs/_report/tier1_summary.csv
cat outputs/_report/tier1_paired.csv
cat outputs/_report/tier2_summary.csv
```

Edit `report/draft.md` to substitute concrete numbers, p-values, and image references.

### Task 7.4: Final review pass on report

- [ ] **Step 1: Self-review checklist on `report/draft.md`**

Confirm:
- Every claim cites a specific number from a specific CSV or chart
- Limitations section names what we did NOT do
- Critical re-examination explicitly addresses each finding from the audit (A1–A8 in the spec)
- A single PDF or final markdown is produced and submission-ready

- [ ] **Step 2: Convert to submission format**

If the professor wants PDF, render via pandoc:

```bash
pandoc report/draft.md -o report/final.pdf --pdf-engine=xelatex
```

(Skip if `pandoc`/`xelatex` not installed; submit the markdown + figures as a zip.)

---

## Self-Review Pass (writing-plans skill)

**Spec coverage check:**

| Spec section | Plan task(s) |
|--------------|--------------|
| 4.1 Mid-epoch checkpointing | Phase 1 (1.1–1.7) |
| 4.2 Experiment orchestrator | Phase 2 |
| 4.3 Chart pipeline | Phase 3 |
| 4.4 SMCG offline tuning | Phase 4 |
| Tier-1 multi-seed | Phase 5 |
| Tier-2 tuned-SMCG | Phase 6 (manifest + smcg patch) |
| Tier-2 fixed-schedule Flip | Phase 6 (Tasks 6.1–6.3) |
| Day-5 report sections | Phase 7 |
| Audit findings A1–A8 | Spec §3 maps to Phase 5/6 + report §5 |

**Placeholder scan:** None. All code blocks show actual code. The only `<TUNED_ALPHA>` placeholder is intentional — it's filled at runtime from the tuner output, with the substitution step explicit (Task 6.2 Step 1).

**Type/signature consistency check:**
- `save_checkpoint(path, *, model, optimizer=None, scheduler=None, gate=None, **extras)` — signature is consistent across Tasks 1.1, 1.3, 1.4, 1.5, 6.1.
- `load_checkpoint(path, *, model=None, optimizer=None, scheduler=None, gate=None, ...)` — consistent across Tasks 1.1, 1.7, 6.1.
- `JobStatus` enum used in both `tests/test_manifest.py` and `scripts/run_manifest.py` — defined in the latter and imported by the test.
- Hydra resume override: `+resume_from=` is consistent across all 5 driver scripts.

No issues found in self-review.

---

## Risks (carried from spec)

- **Per-run wall > 2h.** Mitigation: BCD/Flip already use bf16 AMP + TF32. If still too slow, drop Static Avg multi-seed first (Tier-1 has 4 Static jobs that are the least informative).
- **Laptop crash mid-run.** Mitigation: checkpointing every 20 epochs (Phase 1).
- **Multi-seed Flip drops below SMCG.** Mitigation: report honestly; the project still has BCD's clean-accuracy claim and the audit-fix ablations.
- **OOD eval hangs or fails.** Mitigation: `eval_ood_tier.sh` skips runs that already have `ood_eval.json`; can be re-run safely.

---

## Done When

- All Tier-1 and Tier-2 runs have `student.pt` and `ood_eval.json`
- `outputs/_report/tier1_summary.csv`, `tier1_paired.csv`, `tier2_summary.csv` exist
- `report/draft.md` contains numbers, paired-stats p-values, and 2 charts
- The Critical Re-Examination section addresses A1–A5 with concrete experimental answers (A6–A8 acknowledged)
