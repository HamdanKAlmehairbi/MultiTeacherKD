"""Training loops for cached-logit baselines: vanilla (single cached teacher) and
static two-teacher averaging. Shares the same cache protocol as BCD/SMCG to keep
the comparison fair."""
import torch

from src.losses.cached_vanilla_kd import (cached_static_avg_kd_loss,
                                           cached_vanilla_kd_loss)


def _amp_ctx(device, amp_dtype):
    if amp_dtype is not None and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    from contextlib import nullcontext
    return nullcontext()


def vanilla_kd_cached_train_one_epoch(student, loader, optimizer, scheduler,
                                       lambda_kd, tau_kd, device, logger, epoch,
                                       which_teacher, log_every=50, amp_dtype=None):
    """which_teacher: 'g' or 's'. Picks the corresponding cached logit from the batch."""
    student.train()
    totals = {"loss_total": 0.0, "loss_ce": 0.0, "loss_kd": 0.0, "n": 0}
    for step, (x, y, lg, ls) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        t_logit = (lg if which_teacher == "g" else ls).to(device, non_blocking=True)
        with _amp_ctx(device, amp_dtype):
            z = student(x)
            total, ce, kd = cached_vanilla_kd_loss(z, t_logit, y, lambda_kd, tau_kd)
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step()
        bs = x.size(0)
        totals["loss_total"] += total.item() * bs
        totals["loss_ce"] += ce.item() * bs
        totals["loss_kd"] += kd.item() * bs
        totals["n"] += bs
        if step % log_every == 0:
            logger.log(epoch=epoch, step=step,
                       loss_total=float(total.item()),
                       loss_ce=float(ce.item()),
                       loss_kd=float(kd.item()),
                       lr=float(optimizer.param_groups[0]["lr"]))
    if scheduler is not None:
        scheduler.step()
    n = max(totals["n"], 1)
    return {k: (v / n if k != "n" else v) for k, v in totals.items()}


def static_avg_train_one_epoch(student, loader, optimizer, scheduler,
                                lambda_kd, tau_kd, alpha_s, device, logger, epoch,
                                log_every=50, amp_dtype=None):
    """Static two-teacher averaging with fixed alpha_s (default 0.5 = equal)."""
    student.train()
    totals = {"loss_total": 0.0, "loss_ce": 0.0, "loss_kd_g": 0.0, "loss_kd_s": 0.0, "n": 0}
    for step, (x, y, lg, ls) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        lg = lg.to(device, non_blocking=True)
        ls = ls.to(device, non_blocking=True)
        with _amp_ctx(device, amp_dtype):
            z = student(x)
            total, ce, kd_g, kd_s = cached_static_avg_kd_loss(
                z, lg, ls, y, lambda_kd, tau_kd, alpha_s=alpha_s)
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step()
        bs = x.size(0)
        totals["loss_total"] += total.item() * bs
        totals["loss_ce"] += ce.item() * bs
        totals["loss_kd_g"] += kd_g.item() * bs
        totals["loss_kd_s"] += kd_s.item() * bs
        totals["n"] += bs
        if step % log_every == 0:
            logger.log(epoch=epoch, step=step, alpha_s=alpha_s,
                       loss_total=float(total.item()),
                       loss_ce=float(ce.item()),
                       loss_kd_g=float(kd_g.item()),
                       loss_kd_s=float(kd_s.item()),
                       lr=float(optimizer.param_groups[0]["lr"]))
    if scheduler is not None:
        scheduler.step()
    n = max(totals["n"], 1)
    return {k: (v / n if k != "n" else v) for k, v in totals.items()}
