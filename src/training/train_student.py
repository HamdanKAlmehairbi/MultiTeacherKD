import torch

from src.losses.vanilla_kd import vanilla_kd_loss


def train_one_epoch(student, teacher, loader, optimizer, scheduler, lambda_kd, tau,
                    device, logger, epoch, log_every=50, amp_dtype=None):
    """amp_dtype: torch.bfloat16 | torch.float16 | None. bf16 is stable on Ada."""
    student.train()
    teacher.eval()
    use_amp = amp_dtype is not None and device.type == "cuda"
    totals = {"loss_total": 0.0, "loss_ce": 0.0, "loss_kd": 0.0, "n": 0}

    for step, (x, y) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                with torch.no_grad():
                    t_logits = teacher(x)
                s_logits = student(x)
                total, ce, kd = vanilla_kd_loss(s_logits, t_logits, y, lambda_kd, tau)
        else:
            with torch.no_grad():
                t_logits = teacher(x)
            s_logits = student(x)
            total, ce, kd = vanilla_kd_loss(s_logits, t_logits, y, lambda_kd, tau)

        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step()

        bs = x.size(0)
        totals["loss_total"] += total.item() * bs
        totals["loss_ce"] += ce.item() * bs
        totals["loss_kd"] += kd.item() * bs
        totals["n"] += bs

        if step % log_every == 0:
            logger.log(
                epoch=epoch, step=step,
                loss_total=float(total.item()),
                loss_ce=float(ce.item()),
                loss_kd=float(kd.item()),
                lr=float(optimizer.param_groups[0]["lr"]),
            )

    if scheduler is not None:
        scheduler.step()

    n = max(totals["n"], 1)
    return {k: (v / n if k != "n" else v) for k, v in totals.items()}
