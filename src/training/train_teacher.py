import torch
import torch.nn.functional as F


def train_teacher_one_epoch(model, loader, optimizer, scheduler, device, logger,
                            epoch, label_smoothing=0.0, log_every=50,
                            amp_dtype=None):
    """amp_dtype: torch.bfloat16 | torch.float16 | None. bf16 needs no GradScaler."""
    model.train()
    use_amp = amp_dtype is not None and device.type == "cuda"
    totals = {"loss": 0.0, "n": 0}
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=label_smoothing)
        else:
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=label_smoothing)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        bs = x.size(0)
        totals["loss"] += loss.item() * bs
        totals["n"] += bs
        if step % log_every == 0:
            logger.log(epoch=epoch, step=step, loss=float(loss.item()),
                       lr=float(optimizer.param_groups[0]["lr"]))
    if scheduler is not None:
        scheduler.step()
    n = max(totals["n"], 1)
    return {"loss": totals["loss"] / n, "n": n}


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype=None):
    model.eval()
    use_amp = amp_dtype is not None and device.type == "cuda"
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                pred = model(x).argmax(dim=-1)
        else:
            pred = model(x).argmax(dim=-1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)
