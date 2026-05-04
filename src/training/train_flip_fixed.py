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
    flip_epochs,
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
