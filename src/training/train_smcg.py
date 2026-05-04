import torch

from src.controller.signals import batch_normalized_entropy, ema, relative_ce_progress
from src.controller.probe_hook import compute_student_probe_features
from src.evaluation.calibration import linear_cka
from src.losses.smcg import smcg_loss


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
