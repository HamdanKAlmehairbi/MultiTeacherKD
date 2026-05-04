"""Regime-gated soft switch training loop.

Combines BCD's controller (CKA-saturation state machine) with SMCG's gate
(both teachers always active). On mode flip, the dominance ratio inverts.
"""
import torch

from src.controller.signals import batch_normalized_entropy, ema, relative_ce_progress
from src.controller.probe_hook import compute_student_probe_features
from src.evaluation.calibration import linear_cka
from src.losses.flip_ratio import flip_ratio_loss
from src.losses.smcg import SmcgGate


def flip_train(
    student, gate, optimizer, scheduler, loader, probe_dataset, probe_set,
    cached_logits_g, cached_logits_s,
    policy, shadow_policy, state,
    *,
    num_classes, lambda_kd, tau_kd, tau_ctrl,
    check_interval_K, ema_beta,
    warmup_epochs, total_epochs, device, logger,
    probe_batch_size=256, amp_dtype=None,
    start_epoch=0,
    ckpt_path=None,
    checkpoint_every_epochs=20,
    extra_for_ckpt=None,
):
    use_amp = amp_dtype is not None and device.type == "cuda"
    T_g = probe_set.T_g
    T_s = probe_set.T_s
    probe_indices = probe_set.indices
    steps_per_epoch = len(loader)
    epoch_increment = 1.0 / max(steps_per_epoch, 1)

    signals_vec = torch.zeros(4, device=device)
    alpha_s = torch.tensor(0.2, device=device)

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

            # Signal update at controller checks
            if (not is_warmup) and (step % check_interval_K == 0) and (step > 0 or epoch > warmup_epochs):
                probe_sub_idx = probe_indices[:probe_batch_size]
                S_feat = compute_student_probe_features(student, probe_dataset, probe_sub_idx,
                                                        device, batch_size=probe_batch_size)
                cka_g = linear_cka(S_feat, T_g[:probe_batch_size])
                cka_s = linear_cka(S_feat, T_s[:probe_batch_size])
                delta_g = cka_g - state.cka_g_prev
                delta_s = cka_s - state.cka_s_prev

                u_t = batch_normalized_entropy(
                    student(x).detach() if not use_amp else x.new_zeros(1),  # cheap; reuse current batch
                    num_classes, tau_ctrl=tau_ctrl)
                # Actually compute properly
                with torch.no_grad():
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            z_probe = student(x)
                    else:
                        z_probe = student(x)
                    u_t = batch_normalized_entropy(z_probe, num_classes, tau_ctrl=tau_ctrl)

                p_t = relative_ce_progress(state.ema_ce_prev or state.ema_ce, state.ema_ce)

                signals = {"delta_cka_g": delta_g, "delta_cka_s": delta_s,
                           "u_t": u_t, "p_t": p_t}

                # Update gate alpha_s from signals
                sig_vec = torch.tensor([delta_g, delta_s, u_t, p_t], device=device)
                with torch.no_grad():
                    alpha_s = gate(sig_vec).detach()

                new_mode, transition = policy.step(state, signals, step_num=step, epoch=epoch)
                state.shadow_mode = shadow_policy.step(
                    state.shadow_mode, state.dwell_epochs, u_t, p_t,
                    step_num=step, epoch=epoch, log=state.shadow_transitions,
                )

                state.cka_g, state.cka_s = cka_g, cka_s
                state.cka_g_prev, state.cka_s_prev = cka_g, cka_s
                state.ema_ce_prev = state.ema_ce

                # Compute effective alpha for logging
                eff_alpha = float(alpha_s.item()) if state.mode == "G" else float(1.0 - alpha_s.item())

                logger.log(
                    event="check", epoch=epoch, step=step,
                    mode=state.mode, shadow_mode=state.shadow_mode,
                    cka_g=cka_g, cka_s=cka_s,
                    delta_cka_g=delta_g, delta_cka_s=delta_s,
                    u_t=u_t, p_t=p_t,
                    alpha_s_base=float(alpha_s.item()),
                    alpha_s_effective=eff_alpha,
                    dwell_epochs=state.dwell_epochs,
                    transition=(transition is not None),
                )

            # Loss with flipped ratios
            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    z_s = student(x)
                    total, ce, kd_g, kd_s = flip_ratio_loss(
                        z_s, lg_cached, ls_cached, y,
                        alpha_s=float(alpha_s.item()), mode=state.mode,
                        lambda_kd=lambda_kd, tau_kd=tau_kd,
                    )
            else:
                z_s = student(x)
                total, ce, kd_g, kd_s = flip_ratio_loss(
                    z_s, lg_cached, ls_cached, y,
                    alpha_s=float(alpha_s.item()), mode=state.mode,
                    lambda_kd=lambda_kd, tau_kd=tau_kd,
                )

            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()

            state.ema_ce = ema(state.ema_ce, float(ce.item()), beta=ema_beta)

            logger.log(
                event="step", epoch=epoch, step=step, mode=state.mode,
                loss_total=float(total.item()),
                loss_ce=float(ce.item()),
                loss_kd_g=float(kd_g.item()),
                loss_kd_s=float(kd_s.item()),
                lr=float(optimizer.param_groups[0]["lr"]),
            )

            state.dwell_epochs += epoch_increment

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
