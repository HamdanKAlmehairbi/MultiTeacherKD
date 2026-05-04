import math

import torch
import torch.nn.functional as F

from src.controller.signals import batch_normalized_entropy, ema, relative_ce_progress
from src.controller.probe_hook import compute_student_probe_features
from src.evaluation.calibration import linear_cka
from src.losses.bcd_kd import _kd_term, bcd_loss


def _flatten_grads(params):
    return torch.cat([p.grad.reshape(-1) for p in params if p.grad is not None])


def _gradient_cosine(student, probe_batch, logit_g_batch, logit_s_batch, tau_kd, device):
    """Compute cosine between ∇L_g and ∇L_s on a small probe batch.

    Two backward passes with grads cleared in between. Returns a float.
    """
    x = probe_batch.to(device)
    lg = logit_g_batch.to(device)
    ls = logit_s_batch.to(device)

    params = [p for p in student.parameters() if p.requires_grad]

    # grad of L_g
    student.zero_grad(set_to_none=True)
    z = student(x)
    loss_g = _kd_term(z, lg, tau_kd)
    loss_g.backward()
    g_g = _flatten_grads(params).detach().clone()

    # grad of L_s
    student.zero_grad(set_to_none=True)
    z = student(x)
    loss_s = _kd_term(z, ls, tau_kd)
    loss_s.backward()
    g_s = _flatten_grads(params).detach().clone()

    student.zero_grad(set_to_none=True)
    if g_g.numel() == 0 or g_s.numel() == 0:
        return 0.0
    cos = F.cosine_similarity(g_g.unsqueeze(0), g_s.unsqueeze(0)).item()
    return float(cos)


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
