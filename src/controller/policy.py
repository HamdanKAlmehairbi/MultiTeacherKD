class BcdPolicy:
    """Hard-switched BCD controller per FinalPlan §3."""

    def __init__(self, eps_sat, u_hi, p_lo, D_min_g, D_min_s):
        self.eps_sat = float(eps_sat)
        self.u_hi = float(u_hi)
        self.p_lo = float(p_lo)
        self.D_min_g = float(D_min_g)
        self.D_min_s = float(D_min_s)

    def step(self, state, signals, step_num, epoch):
        """Return (new_mode, transition_dict_or_None). Mutates state on transition."""
        delta_g = signals["delta_cka_g"]
        delta_s = signals["delta_cka_s"]
        u_t = signals["u_t"]
        p_t = signals["p_t"]

        transition = None
        new_mode = state.mode
        if state.mode == "G" and state.dwell_epochs >= self.D_min_g:
            if delta_g < self.eps_sat and (u_t > self.u_hi or p_t < self.p_lo):
                new_mode = "S"
                transition = {"step": step_num, "epoch": epoch, "from": "G", "to": "S",
                              "signals": dict(signals)}
        elif state.mode == "S" and state.dwell_epochs >= self.D_min_s:
            if delta_s < self.eps_sat:
                new_mode = "G"
                transition = {"step": step_num, "epoch": epoch, "from": "S", "to": "G",
                              "signals": dict(signals)}

        if transition is not None:
            state.mode = new_mode
            state.dwell_epochs = 0.0
            state.transitions.append(transition)
        return new_mode, transition


class ShadowPolicy:
    """Entropy/plateau-only trigger used for shadow-mode agreement measurement."""

    def __init__(self, u_hi, p_lo, D_min_g, D_min_s):
        self.u_hi = float(u_hi)
        self.p_lo = float(p_lo)
        self.D_min_g = float(D_min_g)
        self.D_min_s = float(D_min_s)

    def step(self, shadow_mode, dwell_epochs, u_t, p_t, step_num, epoch, log):
        new_mode = shadow_mode
        transition = None
        if shadow_mode == "G" and dwell_epochs >= self.D_min_g:
            if u_t > self.u_hi or p_t < self.p_lo:
                new_mode = "S"
                transition = {"step": step_num, "epoch": epoch, "from": "G", "to": "S"}
        elif shadow_mode == "S" and dwell_epochs >= self.D_min_s:
            if u_t < self.u_hi * 0.66 and p_t > self.p_lo * 3.0:
                new_mode = "G"
                transition = {"step": step_num, "epoch": epoch, "from": "S", "to": "G"}
        if transition is not None:
            log.append(transition)
        return new_mode
