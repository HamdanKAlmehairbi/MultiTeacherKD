from dataclasses import dataclass, field
from typing import List


@dataclass
class ControllerState:
    mode: str = "WARMUP"            # "WARMUP" | "G" | "S"
    shadow_mode: str = "WARMUP"     # parallel mode from entropy/plateau-only trigger
    dwell_epochs: float = 0.0
    cka_g: float = 0.0
    cka_s: float = 0.0
    cka_g_prev: float = 0.0
    cka_s_prev: float = 0.0
    ema_ce: float = 0.0
    ema_ce_prev: float = 0.0
    transitions: List[dict] = field(default_factory=list)
    shadow_transitions: List[dict] = field(default_factory=list)

    def to_dict(self):
        return {
            "mode": self.mode,
            "shadow_mode": self.shadow_mode,
            "dwell_epochs": self.dwell_epochs,
            "cka_g": self.cka_g,
            "cka_s": self.cka_s,
            "ema_ce": self.ema_ce,
        }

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
