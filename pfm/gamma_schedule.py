"""Gamma schedule for the task-private residual branch."""

import math


class GammaScheduler:
    """Gamma scheduler with warmup. Supports both linear and cosine schedules."""
    
    def __init__(self, modules, gamma_final: float, warmup_steps: int, 
                 gamma_init: float = 0.0, schedule_type: str = "linear"):
        """
        Args:
            modules: List of modules with set_gamma method
            gamma_final: Final gamma value
            warmup_steps: Number of steps for warmup
            gamma_init: Initial gamma value (default: 0.0)
            schedule_type: "linear" or "cosine" (default: "linear")
        """
        self.modules = list(modules) if modules is not None else []
        self.gamma_init = float(gamma_init)
        self.gamma_final = float(gamma_final)
        self.warmup_steps = int(warmup_steps)
        self.schedule_type = schedule_type.lower()
        
        assert self.schedule_type in ["linear", "cosine"], \
            f"schedule_type must be 'linear' or 'cosine', got '{schedule_type}'"
        assert all(hasattr(m, "set_gamma") for m in self.modules), (
            "All modules passed to GammaScheduler must implement set_gamma(gamma: float)"
        )

    def step(self, step: int) -> float:
        """
        Update gamma based on schedule type.
        
        Args:
            step: Current training step
            
        Returns:
            Current gamma value
        """
        if self.warmup_steps <= 0:
            gamma = self.gamma_final
        else:
            progress = min(1.0, max(0.0, float(step) / float(self.warmup_steps)))
            
            if self.schedule_type == "cosine":
                # Cosine schedule: smooth S-curve transition
                # Uses (1 - cos(π * progress)) / 2 for smooth 0→1 transition
                gamma = self.gamma_init + (self.gamma_final - self.gamma_init) * \
                        (1 - math.cos(math.pi * progress)) / 2
            else:  # linear
                # Linear schedule: direct interpolation
                gamma = self.gamma_init + (self.gamma_final - self.gamma_init) * progress
        
        if len(self.modules) == 0:
            return gamma
        
        for m in self.modules:
            m.set_gamma(gamma)
        return gamma
