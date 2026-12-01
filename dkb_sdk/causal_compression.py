"""
dkb_sdk/causal_compression.py — Mathematical State Compression & Macro-Step Module (v2.0.0)
"""

from dataclasses import dataclass
from typing import Hashable, Optional


@dataclass
class CompressionConfig:
    """Independent toggle switches for formal ablation studies."""
    use_feature_compression: bool = True
    use_state_projection: bool = True
    use_macro_step: bool = True
    macro_horizon: int = 2
    macro_min_clearance: float = 1.50


class CausalCompressionEngine:
    """Safety-gated macro-step cache independently toggleable from core policy."""

    def __init__(self, config: Optional[CompressionConfig] = None):
        self.config = config or CompressionConfig()
        self.reset_episode()
        self.macro_hits: int = 0
        self.macro_aborts: int = 0

    def reset_episode(self) -> None:
        self._cached_action: Optional[Hashable] = None
        self._remaining: int = 0

    def invalidate_macro(self) -> None:
        if self._remaining > 0:
            self.macro_aborts += 1
        self._cached_action = None
        self._remaining = 0

    def try_macro_action(
        self,
        safe_actions: set,
        eligible: bool,
        clearance: float,
        has_woken_subspace: bool,
        has_pending_exploration: bool,
    ) -> Optional[Hashable]:
        if (
            self.config.use_macro_step
            and self._remaining > 0
            and self._cached_action is not None
            and self._cached_action in safe_actions
            and eligible
            and clearance >= self.config.macro_min_clearance
            and (not has_woken_subspace)
            and (not has_pending_exploration)
        ):
            self._remaining -= 1
            self.macro_hits += 1
            return self._cached_action

        if self._remaining > 0:
            self.invalidate_macro()
        return None

    def maybe_arm_macro(
        self,
        action: Hashable,
        eligible: bool,
        clearance: float,
        has_woken_subspace: bool,
        has_pending_exploration: bool,
    ) -> None:
        if (
            self.config.use_macro_step
            and eligible
            and clearance >= self.config.macro_min_clearance + 0.20
            and (not has_woken_subspace)
            and (not has_pending_exploration)
        ):
            self._cached_action = action
            self._remaining = self.config.macro_horizon
        else:
            self._cached_action = None
            self._remaining = 0
