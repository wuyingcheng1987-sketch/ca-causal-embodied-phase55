"""
dkb_sdk/protocols.py — Environment-Agnostic Adapter Protocols (v2.0.0)
======================================================================
Strictly separates:
  - Generic Core (reads only abstract feature vectors, opaque action tokens,
    and standardized StepFeedback)
  - Environment Adapter (bridges specific simulator/sensors to the protocol)
  - Independent SafetyGuard (isolated from learning modules)
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Hashable, List, Protocol, Sequence, Tuple
import numpy as np


@dataclass
class StepFeedback:
    """Standardized post-step observation returned by an environment adapter."""
    obs: Any
    reward: float
    done: bool
    success: bool
    progress_delta: float
    state_displacement: float
    stall_detected: bool
    collision: bool = False
    estop_triggered: bool = False
    obs_age_s: float = 0.0
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TransitionRecord:
    """Single interaction sample for offline/online statistical discovery."""
    features: np.ndarray
    target: float
    action: Hashable
    context_sig: str


class EmbodiedEnvAdapter(Protocol):
    """Minimal environment-agnostic protocol for PortableDKBAgent."""

    @property
    def feature_dim(self) -> int: ...

    @property
    def feature_names(self) -> Sequence[str]: ...

    def reset(self) -> Any: ...

    def get_candidate_actions(self, obs: Any) -> List[Hashable]: ...

    def get_safe_hold_action(self, obs: Any) -> Hashable: ...

    def get_safe_actions(self, obs: Any) -> List[Hashable]: ...

    def extract_feature_subset(
        self,
        obs: Any,
        action: Hashable,
        indices: Sequence[int],
        state_proj_enabled: bool = True,
    ) -> np.ndarray: ...

    def extract_full_features(
        self,
        obs: Any,
        action: Hashable,
        state_proj_enabled: bool = True,
    ) -> np.ndarray: ...

    def get_context_signature(self, obs: Any) -> str: ...

    def get_state_bucket(self, obs: Any, state_proj_enabled: bool = True) -> Tuple[int, ...]: ...

    def can_macro_step(self, obs: Any, action: Hashable) -> Tuple[bool, float]: ...

    def step(self, action: Hashable) -> StepFeedback: ...
