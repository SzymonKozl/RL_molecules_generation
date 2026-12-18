"""Multi-objective reward shaping, JSR metrics, and RL reward schedulers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .oracles import MoleculeOracle


@dataclass
class RewardConfig:
    """Configuration for multi-objective SMILES reward shaping and scheduling.

    Attributes:
        objectives: Ordered tuple of property names to evaluate and optimize.
        scheme: Multi-objective reward aggregation/scheduling scheme. Must be
            one of ``"weighted_sum"``, ``"alternating"``, or ``"adaptive"``.
        shaping: Property-to-reward shaping function. Must be
            ``"normalized"`` or ``"molegular_exp"``.
        weights: Optional mapping of objective weights for ``"weighted_sum"``.
            When ``None``, uniform weights ``1 / len(objectives)`` are used.
            Provided custom weights are normalized to sum to ``1.0``.
        switch_period: Number of iterations ``K`` between objective switches
            in ``"alternating"`` and ``"adaptive"`` schemes (``>= 1``).
        adaptive_metric: Satisfaction metric minimized by ``"adaptive"``. Must
            be ``"pass_rate"`` (fraction meeting threshold) or ``"mean_score"``
            (mean normalized score).
        logp_target: Target LogP peak used in reward shaping.
        logp_sigma: Standard deviation of the Gaussian LogP normalization.
        logp_min: Lower bound of the LogP Joint Success Rate (JSR) threshold.
        logp_max: Upper bound of the LogP Joint Success Rate (JSR) threshold.
        thresholds: Optional per-objective JSR threshold overrides mapping
            property names to ``(min_val, max_val)`` where ``None`` indicates
            an unbounded side.
        invalid_penalty: Reward assigned to syntactically invalid SMILES.
    """

    objectives: tuple[str, ...] = ("logp", "qed", "sa", "gsk3b")
    scheme: str = "adaptive"
    shaping: str = "normalized"
    weights: dict[str, float] | None = None
    switch_period: int = 35
    adaptive_metric: str = "pass_rate"
    logp_target: float = 2.5
    logp_sigma: float = 1.5
    logp_min: float = 1.0
    logp_max: float = 4.0
    thresholds: dict[str, tuple[float | None, float | None]] | None = None
    invalid_penalty: float = 0.0

    SUPPORTED_SCHEMES = ("weighted_sum", "alternating", "adaptive")
    SUPPORTED_SHAPINGS = ("normalized", "molegular_exp")
    SUPPORTED_ADAPTIVE_METRICS = ("pass_rate", "mean_score")

    def __post_init__(self) -> None:
        if isinstance(self.objectives, str):
            raw_objs: Sequence[str] = (self.objectives,)
        else:
            raw_objs = self.objectives
        normalized_objs = tuple(
            dict.fromkeys(obj.strip().lower() for obj in raw_objs)
        )
        if not normalized_objs:
            raise ValueError("objectives must contain at least one property.")
        invalid_objs = [
            obj
            for obj in normalized_objs
            if obj not in MoleculeOracle.SUPPORTED_PROPERTIES
        ]
        if invalid_objs:
            raise ValueError(
                f"Unsupported objectives {invalid_objs}. "
                f"Supported: {MoleculeOracle.SUPPORTED_PROPERTIES}."
            )
        self.objectives = normalized_objs

        self.scheme = self.scheme.strip().lower()
        if self.scheme not in self.SUPPORTED_SCHEMES:
            raise ValueError(
                f"Unsupported scheme {self.scheme!r}. "
                f"Supported: {self.SUPPORTED_SCHEMES}."
            )

        self.shaping = self.shaping.strip().lower()
        if self.shaping not in self.SUPPORTED_SHAPINGS:
            raise ValueError(
                f"Unsupported shaping {self.shaping!r}. "
                f"Supported: {self.SUPPORTED_SHAPINGS}."
            )

        if self.switch_period < 1:
            raise ValueError(
                f"switch_period must be >= 1, got {self.switch_period}."
            )

        self.adaptive_metric = self.adaptive_metric.strip().lower()
        if self.adaptive_metric not in self.SUPPORTED_ADAPTIVE_METRICS:
            raise ValueError(
                f"Unsupported adaptive_metric {self.adaptive_metric!r}. "
                f"Supported: {self.SUPPORTED_ADAPTIVE_METRICS}."
            )

        if self.logp_sigma <= 0.0:
            raise ValueError(
                f"logp_sigma must be positive, got {self.logp_sigma}."
            )
        if self.logp_min > self.logp_max:
            raise ValueError(
                f"logp_min ({self.logp_min}) must be <= logp_max ({self.logp_max})."
            )

        default_thresholds: dict[str, tuple[float | None, float | None]] = {
            "logp": (self.logp_min, self.logp_max),
            "qed": (0.6, None),
            "sa": (None, 3.5),
            "gsk3b": (0.5, None),
            "jnk3": (0.5, None),
        }
        if self.thresholds is not None:
            for key, bounds in self.thresholds.items():
                norm_key = key.strip().lower()
                if norm_key not in MoleculeOracle.SUPPORTED_PROPERTIES:
                    raise ValueError(
                        f"Unsupported threshold property {key!r}."
                    )
                if len(bounds) != 2:
                    raise ValueError(
                        f"Threshold for {key!r} must be a (min, max) 2-tuple."
                    )
                low, high = bounds
                if low is not None and high is not None and low > high:
                    raise ValueError(
                        f"Threshold lower bound ({low}) > upper bound ({high}) "
                        f"for {key!r}."
                    )
                default_thresholds[norm_key] = (low, high)
        self.resolved_thresholds = {
            obj: default_thresholds[obj] for obj in self.objectives
        }

        if self.weights is None:
            uniform_w = 1.0 / len(self.objectives)
            self.resolved_weights = {obj: uniform_w for obj in self.objectives}
        else:
            norm_weights = {
                k.strip().lower(): float(v) for k, v in self.weights.items()
            }
            missing = [obj for obj in self.objectives if obj not in norm_weights]
            if missing:
                raise ValueError(
                    f"Missing weights for objectives: {missing}."
                )
            for obj in self.objectives:
                if norm_weights[obj] < 0.0:
                    raise ValueError(
                        f"Weight for {obj!r} must be non-negative, got "
                        f"{norm_weights[obj]}."
                    )
            total_w = sum(norm_weights[obj] for obj in self.objectives)
            if total_w <= 0.0:
                raise ValueError("Sum of objective weights must be positive.")
            self.resolved_weights = {
                obj: norm_weights[obj] / total_w for obj in self.objectives
            }


class MultiObjectiveReward:
    """Computes shaped multi-objective SMILES rewards, JSR, and scheduling.

    Note:
        KL-divergence regularization (``beta * KL(pi || prior)``) is
        intentionally handled in the REINFORCE training loop rather than inside
        chemical property oracles.

    Args:
        config: ``RewardConfig`` instance controlling objectives, shaping,
            thresholds, and scheduling scheme. Defaults to ``RewardConfig()``.
        oracle: Optional pre-configured ``MoleculeOracle`` instance.
        custom_oracles: Optional custom oracle callables forwarded to a newly
            created ``MoleculeOracle`` when ``oracle`` is ``None``.
    """

    def __init__(
        self,
        config: RewardConfig | None = None,
        oracle: MoleculeOracle | None = None,
        custom_oracles: dict[str, Callable[[str], float]] | None = None,
    ) -> None:
        if oracle is not None and custom_oracles is not None:
            raise ValueError(
                "Pass either 'oracle' or 'custom_oracles', not both."
            )
        self.config = config if config is not None else RewardConfig()
        self.oracle = (
            oracle
            if oracle is not None
            else MoleculeOracle(
                properties=self.config.objectives,
                custom_oracles=custom_oracles,
            )
        )
        self._step_count: int = 0
        self._active_idx: int = 0

    def reset_scheduler(self) -> None:
        """Reset scheduler step count and active objective index between seeds."""
        self._step_count = 0
        self._active_idx = 0

    def _normalize_property(
        self,
        prop: str,
        raw: np.ndarray,
        valid_mask: np.ndarray,
    ) -> np.ndarray:
        """Map raw property values cleanly into ``[0.0, 1.0]``."""
        finite_mask = valid_mask & np.isfinite(raw)
        safe_x = np.where(finite_mask, raw, 0.0)

        if prop == "logp":
            z = (safe_x - self.config.logp_target) / self.config.logp_sigma
            norm = np.exp(-0.5 * (z ** 2))
        elif prop == "sa":
            norm = (10.0 - safe_x) / 9.0
        else:
            # qed, gsk3b, jnk3 naturally live in [0, 1].
            norm = safe_x

        norm = np.clip(norm, 0.0, 1.0)
        return np.where(finite_mask, norm, 0.0)

    def _shape_property(
        self,
        prop: str,
        raw: np.ndarray,
        norm: np.ndarray,
        valid_mask: np.ndarray,
    ) -> np.ndarray:
        """Apply the configured reward shaping function to a property."""
        if self.config.shaping == "normalized":
            return norm.copy()

        # molegular_exp shaping with safe clipping to prevent float overflow.
        finite_mask = valid_mask & np.isfinite(raw)
        if prop == "logp":
            t = self.config.logp_target
            x = np.where(finite_mask, raw, t)
            exp_left = np.exp(np.clip(5.0 * (x - (t - 1.5)), -50.0, 50.0))
            exp_right = np.exp(np.clip(-5.0 * (x - (t + 1.5)), -50.0, 50.0))
            in_left = (x >= (t - 1.5)) & (x < t)
            in_right = (x >= t) & (x <= (t + 1.5))
            shaped = np.where(in_left, exp_left, np.where(in_right, exp_right, -10.0))
            return np.where(finite_mask, shaped, 0.0)

        # qed, sa, gsk3b, jnk3: exp(8 * normalized)
        return np.where(finite_mask, np.exp(8.0 * norm), 0.0)

    def _check_threshold(
        self,
        prop: str,
        raw: np.ndarray,
        valid_mask: np.ndarray,
    ) -> np.ndarray:
        """Check whether each molecule satisfies the JSR threshold for ``prop``."""
        finite_mask = valid_mask & np.isfinite(raw)
        safe_x = np.where(finite_mask, raw, 0.0)
        met = finite_mask.copy()

        low, high = self.config.resolved_thresholds[prop]
        if low is not None:
            met &= safe_x >= low
        if high is not None:
            met &= safe_x <= high
        return met

    def _select_adaptive_idx(
        self,
        current_step: int,
        threshold_met: dict[str, np.ndarray],
        norm_scores: dict[str, np.ndarray],
        batch_size: int,
    ) -> int:
        """Select the least-satisfied objective index with deterministic tie-breaking."""
        objectives = self.config.objectives
        n_obj = len(objectives)

        if batch_size == 0:
            satisfactions = [0.0] * n_obj
        elif self.config.adaptive_metric == "pass_rate":
            satisfactions = [
                float(np.mean(threshold_met[obj])) for obj in objectives
            ]
        else:
            satisfactions = [
                float(np.mean(norm_scores[obj])) for obj in objectives
            ]

        min_sat = min(satisfactions)
        if current_step == 0:
            search_order = range(n_obj)
        else:
            search_order = (
                (self._active_idx + 1 + offset) % n_obj for offset in range(n_obj)
            )

        for idx in search_order:
            if abs(satisfactions[idx] - min_sat) <= 1e-12:
                return idx
        return 0

    def compute_batch(
        self,
        smiles_list: list[str],
        step: int | None = None,
        update_scheduler: bool = True,
    ) -> dict[str, Any]:
        """Evaluate SMILES and compute shaped rewards, JSR, and scheduler state.

        Args:
            smiles_list: Batch of generated SMILES strings.
            step: Optional explicit iteration index overriding the internal
                scheduler step counter.
            update_scheduler: Whether to advance the internal scheduler state
                after computing this batch.

        Returns:
            Dictionary containing:
                - ``rewards``: ``np.ndarray`` of dtype ``float32`` and shape ``(B,)``.
                - ``valid_mask``: ``np.ndarray`` of dtype ``bool`` and shape ``(B,)``.
                - ``canonical_smiles``: ``list[str | None]`` of length ``B``.
                - ``raw_scores``: ``dict[str, np.ndarray]`` (``np.nan`` if invalid).
                - ``norm_scores``: ``dict[str, np.ndarray]`` (``0.0`` if invalid).
                - ``threshold_met``: ``dict[str, np.ndarray]`` of bool arrays.
                - ``joint_success``: ``np.ndarray`` of dtype ``bool`` and shape ``(B,)``.
                - ``jsr``: Fraction of molecules passing all thresholds simultaneously.
                - ``validity``: Fraction of syntactically valid SMILES.
                - ``active_objective``: Active objective name or ``"weighted_sum"``.
        """
        current_step = self._step_count if step is None else step
        if current_step < 0:
            raise ValueError(f"step must be non-negative, got {current_step}.")

        objectives = self.config.objectives
        eval_out = self.oracle.evaluate_batch(smiles_list, properties=objectives)
        valid_mask: np.ndarray = eval_out["valid_mask"]
        canonical_smiles: list[str | None] = eval_out["canonical_smiles"]
        raw_scores: dict[str, np.ndarray] = eval_out["raw_scores"]
        batch_size = len(smiles_list)

        norm_scores: dict[str, np.ndarray] = {}
        shaped_scores: dict[str, np.ndarray] = {}
        threshold_met: dict[str, np.ndarray] = {}

        for obj in objectives:
            raw = raw_scores[obj]
            norm = self._normalize_property(obj, raw, valid_mask)
            norm_scores[obj] = norm
            shaped_scores[obj] = self._shape_property(obj, raw, norm, valid_mask)
            threshold_met[obj] = self._check_threshold(obj, raw, valid_mask)

        joint_success = valid_mask.copy()
        for obj in objectives:
            joint_success &= threshold_met[obj]

        jsr = float(np.mean(joint_success)) if batch_size > 0 else 0.0
        validity = float(np.mean(valid_mask)) if batch_size > 0 else 0.0

        scheme = self.config.scheme
        if scheme == "weighted_sum":
            active_objective = "weighted_sum"
            rewards = np.zeros(batch_size, dtype=np.float64)
            for obj in objectives:
                rewards += self.config.resolved_weights[obj] * shaped_scores[obj]
            if update_scheduler:
                self._step_count = current_step + 1
        elif scheme == "alternating":
            active_idx = (current_step // self.config.switch_period) % len(
                objectives
            )
            active_objective = objectives[active_idx]
            rewards = shaped_scores[active_objective].copy()
            if update_scheduler:
                self._active_idx = active_idx
                self._step_count = current_step + 1
        else:
            # adaptive scheme: re-select least-satisfied objective every K steps.
            if current_step % self.config.switch_period == 0:
                active_idx = self._select_adaptive_idx(
                    current_step=current_step,
                    threshold_met=threshold_met,
                    norm_scores=norm_scores,
                    batch_size=batch_size,
                )
            else:
                active_idx = self._active_idx
            active_objective = objectives[active_idx]
            rewards = shaped_scores[active_objective].copy()
            if update_scheduler:
                self._active_idx = active_idx
                self._step_count = current_step + 1

        if batch_size > 0:
            rewards = np.where(
                valid_mask, rewards, float(self.config.invalid_penalty)
            )
        rewards_f32 = rewards.astype(np.float32)

        return {
            "rewards": rewards_f32,
            "valid_mask": valid_mask,
            "canonical_smiles": canonical_smiles,
            "raw_scores": raw_scores,
            "norm_scores": norm_scores,
            "threshold_met": threshold_met,
            "joint_success": joint_success,
            "jsr": jsr,
            "validity": validity,
            "active_objective": active_objective,
        }
