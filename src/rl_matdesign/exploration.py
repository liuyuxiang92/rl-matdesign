"""Masked entropy sampling and checkpointable exploration feedback.

The outer controller uses sequential observations, not causal policy probes. It
never changes scientific rewards or calls an evaluator. Its shared constants are
an experimental recipe, not a claim of optimal exploration or convergence.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from copy import deepcopy
from numbers import Real
from typing import Any

import numpy as np


EXPLORATION_PROFILE = "adaptive_entropy_v2"


def exploration_profile() -> dict[str, Any]:
    """Return every numerical and semantic choice affecting the controller."""
    window_attempts = 64
    min_success_rate = 0.5
    recovery_attempts = 2 * window_attempts
    return {
        "name": EXPLORATION_PROFILE,
        "version": 2,
        "entropy": "mean_per_unforced_decision_H_over_log_legal_count",
        "temperature_iterations": 64,
        "temperature_max_logit_gap": 1024.0,
        "score_resolution_relative": 32.0 * np.finfo(np.float64).eps,
        "score_span_over_scale_floor": 1e-8,
        "target_min": 0.0,
        "target_max": 1.0,
        "target_step": 0.05,
        "coefficient_initial": 0.01,
        "coefficient_min": 1e-6,
        "coefficient_max": 10.0,
        "coefficient_log_rate": 0.05,
        "window_attempts": window_attempts,
        "window_closure": "at_collection_block_end_after_minimum_attempts",
        "cooldown_windows": 2,
        "sustained_windows": 2,
        "low_novelty": 0.2,
        "productive_novelty": 0.5,
        "min_success_rate": min_success_rate,
        "min_qualified_quality_samples": 8,
        "trial_settle_windows": 1,
        "trial_measure_windows": 2,
        "quality_direction": "higher_is_better_feasible_only",
        "archive": "canonical_successful_evaluations_including_infeasible",
        "trial_acceptance": "pareto_improvement_in_unique_feasible_yield_and_mean_quality",
        "feedback_evidence": "sequential_observational_not_causal",
        "failure_policy": "count_attempt_without_novelty_credit",
        "recovery_scope": "explicitly_enabled_adaptive_dqn_training_only",
        "recovery_consecutive_construction_failures": window_attempts,
        "recovery_detection_window_attempts": window_attempts,
        "recovery_window_construction_failures": 58,
        "recovery_qualifying_windows": 2,
        "recovery_attempts": recovery_attempts,
        "recovery_min_successes": math.ceil(recovery_attempts * min_success_rate),
        "recovery_target": 1.0,
        "recovery_exit": "retain_uniform_target_reset_detection_and_outer_feedback",
        "recovery_failure": "terminal_until_run_is_stopped",
        "recovery_success": "completed_and_evaluated_including_duplicates",
        "recovery_detection_clock": "all_attempts_nonoverlapping_windows_predictor_failure_breaks_streak",
        "previous_state_compatibility": "reject_v1_missing_recovery_history",
    }


def _number(value: Any, name: str, *, low: float | None = None,
            high: float | None = None) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or (low is not None and result < low) or (
        high is not None and result > high
    ):
        raise ValueError(f"{name} is outside its finite allowed range")
    return result


def _integer(value: Any, name: str, *, high: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or (
        high is not None and value > high
    ):
        raise ValueError(f"{name} must be a nonnegative integer in range")
    return value


def normalized_entropy(probs: Iterable[float]) -> float | None:
    """Return H/log(N), or None for a forced decision; require probabilities."""
    values = np.asarray(probs, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Probabilities must be a nonempty finite vector")
    total = float(values.sum())
    if (values < 0).any() or not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-12):
        raise ValueError("Probabilities must be nonnegative and sum to one")
    if values.size == 1:
        return None
    # float32 softmax outputs can sum a few ulps away from one. Normalize this
    # diagnostic copy in float64 without changing the actual sampling tensor.
    positive = values[values > 0] / total
    result = -float(np.dot(positive, np.log(positive))) / math.log(values.size)
    return float(np.clip(result, 0.0, 1.0))


def entropy_probabilities(scores: Iterable[float], target: float,
                          scale: float | None = None) -> np.ndarray:
    """Sample legal scores at a requested relative entropy, without RNG use.

    Callers supply only legal actions. Target zero is uniform over exact maxima;
    target one is uniform over all actions. Tied maxima bound achievable entropy.
    Numerically unresolved scores stay uniform. An optional trusted return scale
    additionally prevents amplifying score spans below 1e-8 of that scale. A
    common positive affine score transformation otherwise leaves probabilities
    unchanged (up to floating-point resolution); transform ``scale`` as well.
    """
    target = _number(target, "Exploration target", low=0.0, high=1.0)
    if scale is not None:
        scale = _number(scale, "Exploration score scale", low=0.0)
        if scale == 0:
            raise ValueError("Exploration score scale must be positive")
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Scores must be a nonempty finite vector")
    count = values.size
    uniform = np.full(count, 1.0 / count)
    if count == 1 or target == 1.0:
        return uniform
    maxima = values == values.max()
    greedy = maxima.astype(np.float64) / int(maxima.sum())
    if target == 0.0:
        return greedy
    # Scale before subtracting: longdouble is only float64 on some platforms.
    # This keeps opposite finite float64 extremes from overflowing their span.
    extended = values.astype(np.longdouble)
    magnitude = np.abs(extended).max()
    if magnitude == 0:
        return uniform
    scaled = extended / magnitude
    span = scaled.max() - scaled.min()
    profile = exploration_profile()
    if span == 0 or span <= profile["score_resolution_relative"]:
        return uniform
    if scale is not None and (
        math.log(float(span)) + math.log(float(magnitude)) - math.log(scale)
        <= math.log(profile["score_span_over_scale_floor"])
    ):
        return uniform
    # Tiny gaps between the best actions should not be amplified merely because
    # another action is clearly worse. Treat maxima indistinguishable at machine
    # resolution as tied for positive targets; explicit target zero remains exact.
    resolved_maxima = scaled.max() - scaled <= profile["score_resolution_relative"]
    resolved_greedy = resolved_maxima.astype(np.float64) / int(resolved_maxima.sum())
    minimum = math.log(int(resolved_maxima.sum())) / math.log(count)
    if target <= minimum:
        return resolved_greedy
    gaps = np.asarray((scaled - scaled.max()) / span, dtype=np.float64)
    gaps[resolved_maxima] = 0.0

    def probabilities(inverse_temperature: float) -> np.ndarray:
        with np.errstate(under="ignore"):
            weights = np.exp(gaps * inverse_temperature)
        return weights / weights.sum()

    lower, upper = 0.0, 1.0
    # The normalized gaps lie in [-1, 0]. This bracket remains finite even for
    # subnormal score differences and arbitrarily close but distinct maxima.
    max_inverse = profile["temperature_max_logit_gap"] / float(-gaps[gaps < 0].max())
    while normalized_entropy(probabilities(upper)) > target and upper < max_inverse:
        upper = min(upper * 2.0, max_inverse)
    for _ in range(profile["temperature_iterations"]):
        middle = (lower + upper) / 2.0
        if normalized_entropy(probabilities(middle)) > target:
            lower = middle
        else:
            upper = middle
    return probabilities((lower + upper) / 2.0)


def _empty_window() -> dict[str, Any]:
    return {"attempts": 0, "successful": 0, "unique": 0, "feasible": 0,
            "improvements": 0, "qualities": []}


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    magnitude = max(abs(value) for value in values)
    return 0.0 if magnitude == 0 else magnitude * math.fsum(
        value / magnitude / len(values) for value in values
    )


def _summary(window: Mapping[str, Any]) -> dict[str, Any]:
    count = window["attempts"]
    return {**deepcopy(dict(window)),
            "novelty_rate": window["unique"] / count,
            "success_rate": window["successful"] / count,
            "useful_yield": window["feasible"] / count,
            "mean_quality": _mean(window["qualities"])}


def _combined(windows: list[Mapping[str, Any]]) -> dict[str, Any]:
    result = _empty_window()
    for window in windows:
        for name in ("attempts", "successful", "unique", "feasible", "improvements"):
            result[name] += window[name]
        result["qualities"].extend(window["qualities"])
    return _summary(result)


def _empty_recovery(enabled: bool) -> dict[str, Any]:
    return {"status": "monitoring" if enabled else "disabled",
            "consecutive_failures": 0, "window_attempts": 0,
            "window_failures": 0, "qualifying_windows": 0,
            "entries": 0, "trigger": None, "prior_target": None,
            "attempts": 0, "successes": 0, "successful_duplicates": 0,
            "new_feasible": 0}


class ExplorationController:
    """Shared inner entropy feedback and conservative terminal-outcome feedback.

    ``adaptive=False`` freezes the target, while A2C's coefficient still tracks
    that target. ``observe`` accepts higher-is-better scientific quality; a
    caller must not feed an evolving novelty bonus as quality. Every completed
    proposal, including duplicates and failed evaluations, counts as an attempt.
    """

    def __init__(self, initial_target: float = 0.7, adaptive: bool = True,
                 *, recovery: bool = False) -> None:
        self.initial_target = _number(initial_target, "Initial exploration target", low=0.0, high=1.0)
        if not isinstance(adaptive, bool):
            raise ValueError("Exploration adaptive flag must be boolean")
        if not isinstance(recovery, bool) or (recovery and not adaptive):
            raise ValueError("Construction recovery requires adaptive exploration")
        self.adaptive = adaptive
        self.recovery_enabled = recovery
        self.target = self.initial_target
        self.coefficient = exploration_profile()["coefficient_initial"]
        self.entropy_updates = 0
        self.attempts = 0
        self.completed_attempts = 0
        self.suppressed_attempts = 0
        self.windows = 0
        self.cooldown_windows = 0
        self.stagnant_windows = 0
        self.productive_windows = 0
        self.best_quality: float | None = None
        self._seen: set[str] = set()
        self._window = _empty_window()
        self._previous_window: dict[str, Any] | None = None
        self._trial: dict[str, Any] | None = None
        self._recovery = _empty_recovery(recovery)
        self.last_action = "initialized"

    def attempt_allowance(self, requested: int) -> int:
        """Bound a behavior block at the next possible recovery transition.

        Call this before sampling each wave. Construction outcomes are unknown
        then, so monitoring conservatively assumes every new attempt may fail.
        """
        requested = _integer(requested, "Requested proposal count")
        state, profile = self._recovery, exploration_profile()
        if state["status"] == "failed":
            return 0
        if state["status"] == "recovering":
            return min(requested, profile["recovery_attempts"] - state["attempts"])
        if not self.recovery_enabled:
            return requested
        return min(requested,
                   profile["recovery_consecutive_construction_failures"] - state["consecutive_failures"],
                   profile["recovery_detection_window_attempts"] - state["window_attempts"])

    @property
    def seen_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._seen))

    def seed_seen(self, keys: Iterable[str]) -> None:
        """Import known canonical evaluations without consuming proposals."""
        keys = list(keys)
        if any(not isinstance(key, str) or not key for key in keys):
            raise ValueError("Canonical candidate keys must be nonempty strings")
        self._seen.update(keys)

    def update_entropy(self, h: float | None) -> float:
        """Adjust A2C's coefficient for the next update; ignore forced decisions."""
        if h is None:
            return self.coefficient
        h = _number(h, "Observed normalized entropy", low=0.0, high=1.0)
        profile = exploration_profile()
        self.coefficient = math.exp(float(np.clip(
            math.log(self.coefficient) + profile["coefficient_log_rate"] * (self.target - h),
            math.log(profile["coefficient_min"]), math.log(profile["coefficient_max"]),
        )))
        self.entropy_updates += 1
        return self.coefficient

    def diagnostics(self) -> dict[str, Any]:
        previous = self._previous_window or {}
        recovery = self._recovery
        return {"profile": EXPLORATION_PROFILE, "target": self.target,
                "coefficient": self.coefficient, "attempts": self.attempts,
                "unique": len(self._seen), "windows": self.windows,
                "cooldown_windows": self.cooldown_windows,
                "trial_active": self._trial is not None,
                "entropy_updates": self.entropy_updates, "last_action": self.last_action,
                "last_window_attempts": previous.get("attempts"),
                "novelty_rate": previous.get("novelty_rate"),
                "success_rate": previous.get("success_rate"),
                "useful_yield": previous.get("useful_yield"),
                "mean_quality": previous.get("mean_quality"),
                "best_quality": self.best_quality,
                "trial_settle_remaining": (self._trial["settle_remaining"] if self._trial else None),
                "trial_measured_windows": (len(self._trial["measurements"]) if self._trial else None),
                "recovery_enabled": self.recovery_enabled,
                "recovery_status": recovery["status"],
                "recovery_trigger": recovery["trigger"],
                "recovery_entries": recovery["entries"],
                "recovery_attempt_limit": exploration_profile()["recovery_attempts"],
                "recovery_min_successes": exploration_profile()["recovery_min_successes"],
                "recovery_attempts": recovery["attempts"],
                "recovery_successes": recovery["successes"],
                "recovery_successful_duplicates": recovery["successful_duplicates"],
                "recovery_new_feasible": recovery["new_feasible"],
                "recovery_new_feasible_yield": (recovery["new_feasible"] / recovery["attempts"]
                                                if recovery["attempts"] else 0.0),
                "recovery_remaining": (exploration_profile()["recovery_attempts"] - recovery["attempts"]
                                       if recovery["status"] == "recovering" else 0),
                "construction_failure_streak": recovery["consecutive_failures"],
                "construction_window_attempts": recovery["window_attempts"],
                "construction_window_failures": recovery["window_failures"],
                "construction_qualifying_windows": recovery["qualifying_windows"]}

    def observe(self, key: str | None, quality: float | None,
                feasible: bool | None = True, successful: bool = True,
                *, construction_failure: bool = False) -> dict[str, Any]:
        """Record a single-proposal collection block."""
        return self.observe_block([{"key": key, "quality": quality,
                                   "feasible": feasible, "successful": successful,
                                   "construction_failure": construction_failure}])

    @staticmethod
    def _validate_observation(observation: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(observation, Mapping) or set(observation) - {
            "key", "quality", "feasible", "successful", "construction_failure"
        } or not {"key", "quality"}.issubset(observation):
            raise ValueError("Exploration observation fields are invalid")
        key, quality = observation["key"], observation["quality"]
        feasible = observation.get("feasible", True)
        successful = observation.get("successful", True)
        construction_failure = observation.get("construction_failure", False)
        if key is not None and (not isinstance(key, str) or not key):
            raise ValueError("Canonical candidate key must be a nonempty string or None")
        if not isinstance(successful, bool) or (feasible is not None and not isinstance(feasible, bool)):
            raise ValueError("Successful and feasible flags must be boolean (feasible may be None)")
        if not isinstance(construction_failure, bool) or (construction_failure and successful):
            raise ValueError("Construction failure must be boolean and cannot be successful")
        if quality is not None:
            quality = _number(quality, "Scientific quality")
        return {"key": key, "quality": quality, "feasible": feasible,
                "successful": successful, "construction_failure": construction_failure}

    def observe_block(self, observations: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
        """Observe one completed collection block without attributing old samples
        to a new target. A window closes only at block end, with at least 64
        attempted proposals. Large blocks therefore produce one larger window,
        at most one target change, and rates with the actual proposal denominator.

        Validate the entire block before mutation. Callers must retain proposal
        order and include evaluation failures, and checkpoint between blocks.
        Recovery-enabled callers must honor ``attempt_allowance`` before
        collecting; oversized blocks are rejected atomically.
        """
        observations = [self._validate_observation(item) for item in observations]
        if len(observations) > self.attempt_allowance(len(observations)):
            raise ValueError("Exploration block exceeds the next construction recovery boundary")
        recovering = self._recovery["status"] == "recovering"
        is_new = False
        feasible = successful = None
        new_count = 0
        for observation in observations:
            key, quality = observation["key"], observation["quality"]
            feasible, successful = observation["feasible"], observation["successful"]
            is_new = successful and key is not None and key not in self._seen
            self.attempts += 1
            if recovering:
                self.suppressed_attempts += 1
                self._recovery["attempts"] += 1
                self._recovery["successes"] += int(successful)
                self._recovery["successful_duplicates"] += int(successful and key is not None and not is_new)
                self._recovery["new_feasible"] += int(is_new and feasible is True)
            else:
                self._window["attempts"] += 1
                self._window["successful"] += int(successful)
                if self.recovery_enabled:
                    self._detect_construction_failure(observation["construction_failure"])
            if is_new:
                new_count += 1
                self._seen.add(key)
                if not recovering:
                    self._window["unique"] += 1
                if feasible is True:
                    if not recovering:
                        self._window["feasible"] += 1
                    if quality is not None:
                        if not recovering:
                            self._window["qualities"].append(quality)
                        if self.best_quality is None or quality > self.best_quality:
                            self.best_quality = quality
                            if not recovering:
                                self._window["improvements"] += 1
        recovery_action = self._finish_recovery_block(recovering) if observations else None
        completed = (recovery_action is None and
                     self._window["attempts"] >= exploration_profile()["window_attempts"])
        summary = None
        action = recovery_action or "collecting"
        if completed:
            summary = _summary(self._window)
            self.windows += 1
            self.completed_attempts += self._window["attempts"]
            action = self._finish_window(summary)
            self._previous_window = summary
            self._window = _empty_window()
        if completed or recovery_action is not None:
            self.last_action = action
        return {**self.diagnostics(), "new": bool(is_new), "feasible": feasible,
                "successful": successful, "window_completed": completed,
                "action": action, "window": summary, "new_count": new_count,
                "attempts_in_block": len(observations)}

    def _detect_construction_failure(self, failed: bool) -> None:
        state, profile = self._recovery, exploration_profile()
        state["consecutive_failures"] = state["consecutive_failures"] + 1 if failed else 0
        state["window_attempts"] += 1
        state["window_failures"] += int(failed)
        if state["window_attempts"] == profile["recovery_detection_window_attempts"]:
            qualifying = state["window_failures"] >= profile["recovery_window_construction_failures"]
            state["qualifying_windows"] = state["qualifying_windows"] + 1 if qualifying else 0
            state["window_attempts"] = state["window_failures"] = 0

    def _reset_outer_feedback(self) -> None:
        # Abandon partial evidence instead of mixing pre/post-recovery policies.
        # Its attempts remain visible in the global proposal clock.
        self.suppressed_attempts += self._window["attempts"]
        self._window = _empty_window()
        self._previous_window = None
        self._trial = None
        self.cooldown_windows = self.stagnant_windows = self.productive_windows = 0

    def _reset_detection(self) -> None:
        for name in ("consecutive_failures", "window_attempts", "window_failures", "qualifying_windows"):
            self._recovery[name] = 0

    def _finish_recovery_block(self, recovering: bool) -> str | None:
        state, profile = self._recovery, exploration_profile()
        if not self.recovery_enabled:
            return None
        if recovering:
            if state["attempts"] < profile["recovery_attempts"]:
                return "recovery_collecting"
            succeeded = state["successes"] >= profile["recovery_min_successes"]
            state["status"] = "monitoring" if succeeded else "failed"
            self._reset_detection()
            self._reset_outer_feedback()
            return "recovery_succeeded" if succeeded else "recovery_failed"
        trigger = None
        if state["consecutive_failures"] >= profile["recovery_consecutive_construction_failures"]:
            trigger = "consecutive_construction_failures"
        elif state["qualifying_windows"] >= profile["recovery_qualifying_windows"]:
            trigger = "dense_construction_failures"
        if trigger is None:
            return None
        state.update(status="recovering", trigger=trigger, prior_target=self.target,
                     entries=state["entries"] + 1, attempts=0, successes=0,
                     successful_duplicates=0, new_feasible=0)
        self.target = profile["recovery_target"]
        self._reset_detection()
        self._reset_outer_feedback()
        return "recovery_started"

    def _finish_window(self, summary: dict[str, Any]) -> str:
        profile = exploration_profile()
        if not self.adaptive:
            return "fixed_target"
        if self._trial is not None:
            if self._trial["settle_remaining"]:
                self._trial["settle_remaining"] -= 1
                return "trial_settling"
            self._trial["measurements"].append(summary)
            if len(self._trial["measurements"]) < profile["trial_measure_windows"]:
                return "trial_measuring"
            trial = _combined(self._trial["measurements"])
            baseline = self._trial["baseline"]
            quality_ok = trial["mean_quality"] is not None and baseline["mean_quality"] is not None
            accept = bool(quality_ok and
                trial["useful_yield"] >= baseline["useful_yield"] and
                trial["mean_quality"] >= baseline["mean_quality"] and
                (trial["useful_yield"] > baseline["useful_yield"] or
                 trial["mean_quality"] > baseline["mean_quality"]) and
                trial["success_rate"] >= baseline["success_rate"])
            if not accept:
                self.target = self._trial["prior_target"]
            self._trial = None
            self.cooldown_windows = profile["cooldown_windows"]
            return "trial_kept_observationally" if accept else "trial_reverted"
        if self.cooldown_windows:
            self.cooldown_windows -= 1
            return "cooldown"
        if summary["success_rate"] < profile["min_success_rate"]:
            self.stagnant_windows = self.productive_windows = 0
            return "evaluation_failure_hold"
        stagnant = summary["novelty_rate"] < profile["low_novelty"] and summary["feasible"] == 0
        productive = (summary["novelty_rate"] >= profile["productive_novelty"] and
                      len(summary["qualities"]) >= profile["min_qualified_quality_samples"])
        self.stagnant_windows = self.stagnant_windows + 1 if stagnant else 0
        self.productive_windows = self.productive_windows + 1 if productive else 0
        if self.stagnant_windows >= profile["sustained_windows"]:
            old = self.target
            self.target = min(profile["target_max"], old + profile["target_step"])
            self.stagnant_windows = self.productive_windows = 0
            self.cooldown_windows = profile["cooldown_windows"]
            return "raise_for_stagnation" if self.target > old else "upper_bound_hold"
        if self.productive_windows >= profile["sustained_windows"] and self.target > profile["target_min"]:
            self._trial = {"prior_target": self.target,
                           "baseline": _combined([self._previous_window, summary]),
                           "settle_remaining": profile["trial_settle_windows"],
                           "measurements": []}
            self.target = max(profile["target_min"], self.target - profile["target_step"])
            self.stagnant_windows = self.productive_windows = 0
            return "lower_target_trial"
        return "hold"

    def state_dict(self) -> dict[str, Any]:
        """JSON-compatible full continuation state, including in-flight trials."""
        return deepcopy({"profile": exploration_profile(),
                         "config": {"initial_target": self.initial_target, "adaptive": self.adaptive,
                                    "recovery": self.recovery_enabled},
                         "target": self.target, "coefficient": self.coefficient,
                         "entropy_updates": self.entropy_updates, "attempts": self.attempts,
                         "completed_attempts": self.completed_attempts,
                         "suppressed_attempts": self.suppressed_attempts,
                         "windows": self.windows, "cooldown_windows": self.cooldown_windows,
                         "stagnant_windows": self.stagnant_windows,
                         "productive_windows": self.productive_windows,
                         "best_quality": self.best_quality, "seen_keys": list(self.seen_keys),
                         "window": self._window, "previous_window": self._previous_window,
                         "trial": self._trial, "last_action": self.last_action,
                         "recovery": self._recovery})

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Validate all fields before replacing state; reject changed recipes."""
        if isinstance(state, Mapping) and isinstance(state.get("profile"), Mapping) and state["profile"].get("version") == 1:
            raise ValueError("Exploration v1 checkpoints cannot resume exactly: construction recovery history is missing")
        if not isinstance(state, Mapping) or set(state) != set(self.state_dict()):
            raise ValueError("Exploration state fields do not match the current schema")
        candidate = deepcopy(dict(state))
        if candidate["profile"] != exploration_profile():
            raise ValueError("Exploration profile does not match this implementation")
        if candidate["config"] != {"initial_target": self.initial_target, "adaptive": self.adaptive,
                                   "recovery": self.recovery_enabled}:
            raise ValueError("Exploration configuration changed on resume")
        profile = exploration_profile()
        candidate["target"] = _number(candidate["target"], "Saved target", low=0.0, high=1.0)
        if not self.adaptive and candidate["target"] != self.initial_target:
            raise ValueError("Fixed exploration target changed in saved state")
        candidate["coefficient"] = _number(candidate["coefficient"], "Saved coefficient",
                                             low=profile["coefficient_min"] * (1 - 1e-14),
                                             high=profile["coefficient_max"] * (1 + 1e-14))
        for name in ("entropy_updates", "attempts", "completed_attempts", "suppressed_attempts", "windows", "cooldown_windows",
                     "stagnant_windows", "productive_windows"):
            candidate[name] = _integer(candidate[name], f"Saved {name}")
        if candidate["cooldown_windows"] > profile["cooldown_windows"]:
            raise ValueError("Saved exploration cooldown exceeds profile")
        if candidate["best_quality"] is not None:
            candidate["best_quality"] = _number(candidate["best_quality"], "Saved best quality")
        keys = candidate["seen_keys"]
        if not isinstance(keys, list) or any(not isinstance(key, str) or not key for key in keys) or len(set(keys)) != len(keys):
            raise ValueError("Saved canonical candidate ledger is invalid")
        recovery = candidate["recovery"]
        if not isinstance(recovery, dict) or set(recovery) != set(_empty_recovery(self.recovery_enabled)):
            raise ValueError("Saved construction recovery fields are invalid")
        for name in ("consecutive_failures", "window_attempts", "window_failures", "qualifying_windows",
                     "entries", "attempts", "successes", "successful_duplicates", "new_feasible"):
            _integer(recovery[name], f"Saved construction recovery {name}")
        if (recovery["status"] not in {"disabled", "monitoring", "recovering", "failed"} or
            recovery["consecutive_failures"] >= profile["recovery_consecutive_construction_failures"] or
            recovery["window_attempts"] >= profile["recovery_detection_window_attempts"] or
            recovery["window_failures"] > recovery["window_attempts"] or
            recovery["qualifying_windows"] >= profile["recovery_qualifying_windows"] or
            not recovery["new_feasible"] + recovery["successful_duplicates"] <= recovery["successes"] <= recovery["attempts"] <= profile["recovery_attempts"]):
            raise ValueError("Saved construction recovery counters are inconsistent")
        if not self.recovery_enabled:
            if recovery != _empty_recovery(False) or candidate["suppressed_attempts"] != 0:
                raise ValueError("Disabled construction recovery has saved activity")
        elif recovery["status"] == "disabled":
            raise ValueError("Enabled construction recovery cannot be disabled in saved state")
        if recovery["entries"] == 0:
            if (recovery["trigger"] is not None or recovery["prior_target"] is not None or
                recovery["attempts"] != 0 or recovery["status"] in {"recovering", "failed"} or
                candidate["suppressed_attempts"] != 0):
                raise ValueError("Saved construction recovery started without an entry")
        else:
            if recovery["trigger"] not in {"consecutive_construction_failures", "dense_construction_failures"}:
                raise ValueError("Saved construction recovery trigger is invalid")
            _number(recovery["prior_target"], "Saved pre-recovery target", low=0.0, high=1.0)
            if candidate["suppressed_attempts"] < (recovery["entries"] - 1) * profile["recovery_attempts"] + recovery["attempts"] + recovery["entries"]:
                raise ValueError("Saved construction recovery proposal clock is inconsistent")
            if recovery["status"] == "recovering":
                valid_result = recovery["attempts"] < profile["recovery_attempts"]
            else:
                enough = recovery["successes"] >= profile["recovery_min_successes"]
                valid_result = (recovery["attempts"] == profile["recovery_attempts"] and
                                ((recovery["status"] == "monitoring" and enough) or
                                 (recovery["status"] == "failed" and not enough)))
            if not valid_result:
                raise ValueError("Saved construction recovery result is inconsistent")
        if recovery["status"] in {"recovering", "failed"}:
            if (candidate["target"] != profile["recovery_target"] or
                any(recovery[name] for name in ("consecutive_failures", "window_attempts", "window_failures", "qualifying_windows")) or
                candidate["trial"] is not None or candidate["previous_window"] is not None or
                any(candidate[name] for name in ("cooldown_windows", "stagnant_windows", "productive_windows"))):
                raise ValueError("Saved construction recovery did not reset ordinary feedback")

        def window(value: Any, *, complete: bool) -> dict[str, Any]:
            expected = set(_empty_window())
            if complete:
                expected |= {"novelty_rate", "success_rate", "useful_yield", "mean_quality"}
            if not isinstance(value, dict) or set(value) != expected:
                raise ValueError("Saved exploration window fields are invalid")
            for name in ("attempts", "successful", "unique", "feasible", "improvements"):
                _integer(value[name], f"Window {name}")
            if not 0 <= value["improvements"] <= value["feasible"] <= value["unique"] <= value["successful"] <= value["attempts"]:
                raise ValueError("Saved exploration window counters are inconsistent")
            qualities = value["qualities"]
            if not isinstance(qualities, list) or len(qualities) > value["feasible"]:
                raise ValueError("Saved exploration quality samples are inconsistent")
            for quality in qualities:
                _number(quality, "Saved quality sample")
            if complete:
                if value["attempts"] == 0 or value != _summary({key: value[key] for key in _empty_window()}):
                    raise ValueError("Saved exploration window summary is inconsistent")
            return value

        partial = window(candidate["window"], complete=False)
        if (partial["attempts"] >= profile["window_attempts"] or
            candidate["attempts"] != candidate["completed_attempts"] + candidate["suppressed_attempts"] + partial["attempts"] or
            candidate["completed_attempts"] < candidate["windows"] * profile["window_attempts"] or
            (candidate["windows"] == 0 and candidate["completed_attempts"] != 0)):
            raise ValueError("Saved exploration proposal clock is inconsistent")
        if recovery["status"] in {"recovering", "failed"} and partial["attempts"]:
            raise ValueError("Saved construction recovery contains ordinary window evidence")
        previous = candidate["previous_window"]
        if previous is not None:
            window(previous, complete=True)
            if previous["attempts"] < profile["window_attempts"]:
                raise ValueError("Saved previous window has wrong length")
        if (previous is not None and candidate["windows"] == 0) or (
            previous is None and (candidate["productive_windows"] != 0 or
                                  (candidate["windows"] > 0 and recovery["entries"] == 0))):
            raise ValueError("Saved exploration previous window is missing or premature")
        trial = candidate["trial"]
        if trial is not None:
            if not self.adaptive or not isinstance(trial, dict) or set(trial) != {
                "prior_target", "baseline", "settle_remaining", "measurements"
            }:
                raise ValueError("Saved exploration trial fields are invalid")
            prior = _number(trial["prior_target"], "Saved trial target", low=0.0, high=1.0)
            if candidate["target"] != max(0.0, prior - profile["target_step"]):
                raise ValueError("Saved exploration trial target is inconsistent")
            window(trial["baseline"], complete=True)
            if trial["baseline"]["attempts"] < 2 * profile["window_attempts"]:
                raise ValueError("Saved exploration trial baseline has wrong length")
            _integer(trial["settle_remaining"], "Saved trial settling", high=profile["trial_settle_windows"])
            measurements = trial["measurements"]
            if not isinstance(measurements, list) or len(measurements) >= profile["trial_measure_windows"]:
                raise ValueError("Saved exploration trial measurements are invalid")
            for measurement in measurements:
                window(measurement, complete=True)
                if measurement["attempts"] < profile["window_attempts"]:
                    raise ValueError("Saved exploration trial measurement has wrong length")
            if trial["settle_remaining"] and measurements:
                raise ValueError("Saved exploration trial measured before settling")
        if not isinstance(candidate["last_action"], str):
            raise ValueError("Saved exploration action must be a string")
        for name in ("target", "coefficient", "entropy_updates", "attempts", "completed_attempts", "suppressed_attempts", "windows",
                     "cooldown_windows", "stagnant_windows", "productive_windows", "best_quality", "last_action"):
            setattr(self, name, candidate[name])
        self._seen = set(keys)
        self._window = partial
        self._previous_window = previous
        self._trial = trial
        self._recovery = recovery
