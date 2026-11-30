"""Bounded DQN construction recovery, independent of scientific novelty."""
import copy
import json

import pytest

from rl_matdesign.exploration import ExplorationController, exploration_profile


def failure(*, construction=True):
    return {"key": None, "quality": None, "feasible": None,
            "successful": False, "construction_failure": construction}


def success(key="duplicate", *, feasible=True):
    return {"key": key, "quality": 1., "feasible": feasible, "successful": True}


def feed(controller, outcomes):
    outcomes = list(outcomes)
    result = None
    while outcomes:
        size = controller.attempt_allowance(len(outcomes))
        assert size > 0
        result = controller.observe_block(outcomes[:size])
        outcomes = outcomes[size:]
    return result


def start_recovery(controller):
    result = feed(controller, [failure()] * 64)
    assert result["action"] == "recovery_started"
    assert controller.target == 1.
    assert result["recovery_attempts"] == 0


def roundtrip(controller):
    state = json.loads(json.dumps(controller.state_dict()))
    restored = ExplorationController(controller.initial_target, controller.adaptive,
                                     recovery=controller.recovery_enabled)
    restored.load_state_dict(state)
    assert restored.state_dict() == controller.state_dict()
    return restored


def test_consecutive_trigger_and_fresh_recovery_budget():
    controller = ExplorationController(initial_target=0., recovery=True)
    feed(controller, [failure()] * 63)
    assert controller.diagnostics()["recovery_status"] == "monitoring"
    assert controller.attempt_allowance(1000) == 1
    result = controller.observe(**failure())
    assert result["recovery_trigger"] == "consecutive_construction_failures"
    assert result["recovery_remaining"] == 128
    assert controller.attempt_allowance(1000) == 128
    assert controller.state_dict()["suppressed_attempts"] == 64
    roundtrip(controller)


def test_streak_crosses_nonoverlapping_window_boundary():
    controller = ExplorationController(recovery=True)
    feed(controller, [success()] + [failure()] * 63)
    assert controller.attempt_allowance(64) == 1
    assert controller.observe(**failure())["action"] == "recovery_started"
    assert controller.attempts == 65
    assert controller.state_dict()["completed_attempts"] == 64
    assert controller.state_dict()["suppressed_attempts"] == 1
    roundtrip(controller)


def test_two_dense_windows_trigger_despite_successful_duplicates():
    controller = ExplorationController(recovery=True)
    controller.seed_seen(["duplicate"])
    dense = [failure()] * 29 + [success()] + [failure()] * 29 + [success()] * 5
    first = feed(controller, dense)
    assert first["construction_qualifying_windows"] == 1
    assert first["construction_failure_streak"] == 0
    assert first["recovery_status"] == "monitoring"
    result = feed(controller, dense)
    assert result["recovery_trigger"] == "dense_construction_failures"
    assert result["recovery_attempts"] == 0
    assert len(controller.seen_keys) == 1


def test_nonqualifying_window_resets_density_evidence():
    controller = ExplorationController(recovery=True)
    dense = [failure()] * 58 + [success()] * 6
    sparse = [failure()] * 57 + [success()] * 7
    feed(controller, dense + sparse + dense)
    assert controller.diagnostics()["recovery_status"] == "monitoring"
    assert controller.diagnostics()["construction_qualifying_windows"] == 1
    assert feed(controller, dense)["action"] == "recovery_started"


def test_predictor_failure_is_neither_construction_failure_nor_success():
    controller = ExplorationController(recovery=True)
    feed(controller, [failure()] * 63)
    controller.observe(**failure(construction=False))
    assert controller.diagnostics()["construction_failure_streak"] == 0
    assert controller.diagnostics()["construction_qualifying_windows"] == 1
    feed(controller, [failure(construction=False)] * 128)
    assert controller.diagnostics()["construction_qualifying_windows"] == 0
    assert controller.diagnostics()["recovery_status"] == "monitoring"
    start_recovery(controller)
    result = feed(controller, [failure(construction=False)] * 128)
    assert result["recovery_successes"] == 0
    assert result["recovery_status"] == "failed"


def test_successful_duplicates_break_streak_without_erasing_window():
    controller = ExplorationController(recovery=True)
    controller.seed_seen(["duplicate"])
    feed(controller, [failure()] * 57)
    result = controller.observe(**success())
    assert result["construction_failure_streak"] == 0
    assert result["construction_window_attempts"] == 58
    assert result["construction_window_failures"] == 57
    assert controller.attempt_allowance(64) == 6


@pytest.mark.parametrize("successes,expected", [(63, "failed"), (64, "monitoring"), (128, "monitoring")])
def test_recovery_requires_full_128_attempts_and_at_least_64_successes(successes, expected):
    controller = ExplorationController(recovery=True)
    controller.seed_seen(["duplicate"])
    start_recovery(controller)
    outcomes = [success()] * successes + [failure()] * (128 - successes)
    feed(controller, outcomes[:127])
    assert controller.target == 1.
    assert controller.diagnostics()["recovery_status"] == "recovering"
    assert controller.attempt_allowance(1000) == 1
    result = controller.observe(**outcomes[-1])
    assert result["recovery_status"] == expected
    assert result["recovery_attempts"] == 128
    assert result["recovery_successes"] == successes
    assert result["recovery_successful_duplicates"] == successes
    assert result["recovery_new_feasible"] == 0
    assert result["recovery_new_feasible_yield"] == 0.
    assert controller.target == 1.
    assert controller.attempts == 192
    roundtrip(controller)


def test_recovery_counts_new_feasible_discoveries_separately():
    controller = ExplorationController(recovery=True)
    start_recovery(controller)
    outcomes = ([success(f"good-{i}") for i in range(32)] +
                [success(f"bad-{i}", feasible=False) for i in range(32)] +
                [success("good-0")] * 32 + [failure()] * 32)
    result = feed(controller, outcomes)
    assert result["recovery_successes"] == 96
    assert result["recovery_successful_duplicates"] == 32
    assert result["recovery_new_feasible"] == 32
    assert result["recovery_new_feasible_yield"] == .25
    assert len(controller.seen_keys) == 64
    assert controller.best_quality == 1.


def test_entry_cancels_trial_and_baseline_recovery_never_scores_old_trial():
    controller = ExplorationController(recovery=True)
    feed(controller, [success(str(i)) for i in range(128)])
    assert controller.state_dict()["trial"] is not None
    start_recovery(controller)
    state = controller.state_dict()
    assert state["trial"] is None
    assert state["previous_window"] is None
    assert state["cooldown_windows"] == 0
    assert state["productive_windows"] == state["stagnant_windows"] == 0
    feed(controller, [success(f"recovery-{i}") for i in range(64)])
    assert controller.target == 1.
    assert controller.diagnostics()["recovery_status"] == "recovering"
    feed(controller, [success(f"recovery-{i}") for i in range(64, 128)])
    assert controller.target == 1.
    assert controller.state_dict()["previous_window"] is None
    feed(controller, [success(f"fresh-{i}") for i in range(64)])
    assert controller.target == 1.
    assert feed(controller, [success(f"fresh-{i}") for i in range(64, 128)])["action"] == "lower_target_trial"
    assert controller.target == .95
    roundtrip(controller)


def test_failed_recovery_terminal_and_oversized_blocks_atomic():
    controller = ExplorationController(recovery=True)
    before = controller.state_dict()
    with pytest.raises(ValueError, match="boundary"):
        controller.observe_block([failure()] * 65)
    assert controller.state_dict() == before
    start_recovery(controller)
    feed(controller, [failure()] * 128)
    before = controller.state_dict()
    assert controller.attempt_allowance(1000) == 0
    with pytest.raises(ValueError, match="boundary"):
        controller.observe(**failure())
    assert controller.state_dict() == before
    assert controller.diagnostics()["recovery_entries"] == 1


def test_resume_detection_recovery_and_subsequent_adaptation_exactly():
    controller = ExplorationController(recovery=True)
    feed(controller, [failure()] * 31)
    restored = roundtrip(controller)
    assert feed(controller, [failure()] * 33) == feed(restored, [failure()] * 33)
    feed(controller, [success()] * 57 + [failure()] * 9)
    restored = roundtrip(controller)
    tail = [success(str(i)) for i in range(62)]
    assert feed(controller, tail) == feed(restored, tail)
    assert controller.state_dict() == restored.state_dict()
    assert controller.diagnostics()["recovery_status"] == "monitoring"


def test_default_disabled_preserves_large_blocks_and_failed_evaluation_hold():
    controller = ExplorationController()
    assert controller.attempt_allowance(512) == 512
    result = controller.observe_block([failure()] * 512)
    assert result["window"]["attempts"] == 512
    assert result["action"] == "evaluation_failure_hold"
    assert controller.target == .7
    assert result["recovery_status"] == "disabled"
    roundtrip(controller)
    with pytest.raises(ValueError, match="requires adaptive"):
        ExplorationController(adaptive=False, recovery=True)


@pytest.mark.parametrize("mutation", [
    lambda s: s["recovery"].update(successes=129),
    lambda s: s["recovery"].update(status="monitoring"),
    lambda s: s["recovery"].update(consecutive_failures=1),
    lambda s: s.update(target=.7),
    lambda s: s.update(suppressed_attempts=0),
    lambda s: s["config"].update(recovery=False),
])
def test_invalid_recovery_checkpoint_rejected_atomically(mutation):
    controller = ExplorationController(recovery=True)
    start_recovery(controller)
    before = controller.state_dict()
    malformed = copy.deepcopy(before)
    mutation(malformed)
    with pytest.raises(ValueError):
        controller.load_state_dict(malformed)
    assert controller.state_dict() == before


def test_profile_bump_rejects_inventing_missing_v1_history():
    assert exploration_profile()["version"] == 2
    controller = ExplorationController()
    with pytest.raises(ValueError, match="v1 checkpoints cannot resume exactly"):
        controller.load_state_dict({"profile": {"version": 1}})


def test_invalid_construction_observations_do_not_mutate_controller():
    controller = ExplorationController(recovery=True)
    before = controller.state_dict()
    with pytest.raises(ValueError, match="cannot be successful"):
        controller.observe(**success(), construction_failure=True)
    assert controller.state_dict() == before
