"""Adaptive DQN recovery respects typed failures, wave boundaries and learner state."""
from __future__ import annotations

import collections
import copy
import json

import joblib
import numpy as np
import pytest
import torch

from rl_matdesign import training
from rl_matdesign.utils.rollout_errors import ConstructionRecoveryFailed
from tests.test_cross_formula_training import Predictor, ScriptedEnv, optimizer_steps, run_dqn, saved


class RecoveryEnv(ScriptedEnv):
    def allowed_actions(self):
        if self.candidate == "blocked" and self.counter == 1:
            return []
        return super().allowed_actions()


@pytest.fixture
def sampled_targets(monkeypatch):
    targets = []
    rollout = training._rollout_policy_episode

    def capture(**kwargs):
        targets.append(kwargs["exploration_target"])
        return rollout(**kwargs)

    monkeypatch.setattr(training, "_rollout_policy_episode", capture)
    return targets


@pytest.mark.parametrize("size", [1, 20])
@pytest.mark.parametrize("mode", ["mc", "bootstrap"])
def test_failed_only_waves_enter_uniform_recovery_and_save_terminal_checkpoint(
        tmp_path, sampled_targets, size, mode):
    predictor = Predictor(size)
    env = RecoveryEnv(["A"] + ["blocked"] * 193, predictor)
    with pytest.raises(ConstructionRecoveryFailed) as caught:
        run_dqn(env, tmp_path, n_warmup_eps=1, dqn_num_train_eps=5,
                dqn_target_mode=mode, value_normalization="popart",
                checkpoint_cfg={"path": str(tmp_path / "checkpoint.pt"), "freq": 0,
                                "scaler_path": str(tmp_path / "std_scaler.bin")})
    assert sampled_targets == [.7] * 64 + [1.] * 128
    assert len(env.starts) == 193  # Warmup plus exactly 192 failed constructions.
    assert predictor.scalar + [name for wave in predictor.waves for name in wave] == ["A"]
    state = saved(tmp_path)
    assert joblib.load(tmp_path / "std_scaler.bin").n_features_in_ == 2
    assert state["episodes_completed"] == state["training_episodes_completed"] == 0
    assert state["training_budget_state"]["counted"] == 1
    assert len(state["buffer"]) == 2 and state["opt_state"]["state"] == {}
    assert state["exploration_state"]["attempts"] == 192
    diagnostics = caught.value.diagnostics
    assert diagnostics["recovery_status"] == "failed"
    assert diagnostics["recovery_attempts"] == 128
    assert diagnostics["recovery_successes"] == diagnostics["recovery_new_feasible"] == 0
    report = json.loads((tmp_path / "construction_recovery_failure.json").read_text())
    assert report["diagnostics"] == diagnostics
    assert not list(tmp_path.glob("checkpoint-ep*.pt"))


@pytest.mark.parametrize("size", [1, 20])
def test_recovery_counts_evaluated_duplicates_and_preserves_real_learning(
        tmp_path, sampled_targets, size):
    predictor = Predictor(size)
    env = RecoveryEnv(["A"] + ["blocked"] * 64 + ["A"] * 64 + ["blocked"] * 64 + ["B"], predictor)
    _, _, rows = run_dqn(env, tmp_path, n_warmup_eps=1, dqn_num_train_eps=1,
                         dqn_buffer_size=200, dqn_target_mode="mc",
                         checkpoint_cfg={"path": str(tmp_path / "checkpoint.pt"), "freq": 32})
    assert sampled_targets == [.7] * 64 + [1.] * 129
    online = [row for row in rows if row["phase"] == "dqn_train"]
    assert len(online) == 65
    assert [row["budget_counted"] for row in online] == [False] * 64 + [True]
    assert [row["terminal_reward"] for row in online] == [1.] * 64 + [2.]
    assert all(row["exploration_target_used"] == 1. for row in online)
    assert online[-1]["exploration_recovery_status"] == "monitoring"
    assert online[-1]["exploration_recovery_attempts"] == 128
    assert online[-1]["exploration_recovery_successes"] == 64
    assert online[-1]["exploration_recovery_successful_duplicates"] == 64
    assert online[-1]["exploration_recovery_new_feasible_yield"] == 0
    state = saved(tmp_path)
    assert optimizer_steps(state) == {65}
    assert len(state["buffer"]) == 132
    assert state["training_budget_state"]["counted"] == 2
    assert state["exploration_state"]["attempts"] == 193


@pytest.mark.parametrize("size", [1, 20])
def test_predictor_failure_retains_short_retry_limit_without_construction_recovery(
        tmp_path, sampled_targets, size):
    predictor = Predictor(size)
    env = RecoveryEnv(["A"] + ["X"] * 20, predictor)
    with pytest.raises(RuntimeError, match="11 consecutive candidates all failed evaluation") as caught:
        run_dqn(env, tmp_path, n_warmup_eps=1)
    assert not isinstance(caught.value, ConstructionRecoveryFailed)
    assert len(env.starts) == 12 and sampled_targets == [.7] * 11
    assert env.exploration_state["attempts"] == 11
    assert env.exploration_state["recovery"]["status"] == "monitoring"
    assert not (tmp_path / "construction_recovery_failure.json").exists()


def _assert_state_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for name, value in expected.items():
            _assert_state_equal(actual[name], value)
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            _assert_state_equal(actual_item, expected_item)
    else:
        assert actual == expected


@pytest.mark.parametrize("mode", ["mc", "bootstrap"])
@pytest.mark.parametrize("normalization", ["none", "popart"])
def test_resume_in_recovery_reproduces_optimizer_replay_and_controller(
        tmp_path, monkeypatch, mode, normalization):
    captured = {}
    save = training._save_checkpoint

    def capture(path, data, numbered_path=None):
        result = save(path, data, numbered_path=numbered_path)
        if data.get("training_episodes_completed") == 32:
            captured["mid"] = torch.load(path, weights_only=False)
        return result

    monkeypatch.setattr(training, "_save_checkpoint", capture)
    candidates = ["A"] + ["blocked"] * 64 + ["A"] * 64 + ["blocked"] * 64 + ["B"]
    qnet, scaler, _ = run_dqn(
        RecoveryEnv(candidates, Predictor(4)), tmp_path, n_warmup_eps=1,
        dqn_num_train_eps=1, dqn_target_mode=mode, dqn_buffer_size=200,
        value_normalization=normalization,
        checkpoint_cfg={"path": str(tmp_path / "checkpoint.pt"), "freq": 32})
    expected = saved(tmp_path)
    mid = captured["mid"]
    assert mid["exploration_state"]["recovery"]["status"] == "recovering"
    assert mid["exploration_state"]["recovery"]["attempts"] == 32
    resumed_model = copy.deepcopy(qnet)
    resumed_model.load_state_dict(mid["qnet_state"])
    resumed_target = None
    if mode == "bootstrap":
        resumed_target = copy.deepcopy(resumed_model)
        resumed_target.load_state_dict(mid["target_net_state"])
    optimizer = torch.optim.Adam(resumed_model.parameters())
    optimizer.load_state_dict(mid["opt_state"])
    resume = {
        "qnet": resumed_model, "scaler": scaler, "target_net": resumed_target,
        "optimizer": optimizer, "buffer": collections.deque(mid["buffer"], maxlen=200),
        "start_ep": mid["episodes_completed"],
        "training_episodes_completed": mid["training_episodes_completed"],
        "training_budget_state": mid["training_budget_state"],
        "exploration_state": mid["exploration_state"], "rng_state": mid["rng_state"],
    }
    run_dqn(RecoveryEnv(["A"] * 32 + ["blocked"] * 64 + ["B"], Predictor(4)), tmp_path,
            n_warmup_eps=1, dqn_num_train_eps=1, dqn_target_mode=mode, dqn_buffer_size=200,
            value_normalization=normalization,
            resume_state=resume,
            checkpoint_cfg={"path": str(tmp_path / "checkpoint.pt"), "freq": 32})
    actual = saved(tmp_path)
    for name in ("qnet_state", "target_net_state", "opt_state", "buffer", "rng_state",
                 "exploration_state", "training_budget_state", "episodes_completed",
                 "training_episodes_completed", "scaler_fingerprint"):
        _assert_state_equal(actual[name], expected[name])
    if normalization == "popart":
        assert actual["qnet_state"]["value_normalizer.updates"].item() == 65
        if mode == "bootstrap":
            assert actual["target_net_state"]["value_normalizer.updates"].item() == 64


@pytest.mark.parametrize("size", [1, 20])
def test_recovery_samples_uniformly_over_multiple_legal_actions(tmp_path, monkeypatch, size):
    class MultiActionEnv(RecoveryEnv):
        def allowed_actions(self):
            if self.candidate == "blocked" and self.counter == 1:
                return []
            return [((1., 0.), (1.,)), ((0., 1.), (1.,))]

    probabilities = []
    choice = np.random.choice

    def capture_choice(count, *args, **kwargs):
        if kwargs.get("p") is not None:
            probabilities.append(np.array(kwargs["p"], copy=True))
        return choice(count, *args, **kwargs)

    monkeypatch.setattr(np.random, "choice", capture_choice)
    env = MultiActionEnv(["A"] + ["blocked"] * 64 + ["B"], Predictor(size))
    with torch.random.fork_rng():
        torch.manual_seed(0)
        _, _, rows = run_dqn(
            env, tmp_path, n_warmup_eps=1, dqn_num_train_eps=1,
            elem_feats_scaled=np.array([[.1, .2], [.9, -.5]]),
            dqn_target_mode="mc")
    # Each rejected prefix samples once; the constructed recovery episode
    # samples twice. Observe probabilities actually supplied to the RNG.
    assert len(probabilities) == 66
    assert all(not np.allclose(values, [.5, .5]) for values in probabilities[:64])
    for values in probabilities[64:]:
        np.testing.assert_array_equal(values, [.5, .5])
    online = [row for row in rows if row["phase"] == "dqn_train"]
    assert online[0]["exploration_target_used"] == 1.
    assert online[0]["exploration_entropy"] == pytest.approx(1.)


def test_existing_duplicate_stop_preempts_recovery_budget(tmp_path):
    env = RecoveryEnv(["A"] + ["blocked"] * 64 + ["A"] * 20, Predictor(8))
    with pytest.raises(RuntimeError, match="3 consecutive duplicate"):
        run_dqn(env, tmp_path, n_warmup_eps=1, dqn_num_train_eps=1,
                train_max_duplicate_attempts=3)
    assert len(env.starts) == 68
    assert saved(tmp_path)["exploration_state"]["recovery"]["attempts"] == 3
