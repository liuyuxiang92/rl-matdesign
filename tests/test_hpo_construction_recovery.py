"""Construction recovery stops are terminal, paid HPO outcomes, not job retries."""
from contextlib import ExitStack
import csv
import json
import signal
import subprocess

import pytest

from rl_matdesign.experiment import _validate_exploration_resume
from rl_matdesign.exploration import ExplorationController
from rl_matdesign.hpo.job_runner import JobRunner
from rl_matdesign.hpo.restart import _inspect_job, _validate_exploration_state
from rl_matdesign.hpo.spec import load_plan
from rl_matdesign.utils.candidate_records import CandidateRecorder
from rl_matdesign.utils.episode_batch import CandidateEvaluationFailed
from rl_matdesign.utils.hpo_stop import checkpoint_committed, cooperative_worker_stop
from rl_matdesign.utils.rollout_errors import ConstructionRecoveryFailed, InfeasibleEpisode
from rl_matdesign.utils.candidate_budget import EfficiencyLimitReached
from rl_matdesign.utils.timing import PredictorTimer
from tests.test_hpo_cooperative_worker_stop import checkpoint
from tests.test_hpo_v2_job_runner import FakeWorker, public_plan_path
from tests.test_cross_formula_training import Predictor, run_dqn
from tests.test_dqn_construction_recovery import RecoveryEnv


STATUS = "INFEASIBLE_CONSTRUCTION_RECOVERY"


def test_failure_types_and_used_target_remain_in_paid_ledger(tmp_path):
    recorder = CandidateRecorder(tmp_path, 10, ratio_limit=100.)
    for failure, kind, target in [
        (InfeasibleEpisode("no legal continuation"), "construction_infeasibility", .3),
        (CandidateEvaluationFailed("prediction unavailable"), "evaluation_failure", 1.),
    ]:
        recorder.start()
        recorder.failure(failure=failure, metadata={"exploration_target_used": target, "unrelated": 1})
        ledger = json.loads(recorder.budget_path.read_text())
        assert ledger["last_failure"] == {
            "kind": kind, "error_type": type(failure).__name__, "message": str(failure),
            "exploration_target_used": target,
        }
    assert ledger["attempts_started"] == ledger["failed_attempts"] == 2
    assert ledger["pending"] == 0
    state = recorder.checkpoint_state()
    recorder.close()
    resumed = CandidateRecorder(tmp_path, 10, ratio_limit=100., resume_state=state)
    assert resumed.last_failure == ledger["last_failure"]


def test_terminal_failure_preserves_diagnostics_and_cannot_restart_paid_job(tmp_path):
    diagnostics = {"recovery_attempts": 128, "recovery_successes": 0,
                   "recovery_min_successes": 64, "recovery_attempt_limit": 128,
                   "recovery_new_feasible": 0, "recovery_new_feasible_yield": 0.}
    with pytest.raises(ConstructionRecoveryFailed):
        with ExitStack() as resources:
            recorder = CandidateRecorder(tmp_path, 10, ratio_limit=100.)
            resources.callback(recorder.close)
            for _ in range(192):
                recorder.start()
                recorder.failure(failure=InfeasibleEpisode("no legal continuation"),
                                 metadata={"exploration_target_used": 1.})
            state = recorder.checkpoint_state()
            raise ConstructionRecoveryFailed(diagnostics)
    ledger = json.loads(recorder.budget_path.read_text())
    assert ledger["status"] == STATUS
    assert ledger["attempts_started"] == ledger["failed_attempts"] == 192
    assert ledger["construction_recovery"] == diagnostics
    assert recorder.records_path.read_bytes() == b""
    with pytest.raises(ValueError, match="Terminal HPO jobs"):
        CandidateRecorder(tmp_path, 10, ratio_limit=100., resume_state=state)


@pytest.mark.parametrize("preserve_first", [False, True])
def test_hpo_scores_failure_and_reuses_terminal_artifacts_without_sampling(tmp_path, monkeypatch, preserve_first):
    source = public_plan_path(tmp_path)
    runner = JobRunner(load_plan(source), tmp_path / "campaign")
    worker = FakeWorker(monkeypatch)
    worker.ledger_updates = {
        "status": STATUS, "phase": "train", "unique_evaluated": 2,
        "attempts_started": 10, "failed_attempts": 8, "pending": 0,
        "preparation_only_attempts": 0, "max_attempts": 11, "ratio_limit": 1.5,
    }
    worker.archive_transform = lambda rows: rows[:2]
    monkeypatch.setattr(subprocess.Popen, "returncode", 1)
    raw = runner.execute({"pg_batch_eps": 2}, 8, 11, "train")
    if preserve_first:
        runner.preserve(raw)
        result = JobRunner(load_plan(source), runner.out)({"pg_batch_eps": 2}, 8, 11, "train")
    else:
        result = runner.finalize(raw)
    assert result["status"] == STATUS
    assert result["score"] == -1.0 and not result["eligible_for_selection"]
    assert result["returncode"] == 1
    assert result["raw_metrics"]["attempts_started"] == 10
    assert _inspect_job(worker.calls[0]["directory"], "a2c")["classification"] == "CACHED"
    assert JobRunner(load_plan(source), runner.out)({"pg_batch_eps": 2}, 8, 11, "train") == result
    assert len(worker.calls) == 1


@pytest.mark.parametrize("kind,recovery", [("dqn", True), ("pg", False), ("hpo_generation", False)])
def test_resume_boundaries_select_recovery_for_adaptive_dqn_training_only(kind, recovery):
    state = ExplorationController(.7, recovery=recovery).state_dict()
    saved = {"type": kind, "exploration_state": state, "exploration_adaptive": True}
    config = {"exploration_target": .7, "exploration_adaptive": True}
    _validate_exploration_resume(saved, config)
    assert _validate_exploration_state(saved, config)
    wrong = {**saved, "exploration_state": ExplorationController(.7, recovery=not recovery).state_dict()}
    with pytest.raises(ValueError, match="configuration changed"):
        _validate_exploration_resume(wrong, config)
    with pytest.raises(ValueError, match="configuration changed"):
        _validate_exploration_state(wrong, config)


def test_pending_signal_does_not_mask_terminal_recovery_failure():
    data = checkpoint()
    data["exploration_state"] = {"recovery": {"status": "failed"}}
    with cooperative_worker_stop():
        signal.raise_signal(signal.SIGTERM)
        checkpoint_committed(data)


@pytest.mark.parametrize("size", [1, 20])
def test_real_attempt_csv_preserves_target_for_every_failed_rollout(tmp_path, size):
    path = tmp_path / "episode_timing.csv"
    timer = PredictorTimer(Predictor(size), episode_log_path=str(path))
    env = RecoveryEnv(["A"] + ["blocked"] * 192, timer)
    with pytest.raises(ConstructionRecoveryFailed):
        run_dqn(env, tmp_path, timer=timer, n_warmup_eps=1,
                checkpoint_cfg={"path": str(tmp_path / "checkpoint.pt"), "freq": 0,
                                "scaler_path": str(tmp_path / "std_scaler.bin")})
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 193
    assert rows[0]["phase"] == "dqn_warmup"
    assert float(rows[0]["exploration_target_used"]) == 1.
    assert [float(row["exploration_target_used"]) for row in rows[1:]] == [.7] * 64 + [1.] * 128
    assert all(row["status"] == "infeasible" for row in rows[1:])
    assert (tmp_path / "std_scaler.bin").is_file()


@pytest.mark.parametrize("size", [1, 20])
@pytest.mark.parametrize("ratio", [1.5, 10.])
def test_hpo_attempt_limit_preempts_detection_or_active_recovery(tmp_path, size, ratio):
    env = RecoveryEnv(["A"] + ["blocked"] * 220, Predictor(size))
    recorder = CandidateRecorder(tmp_path, target_unique=10, ratio_limit=ratio)
    env.hpo_recorder = recorder
    with pytest.raises(EfficiencyLimitReached):
        run_dqn(env, tmp_path, n_warmup_eps=1, dqn_num_train_eps=9)
    assert recorder.budget.status == "INFEASIBLE_EFFICIENCY"
    assert recorder.budget.attempts_started == len(env.starts)
    assert recorder.budget.failures == len(env.starts) - 1
    assert recorder.budget.pending == 0
    assert recorder.budget.attempts_started <= recorder.budget.max_attempts
    state = env.exploration_state
    assert state["attempts"] == recorder.budget.failures
    assert state["recovery"]["status"] == ("monitoring" if ratio == 1.5 else "recovering")
    assert not (tmp_path / "construction_recovery_failure.json").exists()
