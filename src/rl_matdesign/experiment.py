#!/usr/bin/env python3
"""Config-driven general entry point for rl_matdesign experiments.

Replaces the OOH-specific run_ABCDEOOH_experiment.py with a single script
that works for any material system configured via a YAML file.

Usage
-----
    python scripts/run_experiment.py --config configs/hea.yaml --method a2c \\
        --out runs/hea_a2c_seed0 --seed 0

    python scripts/run_experiment.py --config configs/perovskite.yaml --method dqn \\
        --out runs/perovskite_dqn_seed1 --seed 1
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import random
import sys
from pathlib import Path
import signal
import threading
import time
import warnings
from contextlib import ExitStack

# Required for torch.use_deterministic_algorithms(True) with CUDA >= 10.2.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

warnings.filterwarnings(
    "ignore",
    message=r"^PymatgenData\(impute_nan=False\):.*",
    category=UserWarning,
)

import joblib
import numpy as np
import torch

from rl_matdesign.configuration import (
    build_constraint_filter,
    build_env,
    build_predictor,
    load_config,
)
from rl_matdesign.calibration_run import CALIBRATION_ARTIFACT, CALIBRATION_STATE, prepare_reward_calibration
from rl_matdesign.config_schema import load_yaml_config, resolve_run_configs
from rl_matdesign.utils.provenance import write_run_manifest
from rl_matdesign.utils.model_contract import load_artifact, save_weights, validate_scaler
from rl_matdesign.action_features import value_alphabet
from rl_matdesign.model import PolicyNet, QRegressor, ValueNet
from rl_matdesign.training import (
    _fit_scaler_from_warmup,
    _precompute_elem_features,
    generate_candidates,
    train_dqn_online,
    train_pg,
)
from rl_matdesign.utils.metrics import RunMetrics
from rl_matdesign.utils.seeding import set_global_seed, isolated_rng
from rl_matdesign.utils.execution_contract import (
    execution_contract, generation_sampling_contract, require_execution_contract,
)
from rl_matdesign.utils.timing import PhaseTimer, PredictorTimer
from rl_matdesign.utils.training_budget import TrainingBudget
from rl_matdesign.utils.training_samples import TrainingSampleWriter


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="General RL material design experiment")
    p.add_argument("--config", required=True, help="Path to YAML config file")
    p.add_argument("--method", choices=["dqn", "reinforce", "a2c"], default=None,
                   help="RL method (overrides config 'method' field)")
    p.add_argument("--out", help="Output directory (required unless --validate-config)")
    p.add_argument("--validate-config", action="store_true",
                   help="Print resolved settings and their sources without loading a predictor.")
    p.add_argument("--eval-seed", type=int, default=None,
                   help="Evaluation/structure-sampling seed; overrides YAML (default 0).")
    p.add_argument("--train-seed", type=int, default=None,
                   help="Training RNG seed; overrides YAML, otherwise falls back to eval_seed.")
    p.add_argument("--train-budget", type=int, default=None,
                   help="Shared paid training-candidate budget, including rewarded warmup.")
    p.add_argument("--gen-seed", type=int, default=None,
                   help="Generation RNG seed; overrides YAML, otherwise falls back to eval_seed.")
    p.add_argument("--parallel-jobs", type=int, default=None,
                   help="Maximum simultaneous seed runs; overrides YAML parallel_jobs (default 1).")
    p.add_argument("--device", default=None, help="torch device (default: auto)")
    p.add_argument("--save-checkpoint-freq", type=int, default=0, metavar="N",
                   dest="save_checkpoint_freq",
                   help="Save mid-training checkpoint every N episodes (DQN) or N iterations (PG). 0 disables. "
                        "Each save atomically replaces <out>/checkpoint.pt; no numbered history is retained.")
    p.add_argument("--only-generate", action="store_true",
                   help="Skip training; load saved model + scaler and generate candidates only. "
                        "Defaults to loading <out>/policy.pt (PG) or <out>/qnet.pt (DQN) and <out>/std_scaler.bin.")
    p.add_argument("--resume-training", action="store_true",
                   help="Load an existing model/checkpoint and continue training. "
                        "For PG: loads std_scaler.bin + checkpoint.pt and continues toward the total budget. "
                        "For DQN: loads std_scaler.bin + checkpoint.pt (qnet, target_net, optimizer, replay "
                        "buffer, prediction caches, exploration controller, episode counter) for exact-state resume; falls back to "
                        "qnet.pt (weights only — buffer/controller/episode reset) when no mid-checkpoint exists. "
                        "Cannot be combined with --only-generate.")
    p.add_argument("--skip-generation", action="store_true",
                   help="Run training but skip candidate generation.")
    p.add_argument("--load-qnet", type=str, default=None,
                   help="Path to saved qnet.pt state dict (default: <out>/qnet.pt).")
    p.add_argument("--load-policy", type=str, default=None,
                   help="Path to saved policy.pt state dict (default: <out>/policy.pt).")
    p.add_argument("--load-scaler", type=str, default=None,
                   help="Path to saved std_scaler.bin (default: <out>/std_scaler.bin).")
    p.add_argument("--load-value-net", type=str, default=None,
                   help="Path to saved value_net.pt state dict (default: <out>/value_net.pt).")
    p.add_argument("--dqn-loss", choices=["mse", "smoothl1"], default=None,
                   dest="dqn_loss",
                   help="Loss function for DQN training (default: from config or smoothl1).")
    p.add_argument("--dqn-augment-permutations", type=int, default=None, metavar="K",
                   dest="dqn_augment_permutations",
                   help="DQN-only: insert K permutation-augmented copies of each completed "
                        "episode into the replay buffer (terminal reward is reused — no extra "
                        "predictor calls). Within-episode duplicate rows are skipped. Ignored "
                        "with a warning for REINFORCE/A2C (on-policy methods can't use "
                        "permuted trajectories). Default 0 (off). Overrides config "
                        "'dqn_augment_permutations'.")
    p.add_argument("--dqn-target-mode", choices=["bootstrap", "mc"], default=None,
                   dest="dqn_target_mode",
                   help="DQN-only: regression target. 'bootstrap' (default) uses the one-step "
                        "TD target r + gamma*max_a' Q_target(s',a'); 'mc' regresses to the fixed "
                        "discounted Monte-Carlo return G (no bootstrap, matches the reference npj "
                        "DQN). Overrides config 'dqn_target_mode'.")
    p.add_argument("--max-gen-attempts", type=int, default=None,
                   dest="max_gen_attempts",
                   help="Max generation attempts before stopping. Default: 10 × num_gen_eps.")
    p.add_argument("--train-count-duplicates", action="store_true",
                   default=None,
                   help="Count repeated terminal candidates toward training budgets (default false). "
                        "Without this flag, preserve the YAML setting; repeats still train.")
    p.add_argument("--train-max-duplicate-attempts", type=int, default=None,
                   help="Stop after this many consecutive duplicate training episodes in "
                        "unique-budget mode (default 1000). Overrides YAML.")
    p.add_argument("--value-normalization", choices=["none", "property_only", "popart"], default=None,
                   help="Select raw rewards (none), frozen property calibration only (property_only), or calibration plus PopArt (popart).")
    p.add_argument("--value-normalization-profile", choices=["popart_v1"], default=None,
                   help="Select the versioned value normalization recipe.")
    p.add_argument("--gradient-clipping", choices=["none", "clipping"], default=None,
                   help="Adaptive gradient clipping initialized from the separate 100-candidate pilot; none disables it.")
    p.add_argument("--load-reward-calibration", help="Load a compatible frozen reward calibration JSON.")
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "run":
        argv = argv[1:]
    args = p.parse_args(argv)
    if not args.out and not args.validate_config:
        p.error("--out is required unless --validate-config is used")
    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Predictor-owned processes must be reaped on exceptions and Ctrl+C as well
    # as normal completion, including errors raised while constructing the env.
    with ExitStack() as resources:
        # Scheduler/kill SIGTERM does not ordinarily unwind Python finally blocks.
        # Preserve an embedding application's custom handler, but make the CLI's
        # default termination release worker process groups before it exits.
        if (threading.current_thread() is threading.main_thread()
                and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL):
            resources.callback(signal.signal, signal.SIGTERM, signal.SIG_DFL)
            signal.signal(signal.SIGTERM, _terminate_experiment)
        from .utils.candidate_budget import EfficiencyLimitReached
        from .utils.rollout_errors import ConstructionRecoveryFailed
        try:
            _run_experiment(resources)
        except EfficiencyLimitReached as exc:
            print(f"[HPO] INFEASIBLE_EFFICIENCY: {exc}", flush=True)
        except ConstructionRecoveryFailed as exc:
            print(f"[DQN] INFEASIBLE_CONSTRUCTION_RECOVERY: {exc}", flush=True)
            # Keep the original exception active while recorders close so HPO
            # records a terminal sampling failure, never an infrastructure retry.
            raise


def _terminate_experiment(signum, _frame) -> None:
    raise SystemExit(128 + signum)


def _close_predictor(predictor) -> None:
    close = getattr(predictor, "close", None)
    if callable(close):
        try:
            close()
        except Exception as exc:
            print(f"[WARN] predictor.close() failed: {type(exc).__name__}: {exc}")


def _validate_exploration_resume(saved, config):
    """Reject an incompatible controller before restoring any learner/oracle state."""
    from .exploration import ExplorationController
    state = saved.get("exploration_state")
    if ("exploration_adaptive" in saved
            and saved["exploration_adaptive"] is not config.get("exploration_adaptive", True)):
        raise ValueError("Exploration configuration changed: checkpoint exploration_adaptive differs")
    if not config.get("exploration_adaptive", True):
        if state is not None:
            raise ValueError("Exploration configuration changed: legacy resume cannot contain adaptive controller state")
        if saved.get("type") == "dqn" and saved.get("eps") is None:
            raise ValueError("Legacy DQN resume requires saved epsilon")
        if saved.get("type") == "pg" and any(saved.get(key) is None for key in ("entropy_coef_eff", "visit_counts")):
            raise ValueError("Legacy PG resume requires entropy coefficient and visit counts")
        return
    if state is None:
        raise ValueError("Exact resume requires exploration controller state")
    controller = ExplorationController(config.get("exploration_target", 0.7), True,
                                       recovery=saved.get("type") == "dqn")
    controller.load_state_dict(state)


def _run_experiment(resources: ExitStack) -> None:
    t_start = time.perf_counter()
    phases = PhaseTimer()
    args = parse_args()

    if args.only_generate and args.resume_training:
        raise SystemExit("--only-generate and --resume-training are mutually exclusive.")

    raw_cfg = load_yaml_config(args.config)
    override_keys = (
        "method", "eval_seed", "train_seed", "gen_seed", "dqn_loss", "train_budget",
        "dqn_augment_permutations", "dqn_target_mode", "max_gen_attempts",
        "train_count_duplicates", "train_max_duplicate_attempts",
        "value_normalization", "value_normalization_profile", "gradient_clipping",
        "parallel_jobs",
    )
    run_configs = resolve_run_configs(raw_cfg, {key: getattr(args, key) for key in override_keys})
    if args.validate_config:
        if run_configs.is_sweep:
            report = {"run_count": len(run_configs.runs), "parallel_jobs": run_configs.parallel_jobs,
                      "runs": [{"index": index, "config": run.config, "sources": run.sources}
                               for index, run in enumerate(run_configs.runs, 1)]}
        else:
            resolved = run_configs.runs[0]
            report = {"config": resolved.config, "sources": resolved.sources}
        print(json.dumps(report, indent=2))
        return
    if run_configs.is_sweep:
        from .seed_sweep import run_seed_sweep
        code = run_seed_sweep(args, run_configs)
        if code:
            raise SystemExit(code)
        return
    resolved = run_configs.runs[0]
    cfg = resolved.config
    train_count_duplicates = cfg["train_count_duplicates"]
    train_max_duplicate_attempts = cfg["train_max_duplicate_attempts"]
    TrainingBudget(count_duplicates=train_count_duplicates,
                   max_duplicate_attempts=train_max_duplicate_attempts)
    method = cfg["method"]
    model_normalization = {key: cfg[key] for key in ("value_normalization", "value_normalization_profile")}
    learner_source = Path(
        (args.load_qnet if method == "dqn" else args.load_policy) or Path(args.out) / "checkpoint.pt"
    )
    pilot_source = Path(args.out) / CALIBRATION_STATE
    resume_pilot = bool(args.resume_training and not learner_source.exists()
                        and pilot_source.is_file()
                        and not args.load_qnet and not args.load_policy)
    resume_learner = args.resume_training and not resume_pilot
    if method == "dqn" and not args.only_generate and not resume_learner and cfg["dqn_warmup_eps"] < 1:
        raise ValueError("Fresh DQN training requires dqn_warmup_eps >= 1 to fit the state scaler")
    if resume_pilot and args.load_reward_calibration:
        raise ValueError("A resumed pilot must continue its original calibration observations")
    hpo_recorder = None
    hpo_generation_resume = None
    if cfg["hpo_resume_generation"] and (not cfg["hpo_recording"] or cfg["hpo_phase"] != "generation" or not args.only_generate):
        raise ValueError("hpo_resume_generation requires an HPO --only-generate job")
    if cfg["hpo_recording"]:
        if cfg["hpo_target_unique"] is None:
            raise ValueError("hpo_recording requires hpo_target_unique")
        if cfg["hpo_phase"] == "train":
            if args.only_generate or not args.skip_generation or train_count_duplicates:
                raise ValueError("HPO train jobs require --skip-generation and train_count_duplicates=false")
            if cfg.get("train_budget") != cfg["hpo_target_unique"]:
                raise ValueError("HPO train_budget must equal hpo_target_unique")
        elif not args.only_generate or args.skip_generation:
            raise ValueError("HPO generation jobs require --only-generate")
        from .utils.candidate_records import CandidateRecorder
        hpo_resume = None
        if args.resume_training:
            source = pilot_source if resume_pilot else learner_source
            if not os.path.exists(source):
                raise ValueError("HPO resume requires the original synchronized checkpoint")
            saved_hpo = torch.load(source, map_location="cpu", weights_only=False)
            if not isinstance(saved_hpo, dict) or any(saved_hpo.get(key) is None for key in ("hpo_state", "rng_state", "predictor_ledger")):
                raise ValueError("HPO resume requires checkpoint accounting, RNG and predictor ledger; weights-only restart is refused")
            hpo_resume = saved_hpo["hpo_state"]
        if cfg["hpo_resume_generation"]:
            source = os.path.join(args.out, "generation_checkpoint.pt")
            if not os.path.exists(source):
                raise ValueError("Generation resume requires generation_checkpoint.pt")
            hpo_generation_resume = torch.load(source, map_location="cpu", weights_only=False)
            if not isinstance(hpo_generation_resume, dict) or hpo_generation_resume.get("type") != "hpo_generation" or any(hpo_generation_resume.get(key) is None for key in ("hpo_state", "rng_state", "predictor_ledger", "generation_contract")):
                raise ValueError("Generation checkpoint lacks synchronized accounting, RNG, predictor or sampling identity")
            if cfg["exploration_adaptive"] and hpo_generation_resume.get("exploration_state") is None:
                raise ValueError("Adaptive generation checkpoint lacks exploration controller state")
            hpo_resume = hpo_generation_resume["hpo_state"]
        hpo_recorder = CandidateRecorder(args.out, cfg["hpo_target_unique"], cfg["hpo_ratio_limit"], cfg["hpo_phase"], resume_state=hpo_resume)
        resources.callback(hpo_recorder.close)
    eval_seed, train_seed, gen_seed = (cfg[key] for key in ("eval_seed", "train_seed", "gen_seed"))
    # Determinism must not depend on whether the same seed came from YAML or CLI.
    set_global_seed(train_seed, deterministic=True)
    os.makedirs(args.out, exist_ok=True)
    # Generation-only invocations must leave the training export untouched.
    training_samples = None if args.only_generate else TrainingSampleWriter(
        os.path.join(args.out, "training_samples.csv"), append=args.resume_training,
    )
    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    phase = "generate" if args.only_generate else "resume" if args.resume_training else "train"
    input_files = [path for path in (args.load_qnet, args.load_policy, args.load_scaler,
                                     args.load_value_net, args.load_reward_calibration) if path]
    if args.only_generate or args.resume_training:
        for name in ("qnet.pt", "policy.pt", "value_net.pt", "std_scaler.bin", "checkpoint.pt",
                     CALIBRATION_ARTIFACT, CALIBRATION_STATE):
            path = Path(args.out) / name
            if path.is_file():
                input_files.append(str(path))
    manifest_path = write_run_manifest(
        args.out, cfg, config_path=args.config, argv=sys.argv,
        seeds={"eval": eval_seed, "train": train_seed, "gen": gen_seed},
        phase=phase, input_files=input_files,
        runtime_args={**vars(args), "resolved_device": str(device)},
        config_sources=resolved.sources, repo_dir=Path(__file__).resolve().parents[2],
    )
    run_config = {**cfg, "config_file": args.config, "config_schema_version": 1}
    with open(os.path.join(args.out, "run_config.json"), "w") as f:
        json.dump(run_config, f, indent=2)
    with open(os.path.join(args.out, "config_sources.json"), "w") as f:
        json.dump(resolved.sources, f, indent=2)
    print(f"[INFO] device={device}, method={method}, eval_seed={eval_seed}, "
          f"train_seed={train_seed}, gen_seed={gen_seed}")

    with phases("setup"):
        # Wrapped before build_env so the reward_fn / mg_reward_fn closures call
        # through the timer: those are the only place a training reward is
        # produced, so this single wrap accounts for every predictor call in
        # every phase. The proxy delegates unknown attributes to the real
        # predictor, so result-cache checkpointing and `predict_raw` still work.
        with isolated_rng(eval_seed):
            inner_predictor = build_predictor(cfg, seed=eval_seed)
        predictor = PredictorTimer(
            inner_predictor, t0=t_start, eval_seed=eval_seed,
            episode_log_path=os.path.join(
                args.out, "generation_episode_timing.csv" if args.only_generate else "episode_timing.csv"
            ),
            append=args.resume_training or bool(cfg["hpo_resume_generation"]),
        )
        resources.callback(_close_predictor, predictor)
        source_identity = getattr(predictor, "source_identity", None)
        if callable(source_identity):
            # This invocation's resolved protocol complements the declarations
            # captured before loading resources; prior invocations stay intact.
            with (manifest_path.parent / "source_identity.json").open("w") as stream:
                json.dump(source_identity(), stream, indent=2, allow_nan=False)

        # Build the env + reward_fn + constraint filter (shared with baselines).
        env, env_type, flat_cfg = build_env(cfg, predictor)
        with isolated_rng(eval_seed):
            run_contract = execution_contract(cfg, predictor, manifest_path, device)

    if hpo_recorder is not None:
        env.hpo_recorder = hpo_recorder
        from .registry import charge_check_enabled, charge_use_pauling
        if charge_check_enabled(cfg):
            from .constraints.charge import charge_neutral
            hpo_recorder.constraint_check = lambda episode: charge_neutral(
                episode.prediction_record.get("formula") or episode.formula,
                use_pauling=charge_use_pauling(cfg),
            )

    warmup_eps = int(cfg["dqn_warmup_eps"])
    train_total = (warmup_eps + int(cfg["dqn_num_train_eps"]) if method == "dqn"
                   else cfg["train_budget"] or cfg["pg_num_iters"] * cfg["pg_batch_eps"])
    gradient_calibration_episodes = None
    with phases("calibration"):
        calibration_enabled = getattr(predictor, "reward_calibration_enabled", False)
        if calibration_enabled or cfg["gradient_clipping"] == "clipping":
            gradient_calibration_episodes = prepare_reward_calibration(
                env=env, predictor=predictor, out=args.out, contract=run_contract,
                total_budget=train_total, attempt_limit=train_max_duplicate_attempts,
                only_generate=args.only_generate, resume_learner=resume_learner,
                resume_pilot=resume_pilot, load_path=args.load_reward_calibration,
                gradient_clipping=cfg["gradient_clipping"],
            )
            if calibration_enabled:
                calibration = predictor.reward_calibration_state_dict()
                run_contract["evaluation"]["reward_calibration"] = calibration["content_hash"]
        elif args.load_reward_calibration or resume_pilot:
            raise ValueError("The configured predictor has no reward calibration")
    env.evaluation_contract = run_contract["evaluation"]
    with (manifest_path.parent / "execution_contract.json").open("w") as stream:
        json.dump(run_contract, stream, indent=2, allow_nan=False)

    if hpo_recorder is not None:
        if cfg["hpo_phase"] == "generation":
            from .utils.provenance import sha256_file
            weight_name = "qnet.pt" if method == "dqn" else "policy.pt"
            weight_path = (args.load_qnet if method == "dqn" else args.load_policy) or os.path.join(args.out, weight_name)
            scaler_path_hpo = args.load_scaler or os.path.join(args.out, "std_scaler.bin")
            frozen_artifacts = {weight_name: sha256_file(weight_path),
                                "std_scaler.bin": sha256_file(scaler_path_hpo)}
            if "reward_calibration" in run_contract["evaluation"]:
                path = args.load_reward_calibration or Path(args.out) / CALIBRATION_ARTIFACT
                frozen_artifacts[CALIBRATION_ARTIFACT] = sha256_file(path)
            env.hpo_generation_contract = {
                "execution": run_contract,
                "sampling": generation_sampling_contract(cfg),
                "frozen_artifacts": frozen_artifacts,
            }
            env.hpo_generation_resume = hpo_generation_resume
    step_dim = env.max_steps
    action_values = value_alphabet(env)

    # Labels retain identity; values use numeric or categorical features.
    elem_feats_scaled, _elem_scaler = _precompute_elem_features(
        env.species_set, env.state_featurizer, env=env
    )
    elem_dim = int(elem_feats_scaled.shape[1])
    frac_dim = action_values.feature_dim

    print(f"[INFO] step_dim={step_dim}, label_dim={elem_dim}, frac_dim={frac_dim}")

    metrics = RunMetrics()

    ckpt_path = os.path.join(args.out, "checkpoint.pt")
    checkpoint_cfg = {"path": ckpt_path, "freq": args.save_checkpoint_freq,
                      "execution_contract": run_contract}
    if method != "dqn":
        checkpoint_cfg.update(total_budget=cfg.get("train_budget") or cfg["pg_num_iters"] * cfg["pg_batch_eps"],
                              total_iterations=cfg["pg_num_iters"])

    # Shared exploration semantics; training and generation keep separate state.
    exploration_target = float(cfg.get("exploration_target", 0.7))
    gen_exploration_target = float(cfg.get("gen_exploration_target", 0.7))
    exploration_adaptive = cfg["exploration_adaptive"]

    # Warn-and-ignore: augmentation only makes sense for off-policy DQN.
    _aug_K_request = cfg["dqn_augment_permutations"]
    if method != "dqn" and int(_aug_K_request) > 0:
        print(
            f"[WARN] dqn_augment_permutations={_aug_K_request} is ignored for "
            f"method={method!r}: PG/A2C are on-policy and permuted trajectories "
            "break the log-prob attribution.",
            flush=True,
        )

    # ------------------------------------------------------------------
    # DQN path — classical online DQN
    # ------------------------------------------------------------------
    if method == "dqn":
        scaler_path = args.load_scaler or os.path.join(args.out, "std_scaler.bin")
        qnet_path   = args.load_qnet   or os.path.join(args.out, "qnet.pt")

        if args.only_generate:
            if not os.path.exists(scaler_path):
                raise SystemExit(f"--only-generate requires {scaler_path} (use --load-scaler to override)")
            if not os.path.exists(qnet_path):
                raise SystemExit(f"--only-generate requires {qnet_path} (use --load-qnet to override)")
            scaler = joblib.load(scaler_path)
            validate_scaler(scaler, env, scaler_path)
            state_dim = int(getattr(scaler, "n_features_in_", scaler.mean_.shape[0]))
            _hidden = int(cfg["dqn_hidden_dim"])
            qnet = QRegressor(
                state_dim=state_dim, step_dim=step_dim,
                elem_dim=elem_dim, frac_dim=frac_dim, hidden_dim=_hidden,
                **model_normalization,
            ).to(device)
            _raw = load_artifact(qnet_path, env, device=device, scaler=scaler)
            qnet.load_state_dict(_raw["qnet_state"])
            env.exploration_seen_keys = list(_raw.get("exploration_seen_keys", ()))
            print(f"[INFO] Loaded qnet from {qnet_path}", flush=True)
        else:
            # Resolve hyperparameters early so resume + fresh paths share them.
            _hidden       = int(cfg["dqn_hidden_dim"])
            _lr_dqn       = float(cfg["dqn_lr"])
            _buf_size     = int(cfg["dqn_buffer_size"])
            _n_train_eps  = train_total - warmup_eps

            resume_state = None
            if resume_learner:
                if not os.path.exists(scaler_path):
                    raise SystemExit(
                        f"--resume-training (dqn) requires {scaler_path} (use --load-scaler to override)"
                    )
                scaler = joblib.load(scaler_path)
                validate_scaler(scaler, env, scaler_path)
                state_dim_loaded = int(getattr(scaler, "n_features_in_", scaler.mean_.shape[0]))
                print(f"[INFO] Loaded scaler from {scaler_path}", flush=True)

                qnet = QRegressor(
                    state_dim=state_dim_loaded, step_dim=step_dim,
                    elem_dim=elem_dim, frac_dim=frac_dim, hidden_dim=_hidden,
                    **model_normalization,
                ).to(device)
                target_net = (copy.deepcopy(qnet).eval()
                              if cfg["dqn_target_mode"] == "bootstrap" else None)
                optimizer = torch.optim.Adam(qnet.parameters(), lr=_lr_dqn)
                buffer: collections.deque = collections.deque(maxlen=_buf_size)

                _resume_src = args.load_qnet if args.load_qnet else ckpt_path
                _mid = None
                if os.path.exists(_resume_src):
                    _raw_ckpt = load_artifact(_resume_src, env, device=device, checkpoint=True, scaler=scaler)
                    if (
                        isinstance(_raw_ckpt, dict)
                        and _raw_ckpt.get("type") == "dqn"
                        and "buffer" in _raw_ckpt
                    ):
                        _mid = _raw_ckpt
                    else:
                        _type_str = _raw_ckpt.get("type") if isinstance(_raw_ckpt, dict) else type(_raw_ckpt).__name__
                        print(
                            f"[WARN] {_resume_src} is not a valid DQN mid-checkpoint "
                            f"(type={_type_str!r}); falling back to qnet.pt",
                            flush=True,
                        )
                elif args.load_qnet:
                    raise SystemExit(f"--load-qnet path not found: {args.load_qnet}")

                if _mid is not None:
                    require_execution_contract(_mid.get("execution_contract"), run_contract)
                    _validate_exploration_resume(_mid, cfg)
                    if _mid.get("rng_state") is None or _mid.get("predictor_ledger") is None:
                        raise ValueError("Exact resume requires RNG state and predictor ledger")
                    from .utils.generation_resume import restore_predictor_state
                    restore_predictor_state(predictor, _mid)
                    qnet.load_state_dict(_mid["qnet_state"])
                    if target_net is not None:
                        target_net.load_state_dict(_mid["target_net_state"])
                    optimizer.load_state_dict(_mid["opt_state"])
                    for _row in _mid["buffer"]:
                        buffer.append(_row)
                    # Old checkpoints used "buffer_size"; new use "dqn_buffer_size". Read both.
                    _saved_size = int(_mid.get("dqn_buffer_size", _mid.get("buffer_size", _buf_size)))
                    if _saved_size != _buf_size:
                        print(
                            f"[WARN] dqn_buffer_size changed: saved={_saved_size}, "
                            f"current={_buf_size}; kept loaded rows under new maxlen.",
                            flush=True,
                        )
                    start_ep = int(_mid["episodes_completed"])
                    print(
                        f"[INFO] DQN resume from {_resume_src}: ep={start_ep}, "
                        f"buffer_rows={len(buffer)}, "
                        f"prediction_cache_rows={sum(len(value) for value in _mid.get('predictor_caches', {}).values())}",
                        flush=True,
                    )
                else:
                    if not os.path.exists(qnet_path):
                        raise SystemExit(
                            f"--resume-training (dqn) requires checkpoint.pt or {qnet_path} "
                            "(use --load-qnet to override)"
                        )
                    _raw_q = load_artifact(qnet_path, env, device=device, scaler=scaler)
                    qnet.load_state_dict(
                        _raw_q["qnet_state"]
                    )
                    if target_net is not None:
                        target_net.load_state_dict(qnet.state_dict())
                    start_ep = 0
                    print(
                        f"[WARN] DQN resume: no mid-checkpoint; loaded {qnet_path} "
                        "(weights only) — buffer/controller/episode counter reset.",
                        flush=True,
                    )

                resume_state = {
                    "exact_resume": _mid is not None,
                    "scaler": scaler,
                    "qnet": qnet,
                    "target_net": target_net,
                    "optimizer": optimizer,
                    "gradient_clipping_state": _mid.get("gradient_clipping_state") if _mid else None,
                    "buffer": buffer,
                    "start_ep": start_ep,
                    "exploration_state": _mid.get("exploration_state") if _mid else None,
                    "eps": _mid.get("eps") if _mid else None,
                    "rng_state": _mid.get("rng_state") if _mid else None,
                    "training_episodes_completed": (
                        _mid.get("training_episodes_completed", start_ep) if _mid else start_ep
                    ),
                    "training_budget_state": _mid.get("training_budget_state") if _mid else None,
                    "training_sample_session_id": _mid.get("training_sample_session_id") if _mid else None,
                    "training_budget_history_complete": (
                        _mid.get("training_budget_history_complete", "training_budget_state" in _mid)
                        if _mid else False
                    ),
                }

            # Save the scaler beside the first synchronized training checkpoint.
            if checkpoint_cfg is not None:
                checkpoint_cfg["scaler_path"] = os.path.join(args.out, "std_scaler.bin")

            _dqn_loss = cfg["dqn_loss"]
            _aug_K = cfg["dqn_augment_permutations"]
            _t_train_start = time.perf_counter() - t_start
            with phases("train"):
                qnet, scaler, train_rows = train_dqn_online(
                    env=env,
                    elem_feats_scaled=elem_feats_scaled,
                    action_values=action_values,
                    device=device,
                    n_warmup_eps=warmup_eps,
                    dqn_num_train_eps=_n_train_eps,
                    dqn_buffer_size=_buf_size,
                    batch_size=int(cfg["dqn_batch_size"]),
                    dqn_grad_steps_per_ep=int(cfg["dqn_grad_steps_per_ep"]),
                    dqn_target_update_freq=int(cfg["dqn_target_update_freq"]),
                    exploration_target=exploration_target,
                    exploration_adaptive=exploration_adaptive,
                    dqn_eps_min=cfg.get("dqn_eps_min", 0.05),
                    dqn_eps_anneal_eps=cfg.get("dqn_eps_anneal_eps", 10000),
                    gamma=float(cfg["gamma"]),
                    hidden_dim=_hidden,
                    lr=_lr_dqn,
                    loss_name=_dqn_loss,
                    checkpoint_cfg=checkpoint_cfg,
                    resume_state=resume_state,
                    augment_permutations=_aug_K,
                    timer=predictor,
                    training_samples=training_samples,
                    train_count_duplicates=train_count_duplicates,
                    train_max_duplicate_attempts=train_max_duplicate_attempts,
                    dqn_target_mode=cfg["dqn_target_mode"],
                    gradient_clipping=cfg["gradient_clipping"],
                    gradient_calibration_episodes=gradient_calibration_episodes,
                    **model_normalization,
                )
            # DQN's warmup runs inside train_dqn_online, so split it back out of
            # "train" using the warmup_end mark. Without this, phases_s["warmup"]
            # would be absent for DQN and present for PG — and the comparison
            # that matters is precisely that DQN warmup pays real predictor calls
            # while PG warmup does not.
            _wm = next((m for m in predictor.marks if m["phase"] == "warmup_end"), None)
            if _wm is not None:
                _warm_s = round(max(0.0, _wm["t_wall"] - _t_train_start), 4)
                phases.totals["warmup"] = _warm_s
                phases.totals["train"] = round(phases.totals["train"] - _warm_s, 4)

            for r in train_rows:
                metrics.log(**r)
            save_weights(os.path.join(args.out, "qnet.pt"), qnet, env, "qnet", scaler=scaler)
            joblib.dump(scaler, os.path.join(args.out, "std_scaler.bin"))

        if not args.skip_generation:
            predictor.set_phase("generate")
            set_global_seed(gen_seed, deterministic=True)
            _num_gen_eps = int(cfg["num_gen_eps"])
            _max_attempts = cfg["max_gen_attempts"]
            from rl_matdesign.registry import charge_check_enabled, charge_use_pauling
            with phases("generate"):
                gen_rows = generate_candidates(
                    env=env, predictor=predictor, scaler=scaler, device=device,
                    qnet=qnet,
                    elem_feats_scaled=elem_feats_scaled,
                    action_values=action_values,
                    num_gen_eps=_num_gen_eps,
                    gen_exploration_target=gen_exploration_target,
                    exploration_adaptive=exploration_adaptive,
                    gen_temperature=cfg.get("gen_temperature", 1.0),
                    gen_top_frac=cfg.get("gen_top_frac", 0.0),
                    gen_epsilon=cfg.get("gen_epsilon", 0.0),
                    k=float(cfg["k"]),
                    max_attempts=_max_attempts,
                    charge_filter=charge_check_enabled(cfg),
                    charge_use_pauling=charge_use_pauling(cfg),
                )
            for r in gen_rows:
                metrics.log(phase="generate", **r)

    # ------------------------------------------------------------------
    # PG paths (REINFORCE / A2C)
    # ------------------------------------------------------------------
    else:
        pg_warmup            = int(cfg["pg_warmup_eps"])
        pg_num_iters         = int(cfg["pg_num_iters"])
        pg_batch_eps         = int(cfg["pg_batch_eps"])
        lr_actor             = float(cfg["pg_lr_actor"])
        lr_critic            = float(cfg["pg_lr_critic"])
        gamma                   = float(cfg["gamma"])

        scaler_path  = args.load_scaler    or os.path.join(args.out, "std_scaler.bin")
        policy_path  = args.load_policy    or os.path.join(args.out, "policy.pt")
        vnet_path    = args.load_value_net or os.path.join(args.out, "value_net.pt")
        ckpt_path_pg = os.path.join(args.out, "checkpoint.pt")

        if args.only_generate:
            if not os.path.exists(scaler_path):
                raise SystemExit(f"--only-generate requires {scaler_path} (use --load-scaler to override)")
            if not os.path.exists(policy_path):
                raise SystemExit(f"--only-generate requires {policy_path} (use --load-policy to override)")
            scaler = joblib.load(scaler_path)
            validate_scaler(scaler, env, scaler_path)
            state_dim_loaded = int(getattr(scaler, "n_features_in_", scaler.mean_.shape[0]))
            policy = PolicyNet(
                state_dim=state_dim_loaded, step_dim=step_dim,
                elem_dim=elem_dim, frac_dim=frac_dim,
            ).to(device)
            _raw = load_artifact(policy_path, env, device=device, scaler=scaler)
            policy.load_state_dict(_raw["policy_state"])
            env.exploration_seen_keys = list(_raw.get("exploration_seen_keys", ()))
            print(f"[INFO] Loaded policy from {policy_path}", flush=True)
            value_net = None

        elif resume_learner:
            if not os.path.exists(scaler_path):
                raise SystemExit(f"--resume-training requires {scaler_path} (use --load-scaler to override)")
            scaler = joblib.load(scaler_path)
            validate_scaler(scaler, env, scaler_path)
            print(f"[INFO] Loaded scaler from {scaler_path}", flush=True)
            state_dim_loaded = int(getattr(scaler, "n_features_in_", scaler.mean_.shape[0]))
            policy = PolicyNet(
                state_dim=state_dim_loaded, step_dim=step_dim,
                elem_dim=elem_dim, frac_dim=frac_dim,
            ).to(device)
            value_net = (ValueNet(state_dim=state_dim_loaded, step_dim=step_dim,
                                  **model_normalization).to(device) if method == "a2c" else None)

            # Prefer mid-training checkpoint.pt; fall back to policy.pt.
            _mid_ckpt = None
            _resume_src = args.load_policy if args.load_policy else ckpt_path_pg
            if os.path.exists(_resume_src):
                _raw = load_artifact(_resume_src, env, device=device, checkpoint=True, scaler=scaler)
                if isinstance(_raw, dict) and _raw.get("type") == "pg":
                    _mid_ckpt = _raw
                    require_execution_contract(_raw.get("execution_contract"), run_contract)
                    _validate_exploration_resume(_raw, cfg)
                    if _raw.get("rng_state") is None or _raw.get("predictor_ledger") is None:
                        raise ValueError("Exact resume requires RNG state and predictor ledger")
                    from .utils.generation_resume import restore_predictor_state
                    restore_predictor_state(predictor, _raw)
                    policy.load_state_dict(_raw["policy_state"])
                    if value_net is not None:
                        value_net.load_state_dict(_raw["value_net_state"])
                    print(f"[INFO] Resuming from mid-training checkpoint ({_raw['episodes_completed']} eps) → {_resume_src}", flush=True)
                else:
                    _type_str = _raw.get("type") if isinstance(_raw, dict) else "raw"
                    print(f"[WARN] {_resume_src} type={_type_str!r}, expected 'pg'; falling back to policy.pt", flush=True)
            elif args.load_policy:
                raise SystemExit(f"--load-policy path not found: {args.load_policy}")

            if _mid_ckpt is None:
                if not os.path.exists(policy_path):
                    raise SystemExit(f"--resume-training requires {policy_path} (use --load-policy to override)")
                policy.load_state_dict(load_artifact(policy_path, env, device=device, scaler=scaler)["policy_state"])
                print(f"[INFO] Loaded policy from {policy_path}", flush=True)
                if value_net is not None:
                    if not os.path.exists(vnet_path):
                        raise SystemExit(f"--resume-training (a2c) requires {vnet_path} (use --load-value-net to override)")
                    value_net.load_state_dict(load_artifact(vnet_path, env, device=device, scaler=scaler)["value_net_state"])
                    print(f"[INFO] Loaded value_net from {vnet_path}", flush=True)

            # Build checkpoint_cfg with resume data so train_pg restores the optimizer and exploration controller.
            checkpoint_cfg = {
                "path": ckpt_path_pg,
                "freq": args.save_checkpoint_freq,
                "start_episode": _mid_ckpt["episodes_completed"] if _mid_ckpt else 0,
                "opt_actor_state": _mid_ckpt.get("opt_actor_state") if _mid_ckpt else None,
                "gradient_clipping_state": _mid_ckpt.get("gradient_clipping_state") if _mid_ckpt else None,
                "opt_critic_state": _mid_ckpt.get("opt_critic_state") if _mid_ckpt else None,
                "exploration_state": _mid_ckpt.get("exploration_state") if _mid_ckpt else None,
                "entropy_coef_eff": _mid_ckpt.get("entropy_coef_eff") if _mid_ckpt else None,
                "visit_counts": _mid_ckpt.get("visit_counts") if _mid_ckpt else None,
                "training_budget_state": _mid_ckpt.get("training_budget_state") if _mid_ckpt else None,
                "training_sample_session_id": _mid_ckpt.get("training_sample_session_id") if _mid_ckpt else None,
                "training_budget_history_complete": (
                    _mid_ckpt.get("training_budget_history_complete", "training_budget_state" in _mid_ckpt)
                    if _mid_ckpt else False
                ),
                "start_iteration": _mid_ckpt.get("iteration", 0) if _mid_ckpt else 0,
                "is_resume": _mid_ckpt is not None,
                "rng_state": _mid_ckpt.get("rng_state") if _mid_ckpt else None,
                "execution_contract": run_contract,
                "total_budget": cfg.get("train_budget") or cfg["pg_num_iters"] * cfg["pg_batch_eps"],
                "total_iterations": cfg["pg_num_iters"],
            }

        else:
            # PG warmup costs ZERO predictor calls — _fit_scaler_from_warmup
            # neutralises env.reward_fn while it rolls out. DQN warmup, by
            # contrast, pays full price for every episode. The mark records that
            # asymmetry rather than hiding it.
            with phases("warmup"):
                scaler = _fit_scaler_from_warmup(env, pg_warmup)
            predictor.mark("warmup_end")
            joblib.dump(scaler, os.path.join(args.out, "std_scaler.bin"))
            state_dim = int(scaler.n_features_in_)
            print(f"[INFO] state_dim={state_dim} (from warmup scaler)")
            policy = PolicyNet(
                state_dim=state_dim, step_dim=step_dim,
                elem_dim=elem_dim, frac_dim=frac_dim,
            ).to(device)
            value_net = (ValueNet(state_dim=state_dim, step_dim=step_dim,
                                  **model_normalization).to(device) if method == "a2c" else None)

        if not args.only_generate:
            with phases("train"):
                train_rows = train_pg(
                    policy=policy,
                    value_net=value_net,
                    env=env,
                    scaler=scaler,
                    elem_feats_scaled=elem_feats_scaled,
                    action_values=action_values,
                    device=device,
                    num_iters=pg_num_iters,
                    batch_eps=pg_batch_eps,
                    gamma=gamma,
                    lr_actor=lr_actor,
                    lr_critic=lr_critic,
                    exploration_target=exploration_target,
                    exploration_adaptive=exploration_adaptive,
                    pg_entropy_coef=cfg.get("pg_entropy_coef", 0.01),
                    pg_entropy_min=cfg.get("pg_entropy_min", 0.3),
                    pg_repeat_penalty_coef=cfg.get("pg_repeat_penalty_coef", 0.0),
                    pg_repeat_penalty_shape=cfg.get("pg_repeat_penalty_shape", "log"),
                    rl_method=method,
                    gradient_clipping=cfg["gradient_clipping"],
                    gradient_calibration_episodes=gradient_calibration_episodes,
                    checkpoint_cfg=checkpoint_cfg,
                    timer=predictor,
                    training_samples=training_samples,
                    train_count_duplicates=train_count_duplicates,
                    train_max_duplicate_attempts=train_max_duplicate_attempts,
                )
            for r in train_rows:
                metrics.log(**r)
            save_weights(os.path.join(args.out, "policy.pt"), policy, env, "policy", scaler=scaler)
            if value_net is not None:
                save_weights(os.path.join(args.out, "value_net.pt"), value_net, env, "value_net", scaler=scaler)

        if not args.skip_generation:
            predictor.set_phase("generate")
            set_global_seed(gen_seed, deterministic=True)
            _num_gen_eps = int(cfg["num_gen_eps"])
            _max_attempts = cfg["max_gen_attempts"]
            from rl_matdesign.registry import charge_check_enabled, charge_use_pauling
            with phases("generate"):
                gen_rows = generate_candidates(
                    env=env, predictor=predictor, scaler=scaler, device=device,
                    policy=policy,
                    elem_feats_scaled=elem_feats_scaled,
                    action_values=action_values,
                    num_gen_eps=_num_gen_eps,
                    gen_exploration_target=gen_exploration_target,
                    exploration_adaptive=exploration_adaptive,
                    gen_temperature=cfg.get("gen_temperature", 1.0),
                    gen_top_frac=cfg.get("gen_top_frac", 0.0),
                    gen_epsilon=cfg.get("gen_epsilon", 0.0),
                    k=float(cfg["k"]),
                    max_attempts=_max_attempts,
                    charge_filter=charge_check_enabled(cfg),
                    charge_use_pauling=charge_use_pauling(cfg),
                )
            for r in gen_rows:
                metrics.log(phase="generate", **r)

    # ------------------------------------------------------------------
    # Write outputs
    # ------------------------------------------------------------------
    # Generating from a saved model must not erase its training evidence.
    _log_name = "generation_log.csv" if args.only_generate else "training_log.csv"
    _log_path = os.path.join(args.out, _log_name)
    _log_mode = "a" if args.resume_training else "w"
    metrics.to_csv(_log_path, mode=_log_mode)
    print(f"[INFO] Training log {'appended to' if _log_mode == 'a' else 'written to'} {_log_path}", flush=True)

    metrics.to_generated_csv(os.path.join(args.out, "generated.csv"))

    top10     = metrics.top_k("dp_mean", k=10, phase="generate")
    diversity = metrics.diversity(phase="generate")
    pareto    = metrics.pareto_front(phase="generate")
    if top10:
        print(f"\n[SUMMARY] diversity={diversity} | top-10 mean dp_mean="
              f"{float(np.mean([float(r['dp_mean']) for r in top10])):.4f}")
    print(f"[SUMMARY] Pareto front size: {len(pareto)} candidates")

    # ------------------------------------------------------------------
    # Cost accounting — the file the method-comparison figures are built from.
    # Small and text-only, so it can be copied off a GPU box on its own.
    # ------------------------------------------------------------------
    predictor.mark("run_end")
    _total_s = time.perf_counter() - t_start
    _pred = predictor.summary()
    timing = {
        "method": method,
        # mc is a DQN ablation, not a fourth method — record it alongside the
        # method so the comparison can label the arm DQN(bootstrap) / DQN(mc).
        "dqn_target_mode": (
            cfg["dqn_target_mode"]
            if method == "dqn" else None
        ),
        "config": args.config,
        "device": str(device),
        "seeds": {"eval": eval_seed, "train": train_seed, "gen": gen_seed},
        "resumed": bool(args.resume_training),
        "phases_s": dict(phases.totals),
        "total_s": round(_total_s, 4),
        "predictor": _pred,
        # Everything that is NOT the reward model: rollouts, featurization,
        # gradient steps. This is the number that separates DQN's replay updates
        # from A2C's single batch update once predictor cost is factored out.
        "overhead_s": round(_total_s - _pred["invocation_predict_s"], 4),
        "marks": predictor.marks,
    }
    timing_name = "generation_timing.json" if args.only_generate else "timing.json"
    with open(os.path.join(args.out, timing_name), "w") as f:
        json.dump(timing, f, indent=2)
    hit_rate = "unavailable" if _pred["cache_hit_rate"] is None else f"{_pred['cache_hit_rate']:.3f}"
    print(f"[TIMING] total={_total_s:.1f}s | predictor={_pred['t_predict_s']:.1f}s "
          f"({_pred['n_calls']} calls, {_pred['n_unique']} unique, "
          f"hit_rate={hit_rate}) | "
          f"overhead={timing['overhead_s']:.1f}s")
    print(f"[INFO] Results saved to {args.out}")

if __name__ == "__main__":
    main()
