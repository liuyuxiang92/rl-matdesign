"""Checkpoint compatibility includes the oracle and learning protocol."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import csv
import re


def numerical_runtime_contract(runtime: dict) -> dict:
    """Freeze numerical dependencies/settings, excluding invocation-only state.

    All installed distribution versions are conservatively compared: changing an
    unrelated tool also requires a new run. This is evidence compatibility, not a
    claim that package versions alone lock external native libraries or plugins.
    """
    packages = {}
    for name, version in runtime.get("packages", {}).items():
        canonical = re.sub(r"[-_.]+", "-", name).lower()
        if canonical in packages and packages[canonical] != version:
            raise ValueError(f"Conflicting installed distribution versions for {canonical}")
        packages[canonical] = version
    torch_state = {key: value for key, value in runtime.get("torch", {}).items()
                   if key != "cuda_initialized"}
    driver = runtime.get("nvidia_smi", {})
    if driver.get("status") == "available":
        columns = [value.strip() for value in driver["columns"].split(",")]
        devices = []
        for values in csv.reader(driver.get("output", "").splitlines()):
            if not values:
                continue
            if len(values) != len(columns):
                raise ValueError("Malformed NVIDIA driver evidence")
            fields = dict(zip(columns, (value.strip() for value in values)))
            devices.append({key: fields[key] for key in ("index", "name", "driver_version")})
        driver = {"status": "available", "devices": devices,
                  "truncated": bool(driver.get("truncated", False))}
    else:
        driver = {"status": driver.get("status", "unknown")}
    value = {"schema_version": 1, "python": runtime.get("python"),
             "platform": runtime.get("platform"), "machine": runtime.get("machine"),
             "packages": packages, "torch": torch_state, "driver": driver,
             "determinism_environment": runtime.get("determinism_environment", {})}
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def execution_contract(config, predictor, manifest_path, device) -> dict:
    from ..config_schema import PARAMETERS
    from .provenance import sha256_file
    import numpy as np
    import torch

    manifest = json.loads(Path(manifest_path).read_text())
    # The input config and explicitly loaded RL artifacts are invocation
    # evidence, not physical model assets. Their contents legitimately differ
    # when switching methods or loading a checkpoint.
    assets = [item for item in manifest["input_files"]
              if item["field"] not in {"config_path", "explicit_input"}]
    source = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for path in sorted(source.rglob("*.py")):
        digest.update(str(path.relative_to(source)).encode())
        digest.update(bytes.fromhex(sha256_file(path)))
    describe = getattr(predictor, "oracle_identity", None)
    source_identity = getattr(predictor, "source_identity", None)
    scientific = {key: value for key, value in config.items()
                  if (key not in PARAMETERS and key != "generation_selection") or key in {"eval_seed", "k"}}
    evaluation = {"schema_version": 1, "source_sha256": digest.hexdigest(),
                  "configuration": scientific, "assets": assets,
                  "adapter_identity": describe() if callable(describe) else None,
                  "sources": source_identity() if callable(source_identity) else None,
                  "numerical_runtime": numerical_runtime_contract(manifest.get("runtime", {})),
                  "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                              "torch": torch.__version__, "device": str(device),
                              "platform": platform.platform(),
                              "cuda_devices": [torch.cuda.get_device_name(i)
                                  for i in range(torch.cuda.device_count())]}}
    active_prefix = "dqn_" if config["method"] == "dqn" else "pg_"
    adjustable_budgets = {"dqn_num_train_eps", "pg_num_iters"}
    learning = {key: value for key, value in config.items()
                if key in {"method", "gamma", "train_seed", "train_count_duplicates", "train_max_duplicate_attempts",
                           "value_normalization", "value_normalization_profile", "gradient_clipping",
                           "exploration_target", "exploration_adaptive"}
                or (key.startswith(active_prefix) and key not in adjustable_budgets)}
    # Global learning controls need explicit ownership here: adding a parameter
    # to PARAMETERS alone would otherwise remove it from scientific identity
    # without including it in the active algorithm's learning identity.
    from ..exploration import exploration_profile
    learning["exploration_adaptive"] = config.get("exploration_adaptive", True)
    if learning["exploration_adaptive"]:
        learning["exploration_target"] = config.get("exploration_target", 0.7)
        learning["exploration_profile"] = exploration_profile()
    else:
        learning.pop("exploration_target", None)
        learning["exploration_profile"] = {"name": "legacy_pre_step3", "version": 1}
        # Direct callers may provide unresolved configs. Freeze the effective
        # defaults as well as explicitly authored legacy controls.
        names = (("dqn_eps_min", "dqn_eps_anneal_eps") if config["method"] == "dqn"
                 else ("pg_entropy_coef", "pg_entropy_min", "pg_repeat_penalty_coef", "pg_repeat_penalty_shape"))
        learning.update({key: config.get(key, PARAMETERS[key].default) for key in names})
    learning["gradient_clipping"] = config.get("gradient_clipping", "none")
    if learning["gradient_clipping"] == "clipping":
        from ..gradient_clipping import gradient_clipping_profile
        learning["gradient_clipping_profile"] = gradient_clipping_profile()
    # Saving limits DQN candidate prefetch waves. Changing this frequency
    # changes when the policy is updated relative to subsequent sampling.
    learning["checkpoint_frequency"] = manifest.get("runtime_args", {}).get("save_checkpoint_freq", 0)
    if config.get("value_normalization") in ("property_only", "popart"):
        learning["reward_calibration_accounting"] = "outside_training_budget"
    return json.loads(json.dumps({"evaluation": evaluation, "learning": learning}, sort_keys=True))


def generation_sampling_contract(config) -> dict:
    """Freeze the selected sampler and its active settings."""
    from ..exploration import exploration_profile
    if not config.get("exploration_adaptive", True):
        from ..config_schema import resolve_config, selected_generation_parameter
        resolved = resolve_config(config).config
        return {
            "sampler": "legacy_pre_step3", "exploration_adaptive": False,
            "parameter": selected_generation_parameter(resolved),
            **{key: resolved[key] for key in ("gen_temperature", "gen_epsilon", "gen_top_frac", "gen_seed", "num_gen_eps")},
        }
    return {
        "sampler": "entropy_target",
        "gen_exploration_target": config.get("gen_exploration_target", 0.7),
        "exploration_adaptive": config.get("exploration_adaptive", True),
        "exploration_profile": exploration_profile(),
        "gen_seed": config["gen_seed"],
        "num_gen_eps": config["num_gen_eps"],
    }


def contracts_equal(actual, expected) -> bool:
    """Compare serialized contracts exactly, without bool/int coercion or NaN."""
    try:
        return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(
            expected, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return False


def _contract_difference_paths(actual, expected, *, limit: int = 8) -> list[str]:
    """Identify incompatible fields without exposing recorded values."""
    paths = []

    def visit(left, right, path):
        if len(paths) >= limit or contracts_equal(left, right):
            return
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(set(left) | set(right), key=str):
                child = f"{path}.{key}" if path else str(key)
                if key not in left or key not in right:
                    paths.append(child)
                else:
                    visit(left[key], right[key], child)
                if len(paths) >= limit:
                    break
        elif isinstance(left, list) and isinstance(right, list):
            for index in range(max(len(left), len(right))):
                child = f"{path}[{index}]"
                if index >= len(left) or index >= len(right):
                    paths.append(child)
                else:
                    visit(left[index], right[index], child)
                if len(paths) >= limit:
                    break
        else:
            paths.append(path or "<root>")

    visit(actual, expected, "")
    return paths


def require_execution_contract(actual, expected) -> None:
    from .source_compatibility import execution_contracts_equal
    if not execution_contracts_equal(actual, expected):
        changed = ", ".join(_contract_difference_paths(actual, expected))
        raise ValueError("Checkpoint oracle, runtime or training protocol differs "
                         f"(first differing fields: {changed}). Exact resume requires "
                         "the same code, model/template bytes, conditions, seeds and learning settings; "
                         "use the archived version or start a new run.")
