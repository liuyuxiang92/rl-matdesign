# Trace: oxyhydroxide-catalyst-gen

### EARS — Session Start (2026-08-11 10:33)
<!-- concepts: genetic-algorithm, bayesian-optimization -->
- Task: Explain in detail how the GA and BO baselines work in scripts/baselines/run_ga.py and run_bo.py.
- Why: User wants to learn the benchmark baseline methods used for comparison against the RL approaches.

### EARS — Progress (2026-06-30 10:09)
<!-- concepts: a2c, config-management -->
Nothing new beyond the entry below — flipping `method: a2c` in the three copied configs (mechanical edits).

## 2026-06-30 — A2C oxides configs for PGN comparison

### EARS — Progress (2026-06-30 09:58)
<!-- concepts: reinforcement-learning, a2c, config-management -->
Creating `oxides_{sinter,calcine,sinter_calcine}_a2c.yaml` so A2C results can be compared against the reproduced PGN (stack-RNN) sinter/calcine/combined runs in deep-rl-inorganic/PGN. Discovery: the existing dqn-default oxides configs are ALREADY dual-method — their `pg_*` block was tuned to match the PGN reference (`pg_num_iters: 500` == `n_iterations`, `pg_batch_eps: 15` == `n_policy`, `pg_lr_actor: 0.001` == `lr`). So A2C was already runnable via `--method a2c`; the new files just flip the default to a2c and document the PGN mapping for convenience. Note PGN's reward is normalized `weight*norm(T)+(1-weight)*charge_EN` while our config uses raw `-T` with charge/EN as hard constraint filters — both minimize T, so generated sinter/calcine temperatures are the comparison metric.

## 2026-05-28 — QRegressor hidden_dim mismatch (reproducibility root cause)

### EARS — Progress (2026-05-28 12:06)
<!-- concepts: reinforcement-learning, dqn, reproducibility -->
Found root cause of classical-dqn vs general-framework output divergence: `QRegressor` default `hidden_dim` is 256 in `feat/classical-dqn` but 128 in `general-framework`. `train_dqn_online` never received `hidden_dim` from the YAML, so it always built a smaller network. Different parameter count → different PyTorch random weight initialization with same seed → different Q-values from episode 1 → completely different training trajectories. Fix: add `dqn_hidden_dim: 256` to `ooh_dqn.yaml` and pass it through `run_experiment.py` → `train_dqn_online`.

## 2026-05-28 — greedy argmax fallback + DQN algorithm audit

### EARS — Progress (2026-05-28 10:26)
<!-- concepts: reinforcement-learning, dqn, reproducibility -->
Full audit of DQN execution path between `feat/classical-dqn` and `general-framework`. Root cause of `_choose_action_dqn` / `choose_action` raising `ValueError`: the "greedy" fallback listed in every docstring was never implemented. This crashed DQN training whenever the greedy branch of ε-greedy was selected (which happens ~6% of episodes by ep=1000 with eps_anneal_eps=15000). Fixed on both branches: replace `raise ValueError` with `argmax(Q)` (DQN) and `argmax(logits)` (PG generation).

Key insight: generation is unaffected — CLI default `--gen-temperature 1.0` fires the Boltzmann branch before reaching the fallback. The argmax fallback only matters for DQN training rollouts (called with no gen args).

Audit confirmed all other aspects match: seeding order, element features, buffer fill, training loop, epsilon schedule, gradient steps, target net copy, generation seeding, generation RNG order, and CSV sort order (ascending dp_mean_minus_std ≡ descending reward since reward = -dp_mean_minus_std).

## 2026-05-28 — general-framework DQN algorithm bug fix

### EARS — Progress (2026-05-28 09:45)
<!-- concepts: reinforcement-learning, dqn, reproducibility -->
Found a critical bug in `general-framework`'s classical DQN implementation (`src/rl_matdesign/training.py:train_dqn_online`).

**Root cause**: `choose_action()` had no pure greedy/argmax fallback — it raised `ValueError` if all three strategies (epsilon, temperature, top_frac) were zero. The training loop worked around this by passing `gen_temperature=1.0`, which accidentally triggered **Boltzmann sampling** during ε-greedy training rollouts instead of pure greedy argmax. This made the greedy branch of DQN training stochastic, breaking reproducibility vs `feat/classical-dqn`.

**Fix (two-part)**:
1. `choose_action()`: replaced the `raise ValueError` fallback with `return allowed_actions[int(torch.argmax(q).item())]` — pure greedy argmax when no strategy is specified.
2. `train_dqn_online()` training loop: removed `gen_temperature=1.0` argument so the greedy branch now correctly does argmax.

**Architecture clarification from user**: `general-framework` should have NO `run_ABCDEOOH_experiment.py` — only `run_experiment.py` is the intended interface. The DQN/PG algorithms live in `src/rl_matdesign/training.py` and must match `feat/classical-dqn`'s inline implementations exactly (only difference: general-framework works for any system, classical-dqn is OOH-specific). Earlier mistakenly overwrote `run_ABCDEOOH_experiment.py` from classical-dqn — reverted.

## 2026-05-27 — general-framework vs classical-dqn reproducibility audit

### EARS — Progress (2026-05-27 14:15)
<!-- concepts: reproducibility, reinforcement-learning, ooh-catalyst -->
Audited all divergences between `general-framework` and `feat/classical-dqn` that break reproducibility when running the same seeds. Found and fixed 9 bugs across 5 files:

**Training bugs (affect which structures are generated):**
1. `ooh.yaml` `objective: mean_minus_kstd` → `mean_plus_kstd` — std sign was flipped vs classical-dqn's `-(mean-std)`
2. `ooh.yaml` `pg_num_iters: 1000`/`num_gen_eps: 2000` → `50`/`50` — YAML values silently override CLI since run_experiment.py has no those flags
3. `run_experiment.py:285-287` probe episode burned 5 RNG draws before warmup — removed probe, infer state_dim from scaler after warmup
4. `dp_predictor.py:450` `hash()` (PYTHONHASHSEED-randomized) → `hashlib.md5` for stable composition seed
5. `constraint_filter: null` → `ooh_phase` + `target_phases: [any]` — classical-dqn uses PhaseActionFilter even with `--target-phase any`

**Generation bugs (affect CSV output values):**
6. `generate_candidates` applied objective twice to reward; fixed to use `env.path[-1].reward` directly
7. No shared cache between training and generation; fixed via internal cache in `OOHCatalystPredictor.predict_raw()`
8. Double DeepMD call per episode (env.step + generate_candidates); fixed via same cache
9. Missing `primary_ok`/`primary_label` columns; added via `predictor.check_phase()` hook

Key architectural decision: added `predict_raw()` and `check_phase()` to `OOHCatalystPredictor` to expose raw overpotential values and phase labels, keeping the generic `PropertyPredictor.predict()` interface intact for other systems.

### EARS — Stuck (2026-05-27 14:17)
<!-- concepts: reproducibility, reinforcement-learning, ooh-catalyst -->
Not stuck — applying a large multi-file patch (9 bugs across 5 files) sequentially. run_experiment.py requires 4 edits because the changes are in separate non-adjacent sections: imports, build_constraint_filter function, env creation block, and the fresh-PG state_dim block. Each edit is a distinct logical fix; no thrashing.

## 2026-05-27 — environment-gpu.yml fix + editable install

### EARS — Progress (2026-05-27 14:05)
<!-- concepts: python-packaging, conda, pytorch-cuda -->
Fixed `environment-gpu.yml` for HPC clusters. Two root causes of the conda solve failure:
1. `pytorch::pytorch` (pytorch channel) requires MKL BLAS — conflicts with `blas=*=openblas` pin.
2. HPC cluster provides CUDA system-wide; conda `pytorch-cuda=12.1` needs `libcublas`/`cuda-cudart` as conda packages, which don't exist on this cluster.
Fix: remove pytorch from conda section entirely, remove `pytorch` channel, install via pip wheel (`torch --index-url https://download.pytorch.org/whl/cu124`). Cluster CUDA confirmed 12.4. Same pattern applied on both branches alongside the editable install (`-e .`) migration.

## 2026-05-26 — general-framework seeding fix

### EARS — Session Start (2026-05-26 15:35)
<!-- concepts: reinforcement-learning, structure-generation, reproducibility -->
- Task: Wire `--seed` through `build_predictor` → predictors → `substitute_sites` → `_sqs_config` so both `random` and `sqs` structure modes are reproducible
- Why: `rng_seed` was accepted by `HEAPropertyPredictor`/`PerovskitePropertyPredictor` but never passed from `build_predictor`; SQS mode also ignored the `rng` entirely

### EARS — Progress (2026-05-26 15:40)
<!-- concepts: structure-generation, reproducibility, sqsgenerator -->
Wiring `--seed` through the structure generation stack. Two gaps found:
1. `substitute_sites()` passed `rng` to `_random_configs` but dropped it for `_sqs_config` — fixed by deriving `sqs_seed = int(rng.integers(0, 2**31))` and passing to `_sqs_config`
2. `_sqs_config` had no seed param — added `rng_seed`, sets `np.random.seed(rng_seed)` as numpy fallback, then tries `sqsgenerator.run_sqs_iterations(..., random_seed=rng_seed)` with `TypeError` fallback for older sqsgenerator versions that don't accept it
3. `build_predictor()` never forwarded `rng_seed` to HEA/perovskite predictors — fixing next by adding `seed` param and wiring to call site in `run_experiment.py`

### EARS — Stuck (2026-05-26 16:20)
<!-- concepts: reproducibility, seeding, argparse -->
Not stuck — renaming --seed to --dp-seed and aligning seeding behaviour to match feat/classical-dqn exactly. Multiple edits to run_experiment.py are intentional: (1) rename argparse flag, (2) update main() seed references and startup call, (3) remove pre-training set_global_seed calls, (4) remaining generation seed fixes.

### EARS — Stuck (2026-05-26 16:07)
<!-- concepts: reproducibility, seeding -->
Not stuck — aligning seeding behaviour across 3 files in one session. Multiple edits to run_experiment.py are intentional: (1) add `import random`, (2) fix startup seed, (3) fix DQN gen seed, (4) fix PG gen seed.

### EARS — Progress (2026-05-26 16:06)
<!-- concepts: reproducibility, seeding, general-framework -->
Aligning `--seed`/`--train-seed`/`--gen-seed` in general-framework to match `--dp-seed`/`--train-seed`/`--gen-seed` behaviour in feat/classical-dqn. Three gaps identified and fixed:
1. `seeding.py`: added `deterministic=False` param to `set_global_seed` — enables cudnn.deterministic + use_deterministic_algorithms when `--train-seed` is explicitly set
2. `run_experiment.py` startup: was `set_global_seed(args.seed)`, changed to `set_global_seed(train_seed, deterministic=(args.train_seed is not None))` — matches classical-dqn which seeds with `train_seed or dp_seed` at startup
3. `run_experiment.py` generation: was `set_global_seed(gen_seed)` (reseeds torch), changed to `np.random.seed + random.seed` only — matches classical-dqn which only reseeds numpy+python random before generation

### EARS — Stuck (2026-05-26 15:54)
<!-- concepts: structure-generation, refactoring -->
Not stuck — removing SQS mode across 5 files in one session. Multiple edits to structure.py are intentional: (1) docstring, (2) function signature, (3) body, (4) drop _sqs_config. Remaining: hea.py, perovskite.py, run_experiment.py, configs.

### EARS — Progress (2026-05-26 15:54)
<!-- concepts: structure-generation, reproducibility -->
User decided to remove SQS mode entirely and keep only random structure generation. Removes sqsgenerator dependency and all seeding complexity around it. Removing from: structure.py (drop `_sqs_config`, `sqs_iterations` param, SQS branch), hea.py + perovskite.py (drop `structure_mode` param, hardcode `mode="random"`), run_experiment.py (drop `structure_mode` from build_predictor calls), configs (drop `structure_mode` key).

### EARS — Progress (2026-05-26 18:20)
<!-- concepts: resume-training, only-generate, skip-generation, general-framework -->
Porting Tier-1 features from classical-dqn to general-framework. Added: --only-generate, --resume-training, --skip-generation, --load-qnet/policy/scaler/value-net flags to run_experiment.py. Full branching logic for DQN (only-generate loads qnet, resume warns + fresh start) and PG (only-generate loads policy, resume loads checkpoint.pt or policy.pt, restores optimizer + visit_counts via checkpoint_cfg). training_log.csv appends when resuming. Also updated train_pg in training.py to restore visit_counts + optimizer states from checkpoint_cfg on resume. Still need: add mode param to RunMetrics.to_csv(), syntax check, commit.

### EARS — Stuck (2026-05-27 09:40)
<!-- concepts: deterministic-algorithms, cuda, general-framework -->
Not stuck — fixing runtime crash: `torch.use_deterministic_algorithms(True)` (triggered by --train-seed) causes DeepMD CUDA matmul to fail on CUDA >= 10.2. Fix: set CUBLAS_WORKSPACE_CONFIG=:4096:8 at startup, matching classical-dqn (line 24 of run_ABCDEOOH_experiment.py). One-line change to run_experiment.py.

### EARS — Stuck (2026-05-26 18:18)
<!-- concepts: resume-training, only-generate, skip-generation, general-framework -->
Not stuck — porting three Tier-1 features from classical-dqn to general-framework in sequence: (1) training.py: restore opt states + visit_counts in train_pg when checkpoint_cfg has resume data, (2) run_experiment.py: add --only-generate, --resume-training, --skip-generation, --load-* flags + full PG/DQN branching logic. Multiple edits to training.py are intentional sequential steps.

### EARS — Stuck (2026-05-26 18:05)
<!-- concepts: checkpoint-saving, general-framework -->
Not stuck — adding checkpoint support requires multiple sequential edits to training.py: (1) _save_checkpoint helper, (2) checkpoint_cfg param on train_dqn_online, (3) checkpoint saving inside DQN loop, (4) checkpoint_cfg param on train_pg, (5) checkpoint saving inside PG loop. Then run_experiment.py needs --save-checkpoint-freq arg and wiring. All planned, not thrashing.

### EARS — Progress (2026-05-26 18:05)
<!-- concepts: checkpoint-saving, general-framework, classical-dqn-parity -->
Porting `--save-checkpoint-freq` from `feat/classical-dqn` to general-framework. Discovered this flag was never ported: classical-dqn has `_save_checkpoint()` (atomic write via tmp+symlink), periodic saves in both `train_pg` (per-iter) and `train_dqn_online` (per-episode). Adding: (1) `_save_checkpoint` helper to `training.py`, (2) `checkpoint_cfg` param to both training functions, (3) `--save-checkpoint-freq` CLI arg to `run_experiment.py`. Training log (`training_log.csv`) was already correct in both branches — written once at end via `RunMetrics.to_csv()`. Also confirmed `feat/classical-dqn` was 3 commits ahead of remote; pushed it.

### EARS — Progress (2026-05-26 17:08)
<!-- concepts: pg-training, general-framework, classical-dqn-parity -->
Discovered that general-framework's `train_pg` was the old per-episode version, not the batch version from feat/classical-dqn. Classical-dqn uses `num_iters × batch_eps` (collect batch_eps episodes, one gradient step per batch). Ported the batch `train_pg` to `src/rl_matdesign/training.py`: added `_episode_pg_terms` helper, replaced `n_episodes` loop with `num_iters × batch_eps` outer loop. Updated `run_experiment.py` to read `pg_num_iters` and `pg_batch_eps` from YAML. Also removed `normalise_returns` (not in classical-dqn) and corrected gamma default to 0.9 (was 0.99). Now updating all YAML configs to replace `pg_train_eps` with `pg_num_iters` + `pg_batch_eps`.

### EARS — Stuck (2026-05-26 16:54)
<!-- concepts: general-framework, hidden-dim, pg-training -->
Not stuck — making multiple edits to run_experiment.py in one session. Removing `hidden_dim` from YAML/config (it's hardcoded at 128 in both classical-dqn branches, never a user flag). Also clarified batch PG vs per-episode PG: user confirmed general-framework should match feat/classical-dqn (per-episode), which it already does.

### EARS — Progress (2026-05-26 16:34)
<!-- concepts: ooh-catalyst, predictor-factory, general-framework -->
Adding OOH catalyst support to general-framework so experiments can run via run_experiment.py + YAML instead of the OOH-specific script. Three changes:
1. Created `src/rl_matdesign/predictors/ooh.py` — `OOHCatalystPredictor` wraps `abcde_ooh.dp_predictor.DeepMDOverpotentialPredictor`. Negates mean overpotential before `objective_from_mean_std` (same sign convention as HEA/perovskite predictors). Exposes `uncertainty` mode ("models"/"configs"/"total").
2. Updated `build_predictor()` in `run_experiment.py` — added `"ooh"` branch reading `base_poscar`, `dp_models`, `ads_height`, `ads_dz`, `geo_opt`, `uncertainty` from YAML cfg.
3. Created `configs/ooh.yaml` — 28-cation set (matching DEFAULT_CATION_SET from abcde_ooh), 16 fractions (0.05–0.80), `anion_formula: "O2H1"`, full DQN-online + PG hyperparameters.

### EARS — Stuck (2026-05-27 11:43)
<!-- concepts: python-packaging, sys.path, editable-install -->
Not stuck — removing `sys.path.insert(0, src/)` from 5 scripts in one session as part of migrating to `pip install -e .` + `pyproject.toml`. Multiple edits to `run_ABCDEOOH_experiment.py` are intentional sequential steps: (1) remove `_REPO_ROOT` + `sys.path.insert` block, (2) remove `# noqa: E402` comments on the imports that followed the hack. Not thrashing.

### EARS — Progress (2026-05-29 11:59)
<!-- concepts: DQN resume on general-framework, predictor cache wiring -->
- Now on general-framework branch (stashed classical-dqn changes). Extended `train_dqn_online` with a `resume_state` kwarg that bypasses warmup; checkpoint dict now includes buffer + buffer_size + dp_cache (sourced from `checkpoint_cfg["dp_cache"]`).
- Discovery: on general-framework the DP cache lives inside `predictor._cache` (OOH predictor) rather than as a free-standing dict. Wired via `getattr(predictor, "_cache", None)` so other predictors (HEA, perovskite, dummy) gracefully skip the cache snapshot.
- Wired run_experiment.py DQN branch to mirror PG resume pattern: load scaler, build qnet/target/optimizer/buffer, look for checkpoint.pt (type="dqn" with "buffer"), fall back to qnet.pt with reset.

### EARS — Progress (2026-05-29 14:13)
<!-- concepts: dead-code audit, subagent false positives, verification before deletion -->
- Audit pass on both branches. Subagent reports were unreliable — general-framework agent flagged 6 "dead" functions (`_make_loss_fn`, `objective_from_mean_std`, `choose_action`, `_rollout_random_episode`, `_episode_pg_terms`, `_comp_key`) and 1 "unused" module (`env_integer.py`) — only `_comp_key` (the top-level one in training.py:84) is actually unused. Verified each claim with grep before acting.
- Lesson: Explore-style subagents are good at locating code but not at proving non-existence of callers. Always re-verify their "dead code" claims directly.
- Concrete cleanup (in progress): general-framework removes `_comp_key` from training.py and dead YAML keys (`name`, `description`, `num_random_eps`, `dqn_epochs`, `structure_mode`). classical-dqn removes two unused imports (`Sequence`, `feature_calculators`).

### EARS — Progress (2026-05-29 14:26)
<!-- concepts: cross-branch debris, egg-info hygiene, gitignore -->
- On `feat/classical-dqn`, found `src/rl_matdesign/` (bytecode-only — no `.py` tracked on this branch) and `src/rl_matdesign.egg-info/` left behind from a prior `general-framework` checkout + `pip install -e .`. Both untracked. Deleted.
- Root cause: switching branches removes tracked `.py` files but `__pycache__/*.pyc` and `*.egg-info/` from `pip install -e .` persist as untracked debris and confuse `git status`.
- Added `*.egg-info/` to `.gitignore` to suppress future regeneration noise. Other dirs (`abcde_ooh/__pycache__`, `data/`, `rf_models/`, `models/sinter_calcine/`) are live or intentional.

### EARS — Progress (2026-05-29 16:30)
<!-- concepts: yaml-first refactor, flag standardization, back-compat aliases -->
- Context: Executing approved plan `feat/yaml-first-systems` — section F (flag-naming standardization) first.
- Goal: Add prefix to DQN-only (`dqn_*`) and PG-only (`pg_*`) YAML keys; keep old names as deprecated aliases.
- Status: Not stuck. Recent edits to `run_experiment.py` are sequential parts of the same plan step (alias map → load_config wiring → call-site rename). Continuing.

### EARS — Progress (2026-05-29 16:33)
<!-- concepts: yaml-first refactor, training.py kwarg rename, ε-anneal schedule -->
- Renaming `train_dqn_online` kwargs to prefixed forms: `buffer_size → dqn_buffer_size`, `num_train_eps → dqn_num_train_eps`, `grad_steps_per_ep → dqn_grad_steps_per_ep`, `target_update_freq → dqn_target_update_freq`, `eps_anneal_eps → dqn_eps_anneal_eps`, `eps_min → dqn_eps_min`.
- Note: the saved checkpoint dict key `"buffer_size"` at training.py:428 will be renamed to `"dqn_buffer_size"`. Need to also update the read path at run_experiment.py:415 with a fallback so old checkpoints still resume.
- Next: rename remaining call sites in training.py (lines 395, 400, 428), then PG signature, then run_experiment.py call sites, then YAML configs.

### EARS — Progress (2026-05-29 16:46)
<!-- concepts: registry dispatch, DPStructurePredictor, dp_eval extractor -->
- Task #16 (flag rename + back-compat aliases) DONE — smoke-tested: all 8 configs load with zero deprecation warnings; old keys still work with warning.
- Task #17 (predictor/constraint registry with FQN dispatch) DONE — `src/rl_matdesign/registry.py` written; `scripts/run_experiment.py` `build_predictor`/`build_constraint_filter` collapsed from ~120 LOC to thin 2-line wrappers. Smoke-tested: built-ins resolve; FQN dispatch works; unknown names give helpful errors listing built-ins.
- Now on Task #18: just wrote `src/rl_matdesign/utils/dp_eval.py` with shared helpers (`load_ase_calculators`, `eval_energy_ase`, `pick_scalar`). Next: write `predictors/dp_structure.py` (cfg-dict constructor), then collapse hea.py and perovskite.py to subclasses, then wire `output_index` through OOH `DPConfig`.
- Discovery: HEA and perovskite predict() bodies are byte-identical except `site_symbol` default. Confirmed by reading both. The "merge into one parameterized class" is genuinely a no-op for behavior.

### EARS — Progress (2026-05-29 16:50)
<!-- concepts: DPStructurePredictor merger, output_index plumbing, cache key invariance -->
- Multiple registry.py edits are intentional sequential steps of Task #18: (1) swap _make_hea/_make_perovskite to cfg-dict constructors, (2) add _make_dp_structure, (3) register "dp_structure" key, (4) thread output_index through OOH factory. All sequential, not thrashing.
- DPStructurePredictor written; HEA/perovskite collapsed to 5-line subclasses; OOH _eval_models_on_prepared_inputs now uses shared pick_scalar() helper.
- Decision: did NOT include output_index in OOH cache key — that would break on-disk dp_cache from existing checkpoints. Added docstring caveat instead. Acceptable trade-off since output_index changes are rare.
- Next: smoke-test registry resolves dp_structure / hea / perovskite cleanly, then move to Task #19 (env per-element bounds).

### EARS — Progress (2026-05-29 16:58)
<!-- concepts: env per-element bounds, total_units parameterization, latent bug -->
- Task #19 in progress: extended `CompositionEnv` with `element_bounds` dict + `episode_style="fixed_order_amount"` mode. Default behavior byte-identical when both are omitted (the "for_element_idx is None" branch of `_allowed_fraction_units_now` is the unchanged original).
- DISCOVERED LATENT BUG: `_format_fraction(units) -> f"{units/20:.2f}"` and `_fractions_to_units(fractions) -> int(round(val*20))` both hardcoded 20. Worked fine for OOH (total_units=20) but would silently produce wrong fractions for any env with total_units != 20 (e.g. Ti alloy needs total_units=100, step=1). Fixed by parameterizing both helpers with `total_units` and threading from self._total_units at all 3 call sites.
- Validation in __init__: element_bounds with element_then_amount → NotImplementedError; sum(min) <= total <= sum(max) check; per-element lo<=hi; unknown keys warned.
- step() now also validates per-element bounds AND that elem matches cation_set[counter] in fixed_order_amount mode.
- Next: smoke-test env (OOH default still works byte-for-byte; Ti-alloy-style config completes a valid episode), then move to Task #20 (phase_pattern).

### EARS — Progress (2026-05-29 17:08)
<!-- concepts: phase_pattern declarative filter, Tier-1 YAML example, scope choices -->
- Task #20 (declarative phase_pattern constraint) DONE. PhasePatternFilter supports: required (per-element bounds), forbidden, primary_sum, dopant_sum (with ALL_OTHERS sentinel), ratios. Multi-pattern OR-of-ANDs. Registered as "phase_pattern" in CONSTRAINTS.
- Scope choice: action filter is THOROUGH at terminal step only (steps_left==0) — at intermediate steps it passes actions through. Reasoning: intermediate-step soundness would require per-subset interval arithmetic (complex), and unmatched trajectories simply yield post-hoc-filtered terminals. Documented in module docstring. The user explicitly accepted that the OOH-style cross-element inequalities (Fe<=max(Ni,Co)) keep their dedicated Python filter.
- Smoke-tested all rule kinds + multi-pattern OR + terminal-step action filter. All pass.
- Task #21 in progress: wrote `configs/ti_alloy.yaml` for the user's 11-element Ti alloy case (45-90 Ti, 0-25 Al, …, 0-5 Ta; sum=100, step=1). Uses `predictor: dp_structure`, `episode_style: fixed_order_amount`, `total_units: 100`, `element_bounds`. Zero Python needed.
- Next: env-loading smoke test against the new ti_alloy.yaml (no DP eval — just confirm env constructs and produces valid actions), then Task #22 verification suite.

### EARS — Session End (2026-05-29 19:20)
<!-- concepts: yaml-first refactor, registry plug-in pattern, ff-merge to general-framework -->
- Accomplished: YAML-first refactor (`feat/yaml-first-systems` @ fc8a186) merged fast-forward into `general-framework`. Tagged `v2.0-yaml-first` locally. Confirmed OOH bit-for-bit parity with `v1.0-parity-with-classical` (user verified for both DQN and REINFORCE). Plan section A in progress.
- Next session: (1) push `general-framework` + both tags (`v1.0-parity-with-classical`, `v2.0-yaml-first`) to origin to finish Phase A; (2) Phase B delete `src/abcde_ooh/{featurization,model}.py` (zero-import dead code); (3) Phase C README "Custom material systems" section; (4) Phase D pytest suite under `tests/`; (5) Phase E real-DP-model Ti-alloy run.
- Open issues: branch rename `general-framework → main` deferred per plan G.2 (needs audit of main's 10 unique commits). `abcde_ooh/env.py` and `encoding.py` still imported by `summarize_replay_buffer.py` and `constraints/phase_sampler.py` — deeper unification deferred.

### EARS — Progress (2026-05-29 19:24)
<!-- concepts: README tier-based docs, flag-naming convention, registry surface reference -->
- Phase A DONE: pushed `general-framework` + tags `v1.0-parity-with-classical` and `v2.0-yaml-first` to origin.
- Phase B DONE (commit 1b3ac5f): removed `src/abcde_ooh/{featurization,model}.py` (zero imports). Smoke a2c run passed.
- Phase C in progress: 5 sequential edits to README.md — (1) added ti_alloy.yaml and ooh_dqn.yaml to configs table, (2) Quickstart prose `entropy_coef → pg_entropy_coef`, (3) REINFORCE YAML example renamed to prefixed names, (4) DQN YAML example renamed to prefixed names, (5) replaced 6-line "Adding a new material system" stub with ~150-line tier-based section (Tier 1/2/3, plug-in surface reference, per-element bounds, flag-naming + alias table). Not thrashing; this is one section rewrite split across 5 atomic edits.
- Next: verify README renders, commit Phase C, then Phase D (pytest), then Phase E (real Ti DP run).

### EARS — Progress (2026-05-29 19:34)
<!-- concepts: ti_alloy_user.yaml, multi-output DP indexing, GPU handoff -->
- Phase D DONE (commit 85798d8): 56 pytest tests, all green. CI-friendly (no DeepMD/ASE needed).
- Phase E adapted to GPU handoff: user has 5 DP models + POSCAR on a remote GPU machine, will run themselves. Wrote `configs/ti_alloy_user.yaml` as a fill-in-the-blanks template with REQUIRED USER EDITS section for base_poscar/site_symbol/dp_models paths.
- Decision: multi-output DP (4 properties per structure) handled via the `output_index` YAML key (default 0). User can pick any of {0,1,2,3} by editing the YAML. Alternative `output_aggregator: mean|max` documented inline. No code change needed — `pick_scalar` already supports both modes.
- Next: validate ti_alloy_user.yaml loads cleanly through `load_config`, smoke-run with `predictor: dummy` override to confirm env builds and rollouts work; then commit + push.

### EARS — Session Start (2026-06-01 11:08)
<!-- concepts: yaml-config-design, dp-predictor-knobs, framework-onboarding -->
- Task: Answer follow-up questions about the YAML-first framework — branch to use, YAML-vs-CLI split, ti_alloy.yaml vs ti_alloy_user.yaml, and the meaning of `energy_per_atom`.
- Why: User is preparing to launch the Ti-alloy GPU run and is internalizing the new config schema; clear answers reduce misconfiguration risk on the remote machine.

### EARS — Progress (2026-06-01 11:27)
<!-- concepts: deepmd-multitask-models, dp_structure-head-support, ti-alloy-gpu-handoff -->
- Discovery: User's Ti-alloy DP checkpoints are **multi-task** models with heads ['Omat24', 'property']. DeepMD's `DPCalculator(model=p)` asserts `head is not None` for multi-task checkpoints → AssertionError on first reward call during PG warmup.
- Root cause: `load_ase_calculators` in src/rl_matdesign/utils/dp_eval.py hard-coded `DPCalculator(model=p)` with no head argument. `DPStructurePredictor` had no cfg key for it either.
- Fix in progress: (1) added `head: Optional[str] = None` kwarg to `load_ase_calculators`, only passes through when set so single-task models still work. Next: wire `dp_head` config key through `DPStructurePredictor`, document in ti_alloy_user.yaml.
- Caveat to flag to user: `dp_structure` uses ASE `atoms.get_potential_energy()` → scalar energy only. Works with energy-style head (`Omat24`). The 4-property `property` head returns a vector and would need the DeepProperty path (the one OOH uses), NOT this fix. So `output_index` in ti_alloy_user.yaml is currently a no-op for `dp_structure` — only meaningful for the OOH-style predictor.

### EARS — Progress (2026-06-01 11:44)
<!-- concepts: dp_property-predictor, multi-head-DP-models, vector-output-reduction -->
- User confirmed Ti-alloy DP model: use the `property` head, which returns a 4-component vector per structure (not energy). The `dp_structure` ASE path can't read that — ASE only surfaces scalar potential energy.
- Building new `DPPropertyPredictor` (src/rl_matdesign/predictors/dp_property.py) that mirrors `dp_structure` but uses `deepmd.pt.infer.deep_eval.DeepProperty` (same backend the OOH overpotential predictor uses).
- Key design decisions: (1) `dp_head` defaults to "property" (vs `dp_structure`'s default of unset); (2) `output_index` / `output_aggregator` now do real work here (they were no-ops in `dp_structure`); (3) added `maximize: bool` cfg knob to flip optimization direction (default False = lower property is better, matches formation-energy convention); (4) derive `elem_to_type` from `dp.get_type_map()` rather than assuming periodic-table order like the OOH predictor does — more robust if the Ti checkpoint uses a custom type ordering.
- Next: register `dp_property` short name in registry.py, update ti_alloy_user.yaml to switch from `dp_structure` to `dp_property`, run pytest to ensure nothing else broke.

### EARS — Progress (2026-06-01 16:33)
<!-- concepts: multi-objective-rl, predictor-registry, deepmd-multi-task -->
Approved a multi-objective design via composite predictor (plan: `~/.claude/plans/harmonic-wiggling-storm.md`). Three design decisions worth capturing:
- **Cross-backend by construction.** `CompositePredictor` wraps N children, each resolved via the existing registry — so one objective can come from `dp_structure` (ASE/energy head) while another comes from `dp_property` (vector head). No new code path inside the inner predictors.
- **Per-property std stays in native units.** Reward = `Σ w_k · dir_k · v_k / scale_k` where `v_k = objective_from_mean_std(m_k, s_k, ...)` is folded *per child with the child's own std*, then weighted-summed. No joint `dp_std` is computed (mixing eV/atom with GPa is meaningless). Composite emits `obj_<name>_mean` / `obj_<name>_std` columns instead of `dp_std` / `dp_mean_minus_std` in `generated.csv`.
- **Deterministic child seeding without a new knob.** Composite seed → child seed = `composite_seed + child_index`. Order of `objectives:` in YAML fixes child indices, so `--dp-seed 321 --train-seed 123 --gen-seed 213` reproduces byte-for-byte. No per-child `seed:` YAML knob.
Started implementation: refactored `DPPropertyPredictor.predict()` to delegate to a new public `raw_mean_std(composition) -> (mean, std)` method (behavior-preserving). Next: same refactor on `DPStructurePredictor`, then write `predictors/composite.py`.

### EARS — Progress (2026-06-01 17:02)
<!-- concepts: multi-objective-rl, exploit-vs-explore, uncertainty-penalty -->
**Bug in composite predictor as shipped in `d7bb9aa`.** User asked what `objective: mean_minus_kstd` does given that `direction` is per-child, which led me to spot that the formula `reward += w * dir * objective_from_mean_std(m, s, ...) / scale` multiplies `dir` through BOTH the mean and std terms. For `mean_minus_kstd` that gives `dir*(m - k*s) = dir*m - dir*k*s`, so the std term **flips sign with direction** — exploit-min objectives accidentally become explore-min (std bonus instead of penalty). Maximize side stayed correct.
Convention from single predictors (`DPStructurePredictor.predict`, `DPPropertyPredictor.predict`): apply sign flip to mean BEFORE the objective fold — `objective_from_mean_std(sign * mean, std, ...)` — so `mean_minus_kstd` is always `sign*m - k*s` regardless of direction. Fixed composite to match: `v = objective_from_mean_std(d * m, s, ...)` then `reward += w * v / sc`.
Net algebra change only affects rows where `objective ∈ {mean_minus_kstd, mean_plus_kstd}` AND `direction: min` AND `std > 0`. `objective: mean` and `predict_raw` paths are bit-identical. One unit test (`test_weighted_sum_math_objective_mean_minus_kstd`) had locked in the wrong expected value — needs updating to `-1.675` (was `-1.575`).
Lesson worth remembering: when wrapping an `f(x, y)` that mixes sign-bearing terms, multiplying the wrapper's output by `dir` is NOT equivalent to passing `dir * x` into the wrapper. The std term has no opinion on direction.

### EARS — Progress (2026-06-01 17:23)
<!-- concepts: schema-design, multi-objective-rl -->
Following the std-sign discussion, user asked whether a composite-level `objective:` makes sense when `direction`/`weight`/`scale` are already per-child. Answer: no — moving it per-child unlocks mixed exploit/explore (e.g. exploit a well-validated energy head + explore an under-trained property head in the same run). `k` stays global as the single uncertainty knob; per-child `k` would over-parameterize and can be absorbed into `scale_k` when really needed. No backward-compat burden — composite predictor landed earlier today, no external consumers. Implementing now: drop `self.objective`, store per-child, raise on legacy top-level key with migration hint.

### EARS — Progress (2026-06-02 17:46)
<!-- concepts: plugin-architecture, documentation -->
Walkthrough session with user on the general-framework branch: explained the env layer (CompositionEnv fractional grid + sum-to-1; IntegerRatioEnv integer digits + repeats allowed), the predictor protocol (`predict(comp) -> (mean,std)` Protocol + registry FQN dispatch), and the constraint filter contract (`filter_actions` per-step pruning + "return original if empty" safety fallback). Two user-facing clarifications worth keeping: (1) `IntegerRatioEnv` has zero element-identity rules — "step N = O" is enforced by `LastStepElementFilter`, not by the env, and the filter is a *prospective action mask* (O is removed from the available choices pre-last-step), not a post-hoc reorder; (2) `SMACTChargeFilter` is anion-agnostic (any `[{symbol, charge, stoich}, …]`) and `n_components`-agnostic — only triggers at `steps_left == 0`. Saved a markdown summary to `general_framework_summary.md` at repo root for the user to convert to PDF (pandoc + weasyprint both present). PDF conversion step not yet executed.

### EARS — Progress (2026-06-03 10:56)
<!-- concepts: plugin-architecture, constraint-composition -->
User asked whether two constraint filters could be used together. Current framework has a single `env.phase_filter` slot + scalar `constraint_filter:` YAML key, so out of the box: only one. Implementing a `ChainConstraintFilter` (new `src/rl_matdesign/constraints/chain.py`) that takes a list of child filter configs, resolves each through the same `resolve_constraint` dispatcher (so built-in short names and FQN plug-ins both work, including nested chains), and applies them in list order. Each child must carry its own `constraint_filter:` key + kwargs in a self-contained sub-dict. Safety: tracks pre-chain input and returns it if any intermediate step or the final output is empty — defense-in-depth over each child's own "if empty return original" fallback, which protects against user filters that don't honor that convention. Ordering matters for performance only (cheap identity filters first, expensive SMACT-like screens second), not correctness. Registering as built-in short name `chain` so YAML can write `constraint_filter: chain`. Registry edit still pending after this trace nudge.

### EARS — Progress (2026-06-03 11:06)
<!-- concepts: testing, constraint-composition -->
Following the `ChainConstraintFilter` implementation + sinter/calcine config edits, added `tests/test_chain.py` with 11 focused tests covering: registry short-name dispatch, two-child composition over real `LastStepElementFilter` instances (verifies (O, nonzero-digit) survival at the final step), explicit ordering proof via stub children where the second observes the first's output, two safety-fallback paths (any child emptying the action list → return pre-chain input), and four input-validation errors (empty `filters`, missing `filters`, non-list `filters`, non-dict child, child missing `constraint_filter:` key). Final test rounds-trips both shipped oxide YAMLs through the registry and asserts the resolved child types are `[LastStepElementFilter, SMACTChargeFilter]` — gated with `importorskip("smact")` so it skips cleanly on machines without the SMACT package. Style mirrors `test_phase_pattern.py` (in-function imports, local `_oh` helper, direct `filter_actions` calls with kwargs matching the env contract). Construction-time stubs use `__new__` + manual `.children` assignment to bypass the registry round-trip and isolate the safety-fallback / ordering behaviors. Tests not yet executed.

## 2026-06-03 — Order-invariance contract + DQN trajectory-permutation augmentation

### EARS — Progress (2026-06-03 19:18)
<!-- concepts: reinforcement-learning, dqn, order-invariance, symmetry-augmentation -->
Plan approved (`~/.claude/plans/synchronous-petting-liskov.md`): pin the existing
order-invariance property of the framework via test + docs + DQN augmentation
knob + diagnostic script.

Discovery during planning: order-invariance is already structurally enforced —
state = `(Magpie features of partial Composition, step counter)`; `featurize_formula`
routes through `pymatgen.Composition` so element order is normalized away. No
correctness fix needed. The plan adds *guardrails* (test) and a *sample-efficiency*
knob (`dqn_augment_permutations: K` for DQN only — PG/A2C is on-policy so
trajectory permutation breaks the log-prob attribution).

Started Component 1: wrote `tests/test_order_invariance.py` covering featurizer
(fractional + integer), CompositionEnv state-features-match-when-multisets-match,
IntegerRatioEnv same, predictor contract via example + anti-pattern + real
SinterCalcineRF check. Test asserts `state_material_features` are equal across
permuted episodes at every step k where the partial multiset matches — NOT at
indices where they don't (e.g., step 1 of Fe-first vs Ni-first paths differs by
design).

Key design choice in the augmentation helper (Component 2): re-drive the env via
`env.step()` with a temporarily-swapped `env.reward_fn` rather than manually
rebuilding state features. Keeps featurization, constraint filtering, and
`allowed_actions` consistent with the production code path; only cost is the
predictor swap and a deepcopy/initialize of env state. Validity rules detect
`LastStepElementFilter.reserve_for_last=True` (including via `ChainConstraintFilter`)
and keep last position fixed; `fixed_order_amount` short-circuits.

Within-episode row deduplication added after walking through the duplicate-row
pattern at late steps (when last position is fixed, the terminal row is identical
across all permutations). Dedup is scoped to the current episode's augmentation
pass — cross-episode coincidences are legitimate independent observations and
bootstrapping needs them.

### EARS — Progress (2026-06-03 19:45)
<!-- concepts: reinforcement-learning, dqn, symmetry-augmentation -->
Components 1 + 3 done (invariance test green; CLAUDE.md "Order invariance"
section added). Augmentation helper (`_augment_episode_in_buffer` in
training.py) wired up: `_detect_last_position_pin` walks ChainConstraintFilter
children to find LastStepElementFilter.reserve_for_last and pins position N-1;
fingerprint-based dedup uses np.round(s_mat_raw, 6) + s_step + a_elem_idx +
a_comp_val + done; permutations are enumerated then random.shuffle()d and
top-K taken. Re-drive wraps env.reward_fn = lambda _f: original_R inside
try/finally so swap reverts even on exception. Threaded through CLI
(`--dqn-augment-permutations K`) + YAML (`dqn_augment_permutations: K`)
into `train_dqn_online(augment_permutations=K)`. Module-level
_AUG_WARNED_* flags rate-limit no-op / capping warnings to once per run.
Tolerance fix on test_order_invariance.py: assert_allclose with rtol=1e-10,
atol=1e-12 instead of bit-exact assert_array_equal — matminer aggregations
have benign FP round-off from operand reorder; the architectural invariance
is "equal up to FP precision" which is what we now assert.

### EARS — Progress (2026-06-04 11:29)
<!-- concepts: env-episode-style, yaml-config-hygiene -->
Consolidated three ti_alloy configs (`ti_alloy.yaml`, `ti_alloy_user.yaml`,
`ti_alloy_multi.yaml`) into a single `ti_alloy.yaml`. User clarified the
intended setup: 11 distinct cations over 11 steps, no duplicates, agent
chooses both element and fraction at each step — i.e. `episode_style:
element_then_amount` with `n_components: 11`, not `fixed_order_amount`.

Discovery / gap: `env.py:147-153` rejects `element_bounds` when
`episode_style == "element_then_amount"` ("element_bounds is currently
only supported with fixed_order_amount"). The user's original Ti-alloy
spec includes per-element ranges (45-90 Ti, 0-25 Al, ...), so switching
to element_then_amount drops those bounds. Documented as a known gap in
the new YAML header with two workarounds (fixed_order_amount, or extend
the action filter). No code change yet — flagged for follow-up only.

Deleted the redundant `ti_alloy_user.yaml` and `ti_alloy_multi.yaml`;
the multi-objective composite example can be revived later as a
separate file if needed (it was an orthogonal predictor demo, not
specific to Ti).

### EARS — Progress (2026-06-04 13:44)
<!-- concepts: hpo-driver, optuna-tpe, two-stage-hpo -->
Started implementing generic Optuna-based HPO driver (plan at
~/.claude/plans/synchronous-petting-liskov.md). Design lands on a
standalone `scripts/hpo.py` that consumes an HPO search-space YAML
(separate from the scenario config), spawns `run_experiment.py` as a
subprocess per (trial × seed), and computes top-K-mean of the reward
column in `generated.csv` as the Optuna objective. Two-stage protocol:
cheap screen at 25% of training budget × N trials, then full-budget
confirm of top-3 with more seeds.

Key design points landed during Plan-agent critique:
- Don't scale `num_gen_eps` in stage 1 — metric variance is ~1/√n_gen,
  so shrinking generation makes scores noisier without much cost saving.
- Decorrelate the three seeds (train=i, dp=i+10_000, gen=i+20_000)
  rather than passing the same int 3×.
- Subprocess (not in-process) because TF/PT/matminer global caches
  would leak across trials in one process.
- Optuna SQLite study → free resume across driver restarts.
- FAIL crashed trials (don't return -inf — would poison TPE surrogate).

Currently working on: `src/rl_matdesign/hpo/` helper module
(search_space.py, metric.py, runner.py) so the driver stays thin.

### EARS — Progress (2026-06-04 14:39)
<!-- concepts: hpo-analysis, optuna-visualization, matplotlib-backend -->
Extending scripts/hpo.py with auto-generated analysis artifacts. The
driver already picks rank-1 in final_report.md, but users asked for
"what mattered?" diagnostics. Adding `_write_analysis_outputs`:
- param_importances.csv (fANOVA via optuna.importance.get_param_importances)
- 4 PNGs via optuna.visualization.matplotlib (importance bar, opt
  history, parallel coord, slice plot)

Design choices:
- matplotlib backend over plotly: no kaleido dep, plt.savefig is
  enough. matplotlib already transitively in (matminer/pandas).
- All failures soft (try/except → log.warn). Analysis is decorative;
  HPO run must not die on a viz error.
- Skip when <2 completed trials (importance solver needs at least 2).
- `--no-plots` opt-out for headless/quick iterations.

Wired the analysis dir into final_report.md (lists each artifact +
one-line blurb) so users land there first and follow the breadcrumbs.

### EARS — Progress (2026-06-04 17:36)
<!-- concepts: yaml-syntax, hpo-config-templates -->
HPO driver shipped and user is exercising it on the OOH server. DQN
HPO run started working after the failure-surfacing patch (commit
3dabca6 — stderr.log per seed + console warnings). Root cause of the
original silent failures unclear since they self-resolved; suspect
relative-path resolution in CWD that was different between manual
rl-matdesign and the HPO subprocess but the user did not paste the
stderr we'd need to confirm.

A2C HPO run failed at YAML parse: `pg_repeat_penalty_shape:{...}` —
no space between the key's colon and the inline-mapping brace. YAML
requires whitespace there. Fixed in both ooh_a2c.yaml and
oxides_sinter_a2c.yaml (only A2C templates had it; DQN templates do
not use pg_repeat_penalty_shape). Lesson: when writing YAML inline
maps by hand, always validate them by loading once with yaml.safe_load
before committing.

### EARS — Progress (2026-06-05 11:34)
<!-- concepts: dqn-replay-buffer, docs-sync, checkpoint-format -->
Syncing stale docs/tooling to the refactored DQN. Key discovery: the DQN
path moved from an *offline MC-return* buffer saved as `random_dataset.npz`
(keys `s_mat/s_step/a_elem/a_comp/y`, one-hot actions, `y`=MC return) to a
*classical online TD* buffer — an in-memory `deque` of per-step transition
dicts (`a_elem_idx` int, `a_comp_val` float, per-step `reward` nonzero only at
terminal, plus `s_mat_next_raw`/`next_allowed_idx` for the bootstrap target).
The buffer now persists only inside `checkpoint.pt` under key `"buffer"`
(type=="dqn"), not as an npz. Rewrote `summarize_replay_buffer.py` to read the
checkpoint, split episodes on `done=True`, decode comp from cation_set in
`run_config.json`, and recompute via the generic `resolve_predictor` registry
(old `abcde_ooh.dp_predictor` DPConfig path is gone). Next: update CLAUDE.md
output-files table + design notes.

### EARS — Session Start (2026-06-08 11:15)
<!-- concepts: dqn-state-representation, finite-horizon-rl, magpie-featurization -->
- Task: Ongoing Q&A walkthrough of the RL framework internals; current question is why s_step (step-counter one-hot, dim n_components) is part of the network input given s_material already encodes the partial composition.
- Why: User is learning how the DQN/PG state-action representation works to understand/extend the framework.

### EARS — Progress (2026-06-10 14:32)
<!-- concepts: multi-sublattice-env, structure-substitution-builder, doped-sse-design -->
- Approved a large framework generalization (branch `feat/multi-sublattice-lips`, plan in ~/.claude/plans/vivid-jingling-lynx.md): doped Li6PS6 SSE scenario.
- Key insight driving the design: existing env = "one composition group sums to 1"; LiPS = "N sublattice groups each sum to 1". So we make the *composition group* the primitive and a scenario = ordered sequence of N groups (N=1 = today, backward compatible). LiPS = P-site group + S-site group; Li-site is *derived* (charge neutrality) in the predictor recipe, not an env group.
- Layering rule established: agent picks it → constraint (env layer); computed from picks → recipe (predictor layer). Br=1.7−Cl and Li-vacancy are derived.
- Just implemented Layer-1 builder in utils/structure.py: `build_substituted_structure(base, ops, n_configs, rng)` with `SublatticeOp{sites(symbol|index-region), put{species:count}, remove}` — multi-sublattice substitution + atom deletion (vacancies) via count-diff vs POSCAR. `substitute_sites` kept as a one-op RSS wrapper (resolves all site selections against ORIGINAL symbols so ops never interfere). Also lifted `relax_structure` (LBFGS+UnitCellFilter+DPCalculator, default model DPA-3.1-3M.pt, user-defined head, optional mask_indices) out of OOH into a shared util.
- Next: local unit test of builder counts+deletion; then prior_groups constraint kwarg, MultiGroupEnv, structure_pipeline predictor. LiPS recipe/constraint/config blocked on chemistry inputs (charge-neutrality Δcharge formula, metal→O coupling + oxide stoich, O grid, property-model heads, weights, POSCAR S indexing).

### EARS — Progress (2026-06-10 15:13)
<!-- concepts: charge-neutrality-solve, oxide-stoichiometry, site-region-selection -->
Tasks 1-3 done + committed (7759bbe). Walked the LiPS chemistry with the user; key decisions:
- **Charge neutrality is a SOLVE, not a SMACT screen.** SMACT = boolean gate over DB oxidation states (env constraint); LiPS = deterministic solve for the Li vacancy using FIXED user-defined valences (recipe). Vacancies always absorb the imbalance, so nothing is ever rejected → no constraint needed for charge. Recipe will take a user `valences:` table and do a generic charge-balance solve. Derived per-f.u. result (confirmed): v_Li = 0.7 − x·(5 − q_M); x=metal level, q_M=metal valence (sulfide if O=0, oxide if O>0). x=0 → 0.7 base (matches spec). O²⁻↔S²⁻ neutral so O drops out; only halide budget 1.7 sets the anion side (12 − 1.7 = 10.3).
- **O is DERIVED, not a free dial** (confirmed): binary sulfide(O=0)/oxide(O=stoich) per metal. n_O = (q_M^oxide/2)·n_metal. The same valence table drives BOTH the charge solve and O count (O-per-metal = oxide_valence/2).
- **Metal categories (confirmed):** both(11)=Mn,Ni,Cu,Zn,Mo,In,Sn,Sb,W,Tm,Yb; sulfide-only=Ru; oxide-only(19)=Mg,Al,Si,Sc,Ti,V,Cr,Fe,Co,Ga,Ge,Y,Zr,Nb,Hf,Ta,Ho,Er,Lu. Drives the metal→O constraint mask.
- **Eligible-region rule ("last 1000 S") = general mechanism + LiPS config value**, NOT hardcoded. Engine already takes index regions; added public `resolve_region(atoms, spec)` selector (symbol / take first|last+count / index_range / explicit indices) so the region is declarative config and reusable. Placement self-consistent: halides 1.7 + max O 0.24 = 1.94 ≤ 2 per f.u. fit in the last-1000 region.
- Still open (mechanical): property model paths/heads, geo-opt model+head, weights/scales, exact POSCAR S indexing (header inconsistency).

### EARS — Progress (2026-06-10 15:33)
<!-- concepts: deepmd-property-heads, geo-opt-model-default, lips-config-shape -->
All mechanical chemistry inputs now confirmed by user:
- Property heads: **conductivity head = "experiment"** (DeepProperty, models in SSE-models/models/model{1..5}.pt); **stability = NO head** (DeepProperty head=None, SSE-models/models_stab/model{1..5}.pt). Both larger=better (direction: max).
- Geo-opt: default model lives in a subdir → set relax_structure default to **models/DPA-3.1-3M.pt** (repo convention; user drops the file there, YAML overrides). LiPS relax **head = SSE_ABACUS**, head provided in YAML.
- Weights: **same as CompositePredictor** — user defines weight/scale/direction per property in YAML. structure_pipeline reuses that schema.
- POSCAR: just 3000 contiguous S; **last 1000 S are substitutable** → resolve_region(atoms, {symbol:S, take:last, count:1000}). Item 7 resolved (the Xe/Cl in the header comment line is noise).
- Chemistry fully unblocked. Next: gitignore the large DPA model, then build MultiGroupEnv (task 4) — the keystone — then structure_pipeline (task 5) then LiPS recipe/constraint/config (task 6).

### EARS — Progress (2026-06-10 15:44)
<!-- concepts: multi-group-env, union-alphabet-encoding, training-loop-contract -->
MultiGroupEnv (task 4) implemented + tested (tests/test_multigroup_env.py, all green; full suite green).
Key design decisions discovered by reading training.py:
- training.py represents actions as a_elem_idx=argmax(action_elem_onehot) into env.cation_set and a_comp_val=float(fraction_set[argmax(action_comp_onehot)]); element side uses Magpie FEATURES (frac_dim=1 scalar), step one-hot sized env.n_components. So a UNION cation_set/fraction_set across groups makes MultiGroupEnv drop-in compatible — no training.py changes for the loop itself.
- Generation/reward path: training.py calls env.terminal_cation_fractions() and passes it straight to predictor.predict(). So MultiGroupEnv.terminal_cation_fractions() returns the STRUCTURED {group:{el:frac}} dict; the recipe predictor consumes that. terminal_comp_key() = structured tuple for dedup; reward_fn receives the structured dict.
- Implementation = DELEGATION: one inner CompositionEnv per group (owns feasibility/bounds/episode_style); MultiGroupEnv re-encodes group-alphabet one-hots <-> union, concats per-group Magpie features, threads prior_groups (completed groups' comps) to the active group's filter.
- GOTCHA: inner CompositionEnv.step() internally recomputes its own allowed_actions() WITHOUT prior_groups (for its own path, which MultiGroupEnv discards) -> filters get spurious prior_groups=None calls. Benign (result unused) but **constraint filters MUST tolerate prior_groups=None**. Added prior_groups kwarg to CompositionEnv.allowed_actions (default None -> byte-identical for existing callers).
- N=1 MultiGroupEnv reproduces CompositionEnv bit-for-bit (regression test passes).
- Now wiring env_type: multi_group into run_experiment.py (mg_reward_fn passes structured groups to predict; per-group filters via build_constraint_filter(group, env=None); skip the top-level phase_filter line for multi_group).

### EARS — Progress (2026-06-10 15:54)
<!-- concepts: structure-pipeline-predictor, charge-balance-solve, builder-registry -->
Task 4 done+committed (c585565). Tasks 5-6 in progress:
- dp_eval.py: added eval_property_ensemble(structures, models, elem_to_type,...) — shared DeepProperty ensemble eval (reused by structure_pipeline; dp_property left untouched to avoid risk).
- predictors/structure_pipeline.py (NEW, registered `structure_pipeline`): the "structure-SHARING composite" — builder.build() -> relax ONCE (shared DPCalculator, default models/DPA-3.1-3M.pt + user head) -> N DeepProperty ensembles -> weighted combine (objective_from_mean_std, per-prop direction/weight/scale). Distinct from CompositePredictor which shares the COMPOSITION and would rebuild/re-relax per child. predict(candidate) takes whatever env emits (flat dict OR structured groups); the builder decodes.
- registry.py: added BUILDERS registry + resolve_builder (mirrors predictors/constraints), registered `sse` builder.
- predictors/builders/sse.py (NEW): the LiPS recipe (Layer 2). Decodes {P_site,S_site} picks -> metal,level,O,Cl; derives Br=halide_total*fu - n_Cl; GENERIC table-driven charge solve for neutral Li (n_Li = (anion_charge - nonLi_cation_charge)/val_Li; vacancy = host_Li - n_Li). Scenario = oxide if O>0 else sulfide -> picks metal valence from {sulfide,oxide} table. Emits SublatticeOps (P->metal, eligible S region->O/Cl/Br via resolve_region, Li deletions) -> build_substituted_structure. VERIFIED analytically: Mn@0.05 sulfide, Cl=1.0, fu=500 -> n_Li_delete=275 -> v=0.55 = 0.7-0.05*3 (matches derivation).
- TODO next: unit-test sse builder charge neutrality on a synthetic POSCAR; write sse_doping constraint (metal/level mask + metal->O coupling via prior_groups, tolerate None); configs/lips_sse.yaml; commit task 5+6 (model eval/geo-opt are GPU-gated, chemistry is locally testable).

### EARS — Progress (2026-06-10 16:11)
<!-- concepts: scenario-encoding, optional-oxygen, fixed-order-s-site -->
Task 5 done+committed (588dc26, 1dbf709). SSE chemistry tests green. User reframed scenario as "metal vs metal-oxide" (not sulfide) + confirmed COMBINED search: Ru=metal-only(no O), oxide-only metals must take O, "both"(11) decide; valence differs by form (the {sulfide,oxide} table).
KEY MODELING DECISION for the optional-O problem (scenario changes whether O exists, doesn't fit fixed-element CompositionEnv group): chose **sentinel-O via fixed-order S-site**. S_site group = episode_style fixed_order_amount, cation_set [O, Cl, S] (fixed order so the constraint masks by STEP, not by detecting element). O step masked by metal category (from prior_groups[0] = P_site comp): metal-only->{o_off}, oxide-only->{o_on}, both->{o_off,o_on}. Cl step->cl_values. S=residual (last). o_off is a sentinel O fraction the recipe maps to n_O=0 (metal form); >o_off => oxide form. Added o_off param to sse builder (default 0.0 keeps tests green; scenario = oxide if o_frac > o_off+eps). P_site group stays element_then_amount + constraint (step1=metal@level, step2=P).
Metal sets: metal_only={Ru}; oxide_only(19)=Mg,Al,Si,Sc,Ti,V,Cr,Fe,Co,Ga,Ge,Y,Zr,Nb,Hf,Ta,Ho,Er,Lu; both(11)=Mn,Ni,Cu,Zn,Mo,In,Sn,Sb,W,Tm,Yb. P_site cation_set = 31 metals + P.
Next: write SSEDopingFilter(role=p_site|s_site) in constraints/sse_doping.py (+register), lips_sse.yaml, test, commit.

### EARS — Progress (2026-06-10 16:21)
<!-- concepts: lips-config-assembly, fixed-order-s-site, cl-selector-map -->
Wrote constraints/sse_doping.py (SSEDopingFilter, role p_site|s_site; registered), configs/lips_sse.yaml (31 metals+P P-site element_then_amount; O,Cl,S fixed-order S-site; valences from VALENCY_MAP; cl_map selector->count; structure_pipeline conductivity head=experiment + stability head=null; geo_opt DPA-3.1-3M/SSE_ABACUS), and tests/test_lips_integration.py. Decisions: Cl/6 fractions (0.8/6=0.133) don't survive 2-decimal fraction strings -> added cl_map (selector frac -> exact Cl-per-fu) in sse builder; S-site fractions chosen so all O+Cl+S residual combos are clean 2-decimal & feasible under fixed_order_amount. Now running the integration test (env+sse_doping+recipe charge neutrality, no GPU); will fix any feasibility issues then commit task 6.

### EARS — Progress (2026-06-10 16:57)
<!-- concepts: backward-compat, constraint-filter-contract, ooh-phase-filter -->
REGRESSION caught while verifying ooh.yaml/ti_alloy.yaml on the new framework: ti_alloy OK, but ooh.yaml broke — CompositionEnv.allowed_actions was UNCONDITIONALLY passing prior_groups= to the filter, and the external abcde_ooh PhaseActionFilter (the `ooh_phase` filter) has no **_ / prior_groups param -> TypeError. Root lesson: adding a new kwarg to the filter call surface breaks any filter that predates it (incl. user/external filters I can't edit). FIX (proper, general): only forward prior_groups when it's not None. Standalone CompositionEnv always passes None -> filters called byte-identically to before -> any external/user filter keeps working; MultiGroupEnv passes a (possibly empty) list -> sse_doping-style filters get it. Kept the **_ additions on the 3 built-ins as defense-in-depth. Re-running ti_alloy+ooh build/drive + full suite to confirm green.

### EARS — Progress (2026-06-10 17:18)
<!-- concepts: config-reference-docs, pandoc-pdf -->
Backward-compat fix committed (099df21) + branch pushed. User then asked for a full YAML config flag reference; extracted the authoritative key list from code (run_experiment cfg.get keys, predictor/constraint/builder registries, enumerated choices: objective=mean|mean_minus_kstd|mean_plus_kstd, repeat_penalty_shape=log|sqrt, dqn_loss=smoothl1|mse, uncertainty=models|configs|total). Wrote docs/yaml_config_reference.md and converting to PDF via pandoc 3.9 + xelatex (both available; weasyprint import broken). Nothing surprising; this is documentation.

### EARS — Progress (2026-06-10 17:55)
<!-- concepts: user-friendly-config, scenario-expander, lips-ux -->
User (rightly) found the LiPS config un-friendly: had to know cl_map/selectors/o_off/o_on/fraction_set, none of which are how a chemist thinks. Building a UX layer: env_type: lips -> scenarios/lips.py expand() takes a friendly config (dopant_metals, metal_level {min,max,step}, cl_per_fu {min,max,step} in COUNTS of S replaced, halide_total, metal_only/oxide_only, valences, properties, geo_opt) and generates the full multi_group config internally — P/S groups, fraction grids, Cl selectors + cl_map (selector=Cl/6 rounded 2dp; cl_map carries exact count so no rounding error), O form flags (o_off=0.01/o_on=0.02, builder o_off=0.01 threshold), S residuals, eligible_region default last-1000-S. All non-LiPS keys pass through. Next: wire expand() into run_experiment right after load_config when env_type=='lips'; write friendly configs/lips.yaml; test that expanded config drives + charge-neutral (reuse integration test logic); commit.

### EARS — Progress (2026-06-11 09:31)
<!-- concepts: multi-group-generalization, friendly-config, host-complement -->
Plan APPROVED (rev): make multi_group a general/friendly group abstraction; REMOVE env_type:lips (over-specialized — framework shouldn't know "lips"). Group = atomic unit; fraction/integer_ratio = the 1-group case. Two kinds: composition (amount range + host + sum_to_one flag) and categorical (choices:[{element,values}], real counts → kills cl_map/selectors/o_off/o_on). sites:N bridges fraction<->count + assembles a readable chemical formula; formula_units inferred from POSCAR. Confirmed chemistry: S-site Cl=y COUNTS in [0.6,1.4] step 0.2 (NOT /6), Br=1.7-y, O=x, S=4.3-x; P-site sites=1 so amount=fraction=count. Convention: composition amount=fraction-of-sublattice, categorical values=per-fu counts.
Stage 1 (in progress): added constraints/host_complement.py (non-last step → non-host dopant at a `levels` amount; last step → host takes the complement; generalizes the sse_doping p_site role). Next: normalize_group_spec (amount→fraction_set+complements, host wiring, sites, total_units), sites storage + formula assembly in env_multigroup, register host_complement, wire normalization in run_experiment, test + backward-compat (ti_alloy/ooh/multi_group).

### EARS — Progress (2026-06-11 09:44)
<!-- concepts: lips-rebuild, categorical-s-site, charge-solve -->
Stages 1+2 committed (78c5402 host/amount/sites; 7d11958 categorical group). Stage 3 (rebuild LiPS on new abstraction) in progress:
- Rewrote sse_doping: now ONLY masks the categorical S-site O-form slot by metal category (metal_only->O=0, oxide_only->O>0, both->either) via prior_groups[0]=P-site metal. p_site role removed (host knob replaces it); Cl masking removed (categorical values are already the real allowed counts). O encoded numeric 0/1 (0=metal form, >0=oxide) so the filter/builder both read O>0=oxide — no label-code fragility.
- sse builder: dropped o_off + cl_map; _decode now reads o_form=s_site["O"] (0/1) + cl_count=s_site["Cl"] (real count); n_Cl=round(cl_count*fu) directly; formula_units now a lazy property inferred from POSCAR (host_P count / p_site_per_fu), config override still honored.
- Next: finish _decode/counts edits, rewrite configs/lips_sse.yaml (friendly: P host+amount, S categorical [O:[0,1], Cl:[0.6..1.4]]), delete scenarios/lips.py + run_experiment lips branch + configs/lips.yaml + tests/test_lips_scenario.py, update tests/test_lips_integration.py + test_sse_builder.py, run suite.

### EARS — Progress (2026-06-11 11:11)
<!-- concepts: predictor-registry, structure-builders, multi-objective-rl, framework-generalization -->
Starting a 3-stage predictor refactor (user wants framework general, no scenario-specific over-specialization; hard-remove old names, no aliases, edit every config):
- **Stage 1 (in progress):** remove `hea`/`perovskite` predictors — they were zero-behavior subclasses of `dp_structure` differing only by a default `site_symbol` ("X"/"Fe"). Deleted both modules + registry factories; configs migrate to `predictor: dp_structure` + explicit `site_symbol`.
- **Stage 2 (planned):** register `substitute` as a reusable BUILDER (wrap `substitute_sites`) so the fixed-lattice element-swap is pluggable like `sse`, not hardcoded inside `dp_structure`/`dp_property`.
- **Stage 3 (planned):** unify `dp_structure`/`dp_property`/`composite`/`structure_pipeline` into ONE `structure_score` predictor driven by dials: `builder` (default substitute), per-property `backend: energy|property`, optional `geo_opt` (relax-or-not), `share_structure: true|false` (true=build/relax once score-all = pipeline; false=each objective builds own = composite). Must preserve consumer contracts in training.py: `predict`, optional `predict_raw` (dp_mean CSV col), optional `per_objective_stats` ({name:(mean,std)} CSV cols). Then delete the 4 old predictor modules + their tests; add test_structure_score.
Baseline before refactor: 168 passed. `ooh`/`sinter_calcine`/`dummy` predictors stay separate (ooh does adsorbate placement; sinter_calcine is sklearn RF).

### EARS — Progress (2026-06-11 11:22)
<!-- concepts: predictor-unification, structure-builders, multi-objective-rl, config-migration -->
Stages 1-3 of the predictor refactor implemented + committed (1: 814afc3 remove hea/perovskite; 2: 50935c5 register substitute builder). Stage 3 (uncommitted): added `StructureScorePredictor` (`structure_score`) = the union of dp_structure/dp_property/composite/structure_pipeline driven by dials:
- `share_structure: true` (default) = build ONE structure (top builder) + relax once (geo_opt) + score all properties on it (old structure_pipeline; single energy-backend prop = old dp_structure, property-backend = old dp_property).
- `share_structure: false` = each property builds its OWN structure via its own resolved builder (old composite); per-objective seed offset for decorrelation.
- per-property `backend: energy|property` dispatches eval_energy_ase vs eval_property_ensemble. `direction: min` reproduces the old energy `_value_sign=-1`; `dp_models`/`dp_head` accepted as `models`/`head` aliases.
- Preserved training.py consumer contract: predict + predict_raw (dp_mean col) + per_objective_stats (per-obj CSV cols).
Deleted the 4 old predictor modules + their 4 test files; added test_structure_score.py (14 tests). Migrated ALL 4 configs to structure_score (hea/perovskite: substitute+energy; ti_alloy: share_structure:false 2 property objs; lips_sse: sse+2 property objs). Verified all 4 configs construct the predictor with correct share/backends. Suite: 150 passed.
Decision: math formula is IDENTICAL across both regimes — reward = Σ w·objective_from_mean_std(dir·mean,std,obj)/scale — so the merge is genuinely one predictor, the only branch is where structures come from. Remaining: docs (yaml_config_reference.md + PDF) + README, then commit Stage 3.

### EARS — Progress (2026-06-11 14:08)
<!-- concepts: deepmd-property-eval, structure_score-predictor, fparam-conditioning -->
LiPS run (lips_sse.yaml) crashed inside DeepMD: property fitting net has
numb_fparam > 0 but eval passed no fparam and the checkpoint has no baked-in
default_fparam_tensor -> AssertionError. Root cause is that the `property`
backend path (eval_property_ensemble) never threaded fparam/aparam through to
dp.eval. Fix in progress: add fparam/aparam params to eval_property_ensemble
(broadcast scalar/vector -> (nframes, ndim)) and surface `fparam`/`aparam` keys
on each structure_score property entry. User must supply the actual fparam value
the conductivity head was trained on (model-specific, likely temperature).

### EARS — Progress (2026-06-11 14:43)
<!-- concepts: structure_score-predictor, temperature-optimization, fparam-sweep -->
Implemented the inner fparam sweep in structure_score.py (approved plan): a
top-level `sweep: {name, values}` block + `null` placeholders in each property's
fparam vector. _raw_stats now materializes structures ONCE (build+relax), then
loops sweep values, scoring all properties per value and keeping the single
shared value maximizing _combine() (the shared weighted/signed/scaled reward,
now factored out of predict). Chosen value injected as a stats entry keyed by
sweep name -> surfaces as obj_<name>_mean in generated.csv with zero logging
change. _score gained a keyword-only fparam override; non-sweep 2-arg call path
unchanged so existing test stubs stay valid. Validation: null slot without a
sweep block raises. Next: lips_sse.yaml config, tests, docs.

### EARS — Progress (2026-06-12 11:31)
<!-- concepts: sse-builder, structure_score-predictor, generated.csv-labeling -->
Working on LiPS (configs/lips_sse.yaml) follow-ups:
- **Formula label bug**: generated.csv `formula` came from `env.terminal_formula`
  → `assembled_composition()`, which only sums agent *picks* (P_site metal+P,
  S_site O+Cl). Host S, derived Br (halide_total−Cl), and charge-balanced Li are
  computed by the SSE builder, never by the env — so they were missing from the
  label (e.g. `Cl1.2O1P0.94Sn0.06`). The *structure* is correct (S/Li present in
  `counts()`); only the printed formula was incomplete. Fix: render the full
  per-f.u. composition from `SSESupercellBuilder.counts()` and prefer it for the
  CSV `formula` column when the predictor exposes it.
- **fparam constant**: user corrected C from 1/25273 (3.9568e-05) to 1/(25+273)=
  0.00336 in both property heads; swept T slot stays `null`.
- **dp_mean confusion**: composite `predict_raw` = Σ conductivity_mean +
  stability_mean (mixed units) — not a single physical quantity. Building
  scripts/evaluate_lips.py to print per-property + per-temperature breakdown.

### EARS — Progress (2026-06-12 13:36)
<!-- concepts: multi-dopant-env, sse-builder, order-invariance -->
Implementing two-dopant P-site for LiPS (user-confirmed design, Option A):
- Two independent (metal, amount) picks, repeats allowed, same element merges to
  combined fraction sharing ONE O-form. Each pick's form masked by its metal's
  category. Applies to evaluate_lips too.
- Chose an ISOLATED new inner-group type `IndependentDopantsGroup` (kind:
  independent) over bending CompositionEnv's distinct/sum-to-1 invariants — the
  latter is shared by every scenario + the order-invariance tests, too risky.
- Forms pair to SORTED distinct metals (the only order-invariant handle once
  same-element picks merge into a dict). Both sse_doping filter and SSE builder
  derive sorted metals identically → consistent, order-invariant.
- CategoricalGroup now supports {name, element} so two O slots can share element
  O without colliding in the one-hot alphabet (names O_a/O_b).
- Builder discovers O-form slot names + Cl slot from the S-site `choices`;
  legacy single-O configs still resolve to ["O"]/"Cl" (backward compatible).
Done: env_multigroup (group type, name slots, normalize). Next: sse builder
_decode/counts/build/composition_formula for K metals, then sse_doping filter,
config, evaluate_lips, tests.

### EARS — Progress (2026-06-12 14:20)
<!-- concepts: structure_score-predictor, dp-property-heads, objective-units -->
LiPS conductivity/stability heads emit LOG(value), so reported means (~2.5/~1.0)
looked too low; real value = exp(output) (e^2.499 ≈ 12.2 > 10, as expected).
Added a per-property `transform: exp` knob in StructureScorePredictor: applied to
EACH ensemble member in `_score` BEFORE the mean/std fold, so the real
distribution drives mean, std, the objective's std penalty, dp_mean, the CSV
columns, and evaluate_lips — all consistently in real units. Validated set
{none, exp}. Config: transform: exp on both properties.
NOTE/caveat: exponentiating rescales the combined reward — conductivity (~12) now
dominates stability (~3) in the weighted sum; weights/scale may need rebalancing.
The temperature sweep stays RAW 460-490 (user confirmed; no inverse transform).

### EARS — Progress (2026-06-12 14:39)
<!-- concepts: structure_score-predictor, predictor-caching, relaxation-cost -->
Implementing a persistent per-composition stats cache in StructureScorePredictor.
Was single-entry (`self._stats_cache = {key: stats}`, overwritten each call) — so
the same composition recurring across training episodes / duplicate generation
rollouts re-relaxed every time (expensive: LiPS geo_opt = 6205 atoms, 1000 steps).
Now an LRU OrderedDict keyed by `_key(candidate)`, capped by `predict_cache_size`
(default 200k; entries are tiny). Same predictor instance is shared across
training+generation in run_experiment, so a composition relaxes ONCE for the whole
run; all repeats are cache hits (no relax). Complements the PG repeat penalty
(which discourages repeats but doesn't save the relax) and generation dedup (which
fires AFTER the rollout's relax). Side benefit: deterministic reward per comp.

### EARS — Progress (2026-06-12 16:22)
<!-- concepts: sse-builder, eligible-region, substitution-feasibility -->
Two-dopant LiPS hit `SublatticeOp wants to place 1015 on only 1000 sites`:
O+Cl+Br exceeded the default eligible S region (last 1000 of 3000). Two oxide
metals raise O past what one did. User design choice: KEEP last-1000 as the
primary (bounded) region, and fall back to a LARGER region (first 2000) ONLY for
the compositions where the primary overflows — not blanket all-S. Implementing
`eligible_region_fallback`: build() picks it when O+Cl+Br > len(primary region).

### EARS — Session Start (2026-06-15 11:56)
<!-- concepts: rl-benchmarking, generation-evaluation -->
- Task: Help benchmark DQN vs A2C HPO-best runs for the OOH catalyst scenario from their generated.csv candidate files.
- Why: User ran HPO for both methods and wants a fair, defensible comparison of which RL method generates better catalyst candidates.

### EARS — Progress (2026-06-16 17:49)
<!-- concepts: predictor-plugins, multi-objective-reward, framework-refactor -->
Implementing approved framework upgrade (plan: calm-gliding-russell): unify reward
around a `properties:` list where each entry names a `predictor:` + `direction:`;
single vs multi-objective is auto-detected from list length. Removing the dead
`mode:` knob and the `backend:`/`structure_score` vocabulary. Added new leaf
`predictors/rf_magpie.py` (generic sklearn-on-Magpie-composition; returns RAW value,
not -T — sign is the engine's `direction:` job; replaces sinter_calcine). Next:
generalize structure_score.py engine to add a composition-predictor branch + make
structure-building conditional, add build_reward() router on `properties:` presence,
migrate all in-repo configs, add 3 DQN sinter/calcine/combined benchmark configs.
Kept both `weight` (preference) and `scale` (normalization) per user request.

### EARS — Progress (2026-06-16 18:02)
<!-- concepts: multi-objective-reward, integer-ratio-env, framework-refactor -->
Reward-engine upgrade complete + verified: build_reward() routes by `properties:`
presence; combined sinter+calcine engine returns exactly -(T_s+T_c) with both
per-objective stats (checked against direct RF eval). All 14 configs migrated
(rf_magpie / dp_energy / dp_property); ooh + dummy kept FLAT on purpose (ooh.predict
is pre-folded — engine composition branch would double-fold). Registry/order-invariance
tests green. DISCOVERY: smoke run surfaced a PRE-EXISTING bug — IntegerRatioEnv lacks
`current_state_features()` that training.py (PG + DQN rollouts, lines 579/759/815/1153)
calls; env.py + env_multigroup have it. Oxides configs could never train without it.
Added the one-line accessor mirroring env.py:244. Not in original plan but required to
make the DQN sinter/calcine benchmark actually runnable.

### EARS — Progress (2026-06-17 10:06)
<!-- concepts: constraint-filters, config-auto-detection, framework-refactor -->
Extended the build_reward auto-detection pattern to constraints: added
registry.build_constraints(cfg, env) that routes by shape — a `filters:` list
auto-wraps in ChainConstraintFilter (1 or N entries; no need to write
`constraint_filter: chain`), else falls back to flat `constraint_filter:` or None.
Wired into run_experiment.build_constraint_filter (covers top-level + per-group
multigroup filters). Migrated the 5 oxides configs to drop the explicit
`constraint_filter: chain` line. Updated test_chain round-trip + added 4
build_constraints routing tests. Mirrors the predictor design: flat single OR
list-auto-detects-multi.

### EARS — Progress (2026-06-17 14:25)
<!-- concepts: structure-builders, config-auto-detection -->
Added multi-POSCAR auto-detection to SubstituteBuilder (substitute.py). Mirrors
the properties/filters idiom (commit e633967): `base_poscar` as a scalar string
keeps single mode bit-for-bit; a list (of paths, or `{path, n_configs?,
site_symbol?}` dicts) switches to multi mode — each template is filled
independently and the cells are concatenated into one ensemble, which
structure_score folds into a single (mean,std). Per-template `n_configs` falls
back to the caller's n_random_configs; per-template `site_symbol` falls back to
top-level. No new registry name, no downstream changes (scoring already treats
build() output as an ensemble). Decision: chose in-builder auto-detect over a
separate `multi` wrapper builder for codebase consistency; wrapper can still be
added later if mixing substitute+sse is ever needed.

### EARS — Progress (2026-06-17 14:40)
<!-- concepts: structure-builders, config-auto-detection -->
Extended multi-POSCAR auto-detection to SSESupercellBuilder (sse.py), same idiom
as substitute. Wrinkle vs substitute: `formula_units` (hence all charge-balanced
integer counts) is inferred per-POSCAR, so each template needs its own fu.
Refactor: added _TemplateSpec dataclass + _parse_templates; replaced the single
`fu` cache with per-path `_fu_cache` and a `_fu_for(spec)` resolver (per-template
override -> builder-level formula_units -> infer from that POSCAR); `counts()`
now takes optional `fu` (defaults to primary template, preserving the public
`counts(candidate)` signature tests rely on); `build()` loops specs via a new
`_build_one(spec,...)` and concatenates. Per-entry overrides: n_configs,
formula_units, eligible_region, eligible_region_fallback. base_poscar=first
spec path keeps `self.base_poscar`/`fu`/composition_formula back-compat (single
mode bit-for-bit). Added 4 multi-mode tests. Note: pre-existing failure
test_lips_integration::test_lips_masking_and_charge_neutrality (env P-site frac
0.01 < 0.02 bound) is unrelated — fails identically on original sse.py.

### EARS — Progress (2026-06-17 14:42)
<!-- concepts: config-authoring, structure-builders, episode-style -->
Editing configs/ti_alloy.yaml per user: (1) added 2nd base_poscar via the new
substitute multi-template list form; (2) max-direction objective -> mean_plus_kstd;
(3) both property weights -> 0.5. Blocked on the requested episode_style switch:
ti_alloy uses element_bounds to encode the composition rules (45-90 Ti, etc.), and
env.py:147 raises NotImplementedError if element_bounds is combined with
episode_style=element_then_amount. So switching to element_then_amount as-is would
crash — surfacing the trade-off to the user instead of silently breaking it.

### EARS — Progress (2026-06-17 14:45)
<!-- concepts: config-authoring, episode-style -->
ti_alloy.yaml switched to episode_style: element_then_amount per user. Required
removing element_bounds (commented out, not deleted — env.py:147 forbids combining
it with element_then_amount). Set n_components: 6 (subset size; was 11 forced by
fixed_order). Updated header + constraint_filter comment to warn composition rules
(45-90 Ti etc.) are NO LONGER enforced in this mode. Verified: CompositionEnv builds
and a random rollout yields 6 distinct freely-chosen cations (e.g. Ti at 0.13, below
the old 0.45 floor — confirms bounds are off). Reward edits earlier: prop0 max ->
mean_plus_kstd, both weights 0.5; 2nd base_poscar added via substitute multi-mode.

### EARS — Progress (2026-06-17 14:51)
<!-- concepts: env-feasibility, element-bounds, episode-style -->
Implemented element_bounds support for episode_style=element_then_amount in
env.py (was previously a hard NotImplementedError). Key insight: on a step-1 unit
grid, any chosen k-subset's reachable sums form the full integer interval
[Σlo, Σhi], so the "per-subset feasibility search" the author deferred reduces to
a window check. Added staticmethod _completable(target,k_slots,pool): elements
with lo>0 are MANDATORY (absent => fraction 0 violates lo), must fit in k_slots
and count toward Σlo/Σhi; optional (lo=0) slots filled with top-hi elements to
maximize ceiling; feasible iff Σlo <= target <= Σhi_max. allowed_actions now
computes per-candidate-element allowed units via _allowed_units_for_symbol (prunes
amounts whose remainder isn't completable). step() validates the chosen element's
bound by symbol (not by step index). Constructor builds _element_unit_bounds_by_sym
and does mode-specific feasibility precondition (mandatory<=n_components +
_completable at full budget). Verified 400+200 random rollouts: 0 bound violations,
sum=1.0, mandatory always present. Replaced obsolete not-implemented test with 4
new tests. Pre-existing unrelated failure: test_lips_integration (env P-site frac).

### EARS — Progress (2026-06-17 15:25)
<!-- concepts: env-routing, config-auto-detection, multigroup -->
Implementing single-group auto-switch in run_experiment.py. env_type now auto-detects
(groups present -> multi_group; flat -> fraction) when unset. A lone kind:composition
group is collapsed to flat CompositionEnv: normalize_group_spec(g) then flat_cfg =
{**cfg, **gspec}, env_type reset to "fraction" so ALL downstream flat logic (reward_fn,
formula parsing, top-level filter attach, generation) applies and the predictor/builder
gets a flat {el:frac} candidate. independent/categorical single groups keep MultiGroupEnv.
Key reason: MultiGroupEnv terminal is {group:{el:frac}} (nested), which breaks flat
builders (substitute/rf_magpie index keys as elements) — collapsing avoids that. Next:
swap remaining cfg[...] refs in the CompositionEnv branch + filter line to flat_cfg, then test.

### EARS — Progress (2026-06-17 15:32)
<!-- concepts: env-routing, config-auto-detection, multigroup -->
Single-group auto-switch DONE in run_experiment.py main(). Verified end-to-end:
(1) single kind:composition group config (no env_type) prints "collapsed to flat
CompositionEnv", and an FQN assert-predictor confirmed it receives a FLAT
{el:frac} dict (not nested) + valid sum-to-1 generated.csv. (2) 2-group dummy
config unaffected: no collapse, proper two-sublattice candidates, exit 0. Full
suite green except the known pre-existing test_lips_integration failure.

### EARS — Progress (2026-06-17 15:34)
<!-- concepts: config-authoring, env-routing -->
Migrated ti_alloy.yaml to single-group `groups:` form (one kind:composition group
'alloy' holding cation_set/fraction_set/total_units/n_components/episode_style/
element_bounds; anion_formula kept top-level). No env_type set -> auto-detect
multi_group -> collapse to flat CompositionEnv. Verified: routing collapses, 300
rollouts respect bounds + sum=1.0 + mandatory Ti/Zr present. Behavior identical to
the prior flat config; just a different authoring surface.

### EARS — Progress (2026-06-17 15:50)
<!-- concepts: refactor, naming, env-api -->
Full rename cation_set -> species_set (246 occurrences, ~39 files: src/rl_matdesign,
src/abcde_ooh, scripts, all configs, tests, README/CLAUDE/docs). Done as an atomic
global token replace (verified cation_set has no superstrings, so safe) so every
caller/callee — incl. the filter_actions(**kw) contract and the rl_matdesign<->abcde_ooh
boundary — stayed consistent. Excluded trace.md (historical log). Rationale: name was
an OOH-era misnomer; nothing enforces cation chemistry (no oxidation/cation check in
env/encoding), the field is just "this sublattice's pick menu" (anions live there too,
e.g. categorical S-site). NOT renamed: method names cation_fractions/terminal_cation_fractions/
cation_digits (different identifiers, separate concern). Verified: full suite green except
pre-existing test_lips_integration; single-group + two-group dummy configs run end-to-end
with the new key. NOTE: old run_config.json files (with "cation_set") won't be read by
summarize_replay_buffer/check_invariance — no back-compat alias added (full clean rename).

### EARS — Session Start (2026-06-22 10:20)
<!-- concepts: candidate-analysis, lips-electrolyte, generated-csv -->
- Task: Summarize unique element combinations (ignoring ratios) from generated_lips_more_diversity.csv, reporting each combo's best conductivity_mean with std plus stability_mean/std.
- Why: User is screening RL-generated LiPS solid-electrolyte candidates for high-conductivity, stable compositions.

### EARS — Progress (2026-06-22 14:40)
<!-- concepts: charge-neutrality, smact-constraint, constraint-framework -->
Implementing generalized SMACT charge-neutrality (plan: temporal-questing-dragonfly).
Key decisions:
- The old `smact_charge` only screened cation *element identities* against a hardcoded
  anion stoich (1.5), unweighted, ignoring real amounts, and double-counted O for oxides.
- New: a single `charge_neutral()` utility (constraints/charge.py) does an AMOUNT-WEIGHTED
  oxidation-state search (Σ amount·ox == 0) on the integerized full formula. Crucially NOT
  smact_validity — that asks "is some stoichiometry neutral", we need "is THIS one neutral".
- "Whole formula before substitution" surfaced via a scaffold param inside the smact_charge
  block (scaffold_poscar+site_symbol, or scaffold_formula/anion_formula). Chain passes only
  the filter's own sub-config, so scaffold MUST live in that block, not top-level.
- Deprecated smact_anions still honored, but anions in species_set (agent-picked, e.g. O in
  oxides) are excluded from scaffold to avoid double-counting.
- Single opt-in switch: presence of smact_charge drives both in-episode pruning and the
  post-episode charge_ok column (registry.smact_charge_mode). No separate flag.
Done: charge.py, SMACTChargeFilter rewrite, registry wiring. In progress: generate_candidates
post-episode gate + run_experiment wiring, then configs + tests.

### EARS — Progress (2026-06-22 18:37)
<!-- concepts: charge-neutrality, smact-constraint, config-simplification -->
Simplifying per user: drop the flag/filter `mode` knob entirely. When smact_charge
is configured, generation ALWAYS drops non-charge-neutral candidates (no charge_ok
column, no "flag" mode). smact_charge_mode() -> smact_charge_enabled() returning bool;
generate_candidates param charge_check_mode -> charge_filter (bool). Removing mode from
filter + registry + configs (oxides ×3, perovskite) + tests.

### EARS — Progress (2026-06-24 10:03)
<!-- concepts: generation-diversity, charge-neutrality-filter, rl-candidate-generation -->
Diagnosing low oxide-generation yield (calcine ~88, sinter_calcine ~23 vs 1000
target). Found a miscounting bug in `generate_candidates` (training.py): a
non-charge-neutral composition was added to `seen_comp_keys` BEFORE the
post-episode charge check, so every later identical pick was logged as a
"duplicate" rather than a charge rejection — making it impossible to tell
whether low yield is driven by policy collapse (dups) or by a small neutral
subspace (charge). Fix: moved the charge_neutral gate ahead of dedup + the
(cached) predictor call, added a separate `charge_rejected` counter and a
`seen_nonneutral` set, and the INFO line now prints dups vs non-neutral [unique]
plus a one-line shortfall diagnosis when accepted < target. Side benefit: no
predictor call wasted on candidates about to be dropped. Not yet decided whether
the true cause is duplication or neutrality — the instrumentation will reveal it
on the user's next run.

### EARS — Progress (2026-06-24 10:47)
<!-- concepts: only-generate-path, qnet-architecture-mismatch, checkpoint-loading -->
Found a real bug in scripts/run_experiment.py --only-generate: it rebuilt
QRegressor WITHOUT passing hidden_dim, so it used the class default (128),
while the training path resolves _hidden = cfg.get("dqn_hidden_dim", 256)
(default 256). A model trained at 256 then failed to load at generation with a
state_dict size mismatch (256 vs 128). Fix: resolve _hidden the same way in the
--only-generate branch and pass it to QRegressor. Lesson: any path that
reconstructs a network for checkpoint loading must read architecture
hyperparameters from the SAME cfg source as the training path — never rely on
class defaults. Worth auditing the PG/policy --only-generate branch for the same
class of bug (PolicyNet/ValueNet hidden_dim).

### EARS — Progress (2026-06-24 14:57)
<!-- concepts: composition-canonicalization, charge-neutrality, integer-ratio-env -->
User reported generated_calcine_1000.csv / generated_sinter_calcine_800.csv
still contained "non-neutral / unbalanced" formulas after the smact_charge
fix. Diagnosis: NOT a charge bug — every flagged formula returns True from
`charge_neutral()`. Root cause is a formula-STRING artifact in
`env_integer.terminal_formula`, which returned `self.state` raw (literal
concatenation of each pick). The integer_ratio env allows (a) digit "0" picks
and (b) repeating an already-picked element, so raw strings carried phantom
`Ba0`/`Mn0` (822/1000 calcine, 652/799 sinter_calcine) and duplicate symbols
like `Bi4…Bi3` (133/1000, 143/799). pymatgen merges/drops these on parse, so
dedup + charge check saw the clean composition; only the CSV string was dirty.
Verified cleaning is lossless (0 comp_key collisions). Also surfaced: only
~10% of "5-component" rows are genuinely 5 distinct elements (most are 3-4 via
zero digits). Fix so far: `terminal_formula` now emits canonical merged/zero-
dropped string. Open design fork (asking user): whether to also FORBID zero
digits / duplicate elements at the env level (changes semantics; "0" is
intentional in the reference design) vs. just clean the display.

### EARS — Progress (2026-06-24 16:16)
<!-- concepts: charge-neutrality, smact-backend, constraint-filters -->
Implementing approved plan (temporal-questing-dragonfly): switch charge-neutrality
backend from pymatgen common_oxidation_states to real smact tables, add Pauling EN
as a separate `pauling_en` constraint filter, and add a `constrain_training` flag to
A/B test whether in-episode (final-step) constraint filtering during training helps.
Key discoveries this session: (1) the earlier "smact 60-89%" benchmark gap was a
gcd artifact (smact.neutral_ratios only yields gcd-reduced ratios; benchmark demanded
exact non-reduced amount match) — fixed compare_methods.py by gcd-reducing first.
(2) Avoiding smact.neutral_ratios entirely (return type drifted 2-tuple->list in
smact 4.0.0); using stable .oxidation_states/.pauling_eneg + pauling_test with our
own amount-weighted search. (3) Neutrality surface is a single function chain:
_oxidation_states -> charge_neutral -> {smact_filter in-episode, training.py
post-episode}. Started with charge.py docstring + about to rewrite _oxidation_states.

### EARS — Progress (2026-06-24 16:27)
<!-- concepts: smact-backend, constraint-filters, config-wiring -->
Implementation progressing well. Done: charge.py (smact oxidation tables + pauling,
lru_cached, use_pauling param), smact_filter.py (use_pauling + ElectronegativityFilter
subclass), registry.py (pauling_en filter, _resolve_scaffold shared helper,
charge_check_enabled/charge_use_pauling/pauling_en_enabled), env toggle
(constraints_enabled on all 3 env files incl. propagating property on MultiGroupEnv),
training.py generate_candidates (charge_use_pauling forwarded), run_experiment.py
(both gen call sites use charge_check_enabled+charge_use_pauling; constrain_training
CLI flag + env.constraints_enabled toggled around train calls, reset True before gen).
Now editing oxide configs (add pauling_en filter + constrain_training: true) and will
create *_no_train_filter.yaml A/B variants, add smact to requirements, update
decisions.yaml, then re-baseline tests + dead-code grep + run pytest/check_invariance.

### EARS — Progress (2026-06-24 16:40)
<!-- concepts: smact-backend, testing, constraint-chains -->
Implementation complete + verified. All charge/EN/registry/env-toggle tests pass
(54 in the focused set; full suite green except ONE pre-existing failure:
test_lips_integration::test_lips_masking_and_charge_neutrality, which fails
identically on the pre-change commit dd2ec95 — confirmed via git stash, so it's
unrelated to this work). Fixed test_chain round-trip to expect the new 3-entry
oxide chain (last_step_element + smact_charge + pauling_en). check_invariance on
oxides_calcine PASSES (featurizer/predictor order-invariant with smact backend).
Verified constrain_training toggle directly: final-step allowed actions ON=7 vs
OFF=780. Dead-code grep clean (common_oxidation_states gone from src). Ready to
commit.

### EARS — Progress (2026-06-26 09:59)
<!-- concepts: lips_sse-generation, candidate-ranking, multi-objective-csv -->
Wrote scripts/rank_lips_candidates.py to post-process lips_sse generated.csv.
Key facts learned: for the multi-objective lips_sse run the composite predictor
path (use_per_obj_stats) emits per-objective columns
obj_conductivity_mean/std + obj_stability_mean/std (no dp_std), set in
training.generate_candidates. Script groups by FULL element set, keeps best row
per combo, emits two rankings: by reward, and by literal metric
(stab+stab_std)/(cond/cond_std). No generated.csv exists in the repo yet, so the
script is untested against real output.

## 2026-06-26 — lips_sse P_site per-dopant grid with 0.0 + no-0.01

### EARS — Progress (2026-06-26 13:37)
<!-- concepts: multi-group-env, constraint-filters, config-design -->
User wanted P_site (independent, 2 dopants, combined 0.02–0.08) where each
dopant is either ABSENT (0.0) or >=0.02, with the 0.01 rung removed. Achieved
config-only: `amount` accepts an explicit list (not just {min,max,step}) via
`_amounts_to_strs` (env_multigroup.py:54), so set
`amount: [0.0, 0.02, ..., 0.08]`. The `sum_bound` filter already enforces the
combined window from grid g_min/g_max, so g_min=0.0 lets one slot be 0.0 while
forcing the pair into [0.02,0.08] (can't be both-zero). A 0.0 pick collapses to
a single real dopant since terminal_comp_key drops zero-unit entries.
Open question to flag: S_site O_a/O_b form choice for an absent (0.0) dopant is
harmless (0 amount × form = 0) but semantically dangling — builder should be
fine but worth confirming on a smoke run.

### EARS — Session Start (2026-06-29 11:28)
<!-- concepts: dopant-analysis, candidate-comparison, data-parsing -->
- Task: Write code to compare unique doping-element combinations between our RL-generated candidates (regenerate_2000_ranked_by_metric.csv) and a baseline exploration method (sys.txt).
- Why: User wants to know how the two generation methods differ in the chemical (dopant) space they cover.

### EARS — Progress (2026-06-29 11:29)
<!-- concepts: dopant-analysis, data-parsing -->
- Wrote scripts/compare_dopant_combos.py. Reduces each candidate to a dopant
  combination = frozenset of dopant element symbols.
- RL CSV: parse `combo` column, subtract host/anion set {Li,P,S,O,Cl,Br,H}.
- sys.txt: parse M1/M2 metal cells; strip "(S)/(O)" form tag and oxide formula,
  take leading element symbol (SnO2(O)->Sn, Cr2O3(O)->Cr, "-"->absent).
- Reports per-method counts + element freq + combo overlap/Jaccard head-to-head.

### EARS — Progress (2026-06-29 11:42)
<!-- concepts: dopant-form-decoding, config-masks -->
- decode_dopant_form.py: form (metal/sulfide vs oxide) is recoverable from RL
  formula via O = (oxide_valence/2)*amount; 0 O-mismatches over 542 rows.
- Made decoder mask-aware: OXIDE_ONLY->oxide, METAL_ONLY(Ru)->metal forced;
  only "both" elements solved against remaining O. Fixes mixed-row attribution
  (the stray Ru-as-oxide artifact).
- Next: per-element metal-vs-oxide comparison table, RL vs SYS, side by side.

### EARS — Progress (2026-06-29 11:54)
<!-- concepts: dopant-form-decoding, code-consolidation -->
- Consolidated to ONE script (scripts/compare_dopant_combos.py): self-contained,
  no cross-script imports. Outputs form-annotated combo membership + RL max
  reward. Deleted decode_dopant_form.py and combo_membership_forms.py.

### EARS — Progress (2026-06-30 14:50)
<!-- concepts: ood-benchmarking, data-hygiene, materials-featurization -->
Starting a property-model OOD benchmark (separate from the RL work): compare the
fine-tuned DPA3 overpotential model against classical (RF/XGB/LGBM/GPR/KRR/SVR/Ridge)
and neural-composition (CrabNet/Roost/ElemNet) baselines on in-distribution vs
out-of-distribution splits, reproducing the DP active-learning loop indexing
(round k trains on iter<=k-1, OOD = iter==k candidates).

Data hygiene findings in data/:
- measurements.csv is CRLF, headerless, 3 cols (formula, overpotential_mV, iter-N), 398 rows.
- Mixed anion suffix: only 79/398 formulas end in O2H1; rest are cation-only.
- iter-0/iter-1 train+valid already have O2H1; iter-2..5 train+valid are entirely cation-only.
- 3 rows have spaces inside the formula (e.g. "Ni0.70 Fe0.15 ..."); the Ho (Holmium)
  H triggered a false "contains O/H" match — not a real suffix.
Wrote scripts/baselines/fix_o2h1_suffix.py to strip whitespace + idempotently append O2H1.

### EARS — Progress (2026-06-30 15:10)
<!-- concepts: ood-benchmarking, experiment-design, active-learning-indexing -->
First classical-baseline run done (RF/XGB/LGBM/GPR/KRR/SVR/Ridge/ElasticNet) vs DP reference.
Key finding (honest): on OOD MAE, classical baselines MATCH or BEAT the fine-tuned DPA3
(SVR/GPR/ElasticNet best; tree ensembles collapse at round 1 = the classic story, but DP
does NOT show an MAE advantage). KRR blew up on default gamma/alpha (needs tuning).
Big gap: only have DP's 5 MAE points from the figure, not per-candidate predictions, so
can't compute DP RMSE/Spearman/calibration yet (Spearman is likely where DP wins).

Indexing correction from user: iterations renumbered to 1..6 (no iter-0). New spec:
iter-k model trained on iter-k_train, in-dist MAE on iter-k_valid; OOD = iter-k model
scored on iter-(k+1) candidates (measurements tagged iter-(k+1)), k=1..5. Updating data.py
to drop the k-1 offset. Also: report each model on its own row (don't group XGB/RF/LGBM).

### EARS — Progress (2026-06-30 15:22)
<!-- concepts: ood-benchmarking, plotting, model-config -->
Confirmed training is real & fast: 0.82s Magpie featurization (cached) + 11.4s for 48
fits across 6 rounds (~0.24s/fit) — tiny data (~216-268 rows, ~150 feats), no GPU/structure.
Bumped ElasticNet max_iter to 50000 (was hitting ConvergenceWarning at default 1000).
Now building clean publication figures; KRR excluded from line plots (untuned, 232mV blowup
crushes the y-axis).

### EARS — Progress (2026-06-30 15:38)
<!-- concepts: search-space-visualization, pca, phase-constraints -->
Building PCA map of OOH search region vs measured iterations. Search region sampled
faithfully: 5 distinct cations from ooh.yaml species_set, 0.05-0.80 grid summing to 1.0,
kept iff check_primary_phase passes (the ooh_phase/any constraint). Core-biased rejection
sampling for efficiency. Discovery: measurements.csv uses elements (Cr/Zn/Al/...) NOT in
ooh.yaml species_set -> early iteration data partly lies OUTSIDE the configured RL search
region (initial dataset is broader HEA-like; ooh.yaml = later Ni/Fe/Co+dopant search).
PCA fit on grey region, iteration data projected in.

### EARS — Progress (2026-06-30 15:57)
<!-- concepts: search-space-enumeration, pca, combinatorics -->
PCA grey cloud upgraded from 5k biased sample to exact enumeration. Full feasible OOH
search region (ooh.yaml: 5 distinct cations, 0.05-0.80 grid sum=1, passing check_primary_phase)
= exactly 739,900 compositions (counted in ~15s via core_total>=15 pruning). Enumerate-then-
uniform-subsample (default 60k) for rendering since 740k featurization ~25min and scatter
overplots. rasterized grey scatter, legend reports "N of 739,900".

### EARS — Progress (2026-06-30 16:46)
<!-- concepts: baselines, constraint-aware-search, code-reuse -->
Adding BO (Optuna TPE) + comparison tooling and making the existing GA constraint-aware,
to benchmark RL vs classical optimizers on sinter/calcine/combined/ooh (RL runs already done).
Key decision: extract the env+reward+constraint construction block from run_experiment.main()
into a reusable build_env(cfg, predictor) so baselines validate candidates via the SAME env
(allowed_actions replay) rather than re-deriving constraint rules. The old GA only enforced
distinct-elements + sum-to-20, so it produced oxide candidates with no O-last/charge-neutrality/
Pauling-EN — an unfair comparison. Reward column is apples-to-apples across methods.

### EARS — Progress (2026-06-30 17:41)
<!-- concepts: ood-candidate-selection, farthest-point-sampling, active-learning -->
New ask: pick 20 OOD demonstration candidates to test DPA3 extrapolation. Wrote
pick_ood_points.py: farthest-point sampling seeded by the measured set, in a 10-D PCA
space fit on the search region. Greedily picks the region composition whose nearest
known point (measured + already-picked) is maximally far. Candidate pool = 200k uniform
subsample of the enumerated 739,900 region (balance of edge coverage vs ~7min featurize).
Outputs ood_picks.csv (formula/PC1/PC2/dist/phase), pca_ood_picks.png, and caches
pca_full_coords.npz for instant re-query (also serves the earlier 5-circle request).

### EARS — Progress (2026-07-01 10:57)
<!-- concepts: dqn-td-target, monte-carlo-return, ablation-design -->
Implementing a removable `dqn_target_mode: bootstrap|mc` toggle to test whether our DQN's edge
over the reference npj DQN comes from bootstrapping. Ours uses one-step TD (`r + γ·max Q_target`);
the reference regresses to the fixed discounted MC return G (disc 0.9, no bootstrap). Since reward
is terminal-only, `G_t = γ^(T-1-t)·R`. Kept all new logic behind comment fences + one helper
(`_attach_mc_returns`) so it deletes cleanly after the comparison; bootstrap path left untouched.

### EARS — Progress (2026-07-01 11:08)
<!-- concepts: dqn-td-target, config-override, ablation-design -->
Extending the mc-target comparison to the oxides sinter/calcine/sinter_calcine scenarios. Chose a
CLI override `--dqn-target-mode {bootstrap,mc}` (mirrors the existing `--dqn-augment-permutations`
cfg-override pattern) instead of duplicating the large 80-element configs — one flag covers every
scenario, keeps it removable, and lets the same config drive both A/B arms.

### EARS — Progress (2026-07-02 13:18)
<!-- concepts: method-comparison, reward-to-temperature, oxides-sinter-calcine -->
Wrote scripts/baselines/compare_temperatures.py — temperature-axis analogue of the reference
compare_all_methods.py, for RL vs GA vs BO on sinter/calcine/sinter_calcine. Key insight: all three
methods score with the same reward engine (direction:min, k:0, weight:1, scale:1), so
temperature = -reward uniformly (combined task reward = -(T_sinter+T_calcine) => bar = sum). No need
for per-task obj_* columns; the baselines' generated.csv only has formula/reward/dp_mean/dp_std.
CLI uses repeatable --run METHOD:TASK:PATH triples (robust to arbitrary run dir names).

### EARS — Session Start (2026-07-06 11:11)
<!-- concepts: baseline-comparison, plotting, rl-matdesign -->
- Task: Plot a combined sinter/calcine/sinter_calcine × DQN/A2C/BO/GA reward comparison in one figure.
- Why: User wants a single cross-scenario, cross-method comparison figure; current compare_methods.py only handles one scenario per call.

### EARS — Progress (2026-07-06 11:17)
<!-- concepts: baseline-comparison, plotting -->
- Added scripts/baselines/compare_scenarios.py: cross-scenario grouped-bar
  comparison (M scenarios x N methods in one figure). --run takes SCENARIO:METHOD:PATH.
- Default bar metric = best reward, matching compare_methods.py's ax2 bar panel;
  --metric {best,topk,mean} switches. Writes scenario_comparison_summary.csv (one
  row per scenario x method) + scenario_comparison.png.
- Note: sinter/calcine runs don't exist yet under runs/; script is data-agnostic,
  user supplies paths once runs finish.

### EARS — Progress (2026-07-06 17:34)
<!-- concepts: design-space-visualization, env-sampling, pca, constraint-chains -->
Building a GENERAL design-space PCA script (scripts/plot_design_space.py) for the
oxides sinter/calcine/sinter_calcine scenarios (and any config). Grey = whole valid
design space sampled by random rollouts through the real env + constraint chain
(reused run_experiment.build_env with a DummyPredictor — only need env+constraints,
not rewards). Verified: oxides_sinter env = integer_ratio, 78 species, digits 0-9,
O reserved last, smact_charge + pauling_en; ~53ms/rollout (smact cost). Overlays one
or more generated.csv (one color each), formula column auto-detected, projected into
PCA fit on the design space. Next: simplify the messy header-detection in load_generated,
then smoke-test end-to-end.

### EARS — Progress (2026-07-06 17:47)
<!-- concepts: design-space-visualization, constraint-filters, ux-defaults -->
User clarified "whole design space" = full combinatorial space, not the SMACT/EN-valid
subset. Added --chemical-checks flag (default OFF) to plot_design_space.py: default now
strips smact_charge + pauling_en (keeps structural last_step_element / O-last) so grey
background samples the WHOLE design space fast (~instant vs ~50ms/pt). Opt-in restores
chemical validity filtering. Wiring the flag through main() next + re-test.

### EARS — Progress (2026-07-07 17:23)
<!-- concepts: design-space-plotting, sys-path-portability, env-typing -->
Making `scripts/plot_design_space.py` work across all scenarios (ooh=fraction,
lips_sse=multi_group, oxides_sinter/calcine=integer_ratio). Root cause of the
user's `ModuleNotFoundError: run_experiment` was a copied-out script that
couldn't see the repo's `src/` and `scripts/`. Two of three env types
(fraction, multi_group) fall into the env-rollout branch that imports
`run_experiment.{load_config,build_env}`; only integer_ratio uses the fast
structural sampler. And `featurize_formula` is imported unconditionally, so the
repo must always be importable. Replaced the fragile `parents[1]` assumption
with `_find_repo_root()`: honors `--repo-root` / `$RL_MATDESIGN_REPO`, then
walks up from `__file__` and CWD looking for src/rl_matdesign +
scripts/run_experiment.py. Still need to add the `--repo-root` argparse arg.

### EARS — Progress (2026-07-07 18:23)
<!-- concepts: config-driven-resolution, phase-constraints, design-space-expansion -->
- Task: make fraction-grid resolution fully YAML-driven so changing the step (e.g. OOH 0.05→0.01) needs no code edits, then add a finer OOH config to grow the design space ~10³×.
- Key discovery: `phase_sampler.py` hardcoded the phase thresholds as integer units assuming `total_units=20` (literal `4` dopant budget, `15` primary min). A config-only `total_units` bump would silently corrupt chemistry (0.04/0.15 instead of 0.25/0.75). Root blocker to "YAML-only step changes".
- Fix: derive `_max_dopant_units = ceil(0.25*total_units)-1` and `_primary_min_units = round(0.75*total_units)`; byte-identical at total=20. Registry now passes `total_units=env._total_units` (was defaulting to 20). Added `fraction_step` single-knob auto-grid in `run_experiment.py` (`_resolve_fraction_grid` / `_fractions_from_step`), opt-in so existing configs unchanged.
- Insight for later: OOH reward is a *local* adsorption energy — 0.01 global composition changes may be invisible to the predictor, so nominal design-space growth (~10³×) overstates predictor-distinguishable gains. Finer grid = amount-tuning within known phases, not new chemistry.

### EARS — Error→Fix (2026-07-08)
<!-- concepts: phase-constraints, config-driven-resolution, forward-feasibility-pruning -->
- Bug: at total_units=100 the ooh_phase filter walked episodes into dead ends
  (e.g. `La0.15 Ni0.51 Dy0.14`: dopants=29 units > 24 budget) -> "No valid actions".
- Root cause: THREE hardcoded `total_units=20` assumptions in phase_sampler.py, not
  one. Beyond the threshold literals (4, 15), `filter_actions` line 144 did
  `int(round(float(comp_str) * 20))` to convert a candidate fraction to units — at
  tu=100 "0.14" became round(0.14*20)=3 units instead of 14, so forward-pruning
  operated on corrupted unit values and let infeasible actions through.
- Fix: `* 20` -> `* self._total_units`. Lesson: when de-hardcoding a resolution
  constant, grep the WHOLE module for the magic number — thresholds AND unit
  conversions. Verified: rollouts at 0.05 and 0.01 now give 0 structural/phase
  invalids; fixed-element-set valid patterns 5 -> 12650 (~2500x).

### EARS — Progress (2026-07-08 10:58)
<!-- concepts: design-space-plotting, pca-outlier-view-clipping -->
plot_design_space.py: a handful of far-flung grey design-space points (out of
5M) blow out the PCA axis range (PC2 to ~800), compressing all method
candidates into an indistinguishable dot near origin. Fix = clip the *view*,
not the data: keep PCA fit on full cloud (axes stay comparable), then set
xlim/ylim to a central percentile (--clip-percentile, default 99.5) of the grey
cloud, expanded to always include every generated point so no method drops out
of frame. Avoids refitting PCA on a filtered set (which would move the axes).

### EARS — Progress (2026-07-09 16:58)
<!-- concepts: matplotlib-degenerate-inputs, baseline-comparison-plots -->
Fixed empty dist_<task>.png in scripts/baselines/compare_temperatures.py (plot_task).
Root cause: single-candidate generated.csv → degenerate plot inputs.
(1) hist bins = linspace(min,max,40) collapse to zero width when min==max → invisible bars;
padded lo/hi when hi<=lo. (2) CDF used plot(xs, linspace(0,1,n)) → a lone point at y=0
with line style draws nothing; switched to empirical CDF ys=arange(1,n+1)/n with
marker="o" + steps-post and ax.set_ylim(0,1.05). Now one candidate shows as a spike + dot.
Note: the real cause of one-row generated.csv is deterministic greedy generation collapsing
under dedup — raise --gen-temperature (DQN) or --pg-gen-stochastic (PG) to get real spread.

### EARS — Session Start (2026-07-13 10:21)
<!-- concepts: rl-matdesign-visualization, dqn-target-modes -->
- Task: Debug why scripts/plot_design_space.py fails on OOH catalyst generated.csv (after explaining MC-vs-bootstrap sinter results).
- Why: Visualize design-space coverage of generated candidates across scenarios for method comparison figures.

### EARS — Progress (2026-07-13 12:00)
<!-- concepts: rl-matdesign-visualization, design-space-sampling -->
- Diagnosed user's "plot_design_space.py never stops" on GPU box: OOH fraction env has no fast sampler, so --n-region 500000 means 500k env rollouts at ~40/s (~3.5h) + Magpie featurization; also `--out figures` (a dir) would crash savefig at the end.
- Root perf difference vs pick_ood_points.py (45 min for 750k): property_benchmark *enumerates* the region with integer combinatorics + check_primary_phase pruning (739,900 valid comps in seconds); plot_design_space pays a 5-step rollout with allowed_actions() rebuilding ~450 one-hot numpy pairs per step, per grey point.
- Earlier finding (memory saved): OOH formulas missing the O2H1 suffix featurize silently but project ~1000σ outside the PCA cloud, squashing the view.
- Now implementing: --sampler {auto,rollout,enumerate} in plot_design_space.py; enumerate = pick_ood_points-style exhaustive grid enumeration honoring ooh_phase/target_phases, then uniform subsample.

### EARS — Stuck check (2026-07-13 12:01)
<!-- concepts: design-space-sampling -->
Not stuck — sequential planned edits adding --sampler enumerate to plot_design_space.py (docstring, enumerator helpers, argparse wiring next).

### EARS — Stuck check (2026-07-13 13:51)
<!-- concepts: design-space-sampling, multi-group-env -->
Not stuck — extending --sampler enumerate to multi_group configs (LiPS) via exhaustive DFS over the env action tree with terminal_comp_key dedup; dispatch wiring + tests next.

### EARS — Progress (2026-07-13 13:59)
<!-- concepts: design-space-sampling, multi-group-env, sse-builder -->
- DFS enumerate for multi_group works: full lips_sse region = 66,690 unique compositions (316,080 tree paths, ~2 min).
- Discovery: for builder-backed configs (lips_sse `builder: sse`), env.terminal_formula emits raw picks with pseudo-elements (O_a/O_b, no Li/P/S/Br) — unparseable by pymatgen → hash-fallback features → grey cloud garbage vs generated.csv's built formulas. Pre-existing bug in the rollout branch too.
- Fix: _make_formula_fn routes terminals through builder.composition_formula (registry.resolve_builder); builder-infeasible compositions (Li out of range etc.) dropped from the cloud; graceful fallback + warning when base_poscar missing (fu is lazily read; explicit formula_units bypasses it).

### EARS — Session Start (2026-07-24 17:27)
<!-- concepts: rl-matdesign-visualization, baseline-comparison -->
- Task: make compare_methods.py plot methods in the order the --run flags were given instead of ranking them by best reward.
- Why: user wants figure panels to line up with the method order they intend for the paper/report, not a data-dependent ranking.

### EARS — Progress (2026-07-28 15:15)
<!-- concepts: method-comparison-instrumentation, predictor-cost-accounting -->
- Task: make DQN(bootstrap) / DQN(mc) / A2C comparable on *total* cost including
  the reward-model call, with timing recorded on the GPU box and figures plotted
  later from the saved files.
- Key finding: the whole RL pipeline had ZERO wall-clock instrumentation and no
  predictor-call counter. The only counter in the repo is
  `baselines/_common.score_composition` (BO/GA), which the RL path never touches.
- Design decision: instrument by wrapping the *predictor object* once, right
  after `build_predictor`, rather than threading timers through env/training.
  Justification: every training reward funnels through the `reward_fn` /
  `mg_reward_fn` closures in `build_env`, and the envs only call them at the
  terminal step — so one wrapper covers all 3 env types x all 3 methods x all
  phases. `PredictorTimer.__getattr__` delegation is load-bearing: run_experiment
  reads `predictor._cache` for DQN checkpointing and generate_candidates probes
  `predict_raw` / `per_objective_stats` / `check_phase`.
- `n_unique` is counted against the wrapper's OWN key set, not the predictor's
  internal cache — the three predictors cache under different attribute names
  (`_cache` vs `_stats_cache`) and `dummy` doesn't cache at all.
- Confounder to remember: `mc` is a DQN *ablation* (`--dqn-target-mode`), not a
  4th method; and configured episode budgets are asymmetric (oxides_sinter: DQN
  51000 eps vs A2C 7500). Resolution = plot best-reward-so-far vs wall-clock and
  vs cumulative predictor calls, which is budget-agnostic.
- Bug found en route: `run_seeds.py` passes `--seed`, which `run_experiment.py`
  does not define (only `--dp-seed`/`--train-seed`/`--gen-seed`) and which is not
  an unambiguous prefix — so every seed subprocess has been failing, silently
  swallowed as a `[WARN]`.

### EARS — Stuck check (2026-07-28 15:16)
<!-- concepts: method-comparison-instrumentation -->
Not stuck — sequential planned edits to run_experiment.py (imports, t_start,
predictor wrap; phase timers around train/generate and timing.json write next).

### EARS — Progress (2026-07-28 15:30)
<!-- concepts: method-comparison-instrumentation, predictor-cost-accounting, phase-timing -->
Implementation landed and verified (220 passed / 1 pre-existing lips failure).
- `PredictorTimer.__getattr__` delegation verified against the two real consumers:
  `getattr(predictor,"_cache")` returns the *inner* dict so DQN checkpoint
  mutation still writes through, and `hasattr(wrapper,"predict_raw")` is False
  when the inner predictor lacks it (generate_candidates branches on that).
- Phase-split gotcha: DQN's warmup runs INSIDE `train_dqn_online`, so
  `phases_s["warmup"]` was empty for DQN and populated for PG — exactly backwards
  from what matters, since DQN warmup pays a real predictor call per episode and
  PG warmup pays none (`_fit_scaler_from_warmup` neutralises reward_fn). Fixed by
  reconstructing warmup duration from the `warmup_end` mark minus the recorded
  train-phase start, then subtracting it out of `train`.
- `s_to_90pct_of_best` must interpolate along first->final best, not multiply:
  rewards are routinely negative here (negated overpotentials/energies), so
  `0.9 * -3.0` would mean *better* than the target.
- zsh gotcha while smoke-testing: `set -- $spec` does no word splitting in zsh,
  so the loop passed empty args and every run exited 2. Ran the three arms as
  separate commands instead.

### EARS — Progress (2026-07-28 17:33)
<!-- concepts: ooh-adsorbate-frames, deepmd-batch-semantics, predictor-cost-accounting -->
- Task: add a config option to choose which OOH adsorbate intermediates get built;
  user's actual need is the BARE parent slab (no O*/OH*/OOH* at all).
- Major discovery: two of the three frames were already dead weight. All three
  frames are packed into ONE dp.eval batch (dp_predictor.py:416-422), then
  pick_scalar (utils/dp_eval.py:81-89) does `np.asarray(res).reshape(-1)[output_index]`.
  The batch is frame-major and every ooh config leaves output_index at 0, so only
  the O* frame's value is ever read — OH*/OOH* are built, optionally relaxed,
  evaluated, then discarded. DeepMD scores frames independently, so they don't
  even influence the O* number. Cost today = 3N frames + 3*N*M single-frame evals
  for N*M consumed values.
- Also confirmed there is NO thermodynamic overpotential anywhere: no 1.23 V, no
  ZPE/TS terms, no dG cycle. The DeepProperty head emits the number directly.
  So dropping frames changes *which structure the model sees*, not a formula.
- Design decision: "bare" is the EMPTY list, never a member of the adsorbates
  list. Every frame in a batch must have equal atom count (checked at :382-395);
  an adsorbate frame is nat_slab+3, a bare one is nat_slab. Making them mutually
  exclusive keeps that invariant impossible to violate from YAML.
- Cache hazard to remember: OOHCatalystPredictor._comp_key is composition-only and
  already documented as stale-prone across output_index. adsorbates makes it worse
  — a dp_cache restored from a checkpoint would silently serve 3-adsorbate values
  to a bare run. Fix = prefix the key with an (adsorbates, output_index)
  fingerprint so old keys miss (cold cache) instead of returning wrong rewards.
- Pre-existing bug found in the same function: the debug_dir path rebuilds the
  frames with the SAME rng (:470-481), so dumped POSCARs are not the frames that
  were evaluated, and merely setting debug_dir shifts the random stream for every
  later config. Fixing by returning the built frames from the builder.

### EARS — Stuck check (2026-07-28 17:34)
<!-- concepts: ooh-adsorbate-frames -->
Not stuck — sequential planned edits to dp_predictor.py (normalizer, DPConfig field,
frame-builder loop, return signature). Debug-dump call site and _maybe_dump_frames
mode names next.

### EARS — Stuck (2026-07-28 18:37)
<!-- concepts: dpa4-sezm-descriptor, deepmd-type-embedding, ooh-adsorbate-frames -->
- Context: user's DPA-4 (sezm) OOH property model crashes in
  `torch.embedding(self.adam_type_embedding, atype)` with a CUDA device-side
  assert, i.e. an out-of-range index in the type embedding.
- Goal: find which index is out of range and fix the input we hand DeepMD.
- Ruled out: the `-1` ghost-atom masking. The user reran with `adsorbates: []`,
  which builds a bare slab with NO masked atoms, and it fails identically.
- Hypothesis 2 (type map): dp_predictor builds atom_types from ASE periodic-table
  order (`_periodic_index`, index = Z-1) instead of the model's own
  `get_type_map()`. The sibling StructureScorePredictor does it correctly
  (structure_score.py:508-509) and eval_property_ensemble even validates
  (dp_eval.py:165-170) — the OOH path forks and skips that. BUT the user reports
  dpa3 and dpa4 share a type_map, and dpa3 worked, which weakens this.
- Unexplored and now the leading suspect: `extended_atype` in
  sezm.py:1470 is the EXTENDED (ghost-padded) type array. DeepMD pads ghost atoms
  with -1, and sezm_nn/embedding.py:146 does a raw torch.embedding with no clamp.
  That -1 would be independent of anything we pass. Could mean DPA-4 needs
  different eval kwargs (mixed_type?) rather than a different type array.
- Lesson: stop hypothesising remotely. A CUDA assert is asynchronous and names the
  wrong line; running the same call with CUDA_VISIBLE_DEVICES="" turns it into a
  Python IndexError naming the actual offending index. Ask for that FIRST next
  time instead of reasoning from the traceback.

### EARS — Session Start / Progress (2026-07-29 10:15)
<!-- concepts: rl-benchmarking, dataviz, experiment-hygiene -->
- Task: plot method comparison (DQN-bootstrap / DQN-MC / A2C) at matched sampling
  budgets and matched target property, plus a cost-vs-budget comparison, from a
  27-run sinter/calcine/sinter+calcine sweep the user shipped as compare_time.tar.bz2.
- Why: decide which RL arm is worth the wall-clock for the oxide temperature task.
- Key framing correction from the user: reward is `-T`. Temperature is a positive
  physical quantity and we want the LOWEST one, so every figure must be drawn on
  the positive-T axis with "lower is better", not on raw reward.
  → added `--minimize` to compare_methods.py rather than pre-negating the CSVs;
  ranking still happens on reward internally so the winner can't flip, and the
  summary CSV renames `*_reward` → `*_objective` so a minimized table can't be
  misread as a maximized one.
- Discovery (data hygiene, matters more than the plots): the sweep directory names
  are NOT trustworthy. `calcine_*_eps_2500` and `calcine_*_eps_7500` hold identical
  configs and identical predictor-call counts — the same run twice. a2c calcine is
  12700 episodes in BOTH. Only sinter and sinter_calcine label their budgets
  correctly.
  → compare_budget_cost.py derives the x-axis budget from run_config.json, never
  from the directory name, and warns on duplicate budgets per method. A mislabelled
  sweep then shows as two stacked points instead of a fake trend.
- Discovery: all three `dqn_eps_45000` arms are incomplete (run_config.json only,
  no timing.json/generated.csv). The 45k panels are 2/3 methods and say so in the title.
- Discovery: at 45k episodes generation collapses — 1-6 unique candidates out of
  1000-7500 generation episodes for every method. The distribution panel is
  honestly degenerate there; n= is annotated on every panel so it can't be missed.
- Discovery worth a follow-up: DQN(bootstrap) costs ~8x DQN(MC) in wall-clock at
  the same episode count (sinter 7500: 6.1 h vs 0.74 h) and the split panel shows
  it is nearly all RL overhead, not predictor time. The bootstrap target evaluates
  Q over `next_allowed` actions, which is ~80 elements x digits wide in the oxide env.

### EARS — Progress (2026-07-29 10:47)
<!-- concepts: dataviz, user-feedback -->
- User rejected my redesigned comparison figure: "very hard to read compared to
  the last version." Asked which version + scope rather than guessing; they chose
  the ORIGINAL repo style (single-hue violins + green vertical bar chart) and said
  the 4-panel budget_cost figures are fine.
- Reverted compare_methods.py's plotting block to the committed style. Kept only
  the parts that were about correctness, not taste: the `--minimize` axis flip,
  `--y-label`, run-directory input, best_formula in the summary CSV.
- Dropped from compare_methods.py: per-method colours, jittered strip, hollow
  best-marker, horizontal lollipop, the n>=12 violin guard, `--series-color`.
  Colour pinning stays in compare_budget_cost.py, which the user kept.
- Kept one addition on purpose: n= now rides in the x tick label ("A2C\nn=21")
  instead of as a floating annotation. Candidate counts differ 300x at a fixed
  budget because generated.csv is deduplicated, so a violin's width is not
  comparable across methods without it — and a tick label costs no clutter.
- Lesson: I redesigned a figure the repo already had a house style for. The
  --minimize axis flip was the actual ask; the restyling was unrequested scope
  I added on top, and it was the part that failed. Change what was asked, keep
  the surrounding conventions.

### EARS — Progress (2026-07-29 11:49)
<!-- concepts: policy-gradient, a2c-entropy-collapse, rl-diagnostics -->
- Diagnosed WHY A2C degrades with budget on the oxide benchmark, from
  training_log.csv rather than by guessing. Root cause is three compounding bugs
  in train_pg (src/rl_matdesign/training.py):
  1. advantages never normalised (training.py:977) — raw returns are 400-700 K, so
     the actor term is O(hundreds) while the entropy bonus is 0.1*5.6 = 0.56. The
     entropy term is drowned by ~2 orders of magnitude.
  2. entropy coef is a constant with no feedback, so collapse timing is set by
     NUMBER OF UPDATES, not by budget. 3000 updates = 6x the collapse pressure of
     500 at identical YAML.
  3. repeat_penalty is a no-op at this reward scale: 0.1*ln(1+4472) = 0.84 against
     returns of ~436, i.e. 0.2%.
- Signature evidence: mean return improves the whole run (-695 -> -435) while
  best-so-far FREEZES at iter 750/3000 and unique_comps_seen goes 3635 -> 3661 in
  the last 33,750 episodes. calcine_a2c_45000 ends at entropy 0.00 with one
  composition sampled 31,843 times out of 45,200 episodes.
- Framing that made it click: A2C maximises the MEAN of its sampled distribution;
  materials discovery wants the MINIMUM of the tail. Those agree while the policy
  is broad and diverge completely once it sharpens. Worth reusing for any
  generative-design-via-RL argument.
- Confound found in the sweep itself: A2C 2500/7500 used pg_batch_eps=25 but 45000
  used 15, so the 45k arm did 67% more updates per episode and collapsed ~40%
  EARLIER in episode terms. DQN's sweep was clean (grad_steps_per_ep=5 throughout).
  "More episodes made it worse" was not attributable to budget alone.
- User direction on the fix: no on/off flags, no compatibility branch — normalise
  unconditionally and delete the wrong path. One tunable value only
  (pg_entropy_min), mirroring dqn_eps_min. Entropy floor expressed as a FRACTION
  of ln|A|, not absolute nats, because |A| is ~268 for the 80-element oxide env
  but much smaller for OOH — an absolute floor would not port across scenarios.

### EARS — Progress (2026-07-29 11:59)
<!-- concepts: testing, a2c-entropy-collapse -->
- Implemented the A2C fix in src/rl_matdesign/training.py: _episode_pg_terms now
  returns raw components (logp, advantage, entropy, max_entropy, critic_loss)
  instead of a finished actor loss. Folding advantage into the loss inside the
  per-episode helper was the structural reason batch-level normalisation was
  impossible — worth remembering as a general shape: if you want a batch-level
  statistic, the per-item helper must not pre-reduce.
- Extracted entropy_coef_update() as a module-level pure function rather than
  leaving the controller inline in the training loop, purely so it is unit
  testable. Inline controllers are untestable without running training.
- Dead end worth recording: my first controller test asserted h > floor*0.8 after
  60 steps and failed at h=0.206. The controller HAD arrested the collapse — the
  threshold was an arbitrary number I made up. Rewrote it as an A/B: run the same
  toy dynamics with floor=0 (collapses to exactly 0.0) vs floor=0.3 (settles
  >0.15). Lesson: when a test needs a magic constant, that usually means the
  assertion should be a comparison against a baseline instead.
- max_entropy is per-step ln(len(allowed)), not a global constant, because the env
  prunes infeasible actions so |A| varies within an episode.

### EARS — Progress (2026-07-29 12:55)
<!-- concepts: a2c-entropy-collapse, verification-design -->
- Verified the A2C fix on the real oxide scenario, not just unit tests.
- Decisive number for the original bug: adv_std_raw logs 127 -> 28 over training.
  Advantages were O(100) while the entropy bonus was pg_entropy_coef*H = 0.01*5.6
  = 0.056. ~1000x mismatch, which is why the entropy term could not hold the
  policy open. After standardisation advantages are O(1) and the coefficient is
  comparable by construction.
- Verification design worth reusing: I could NOT reproduce a full collapse on the
  laptop (2000 episodes only got entropy_norm down to 0.402, above the 0.3 floor,
  so floor-on and floor-off came out BIT-IDENTICAL). Rather than claim success
  from a null result, I ran a third arm with pg_entropy_min raised to 0.75 —
  above the observed entropy — to force the controller to engage. That showed the
  closed loop: entropy 0.641 -> coef_eff 0.01 -> 0.62 (62x base) -> entropy back
  to 0.843 -> coef_eff decays to base. Lesson: when the failure needs more compute
  than you have, move the THRESHOLD to meet the system instead of concluding from
  a run where nothing happened.
- Honest gap: the default pg_entropy_min=0.3 is therefore untested against a real
  45k collapse. It may need raising when the benchmark is re-run.

### EARS — Progress (2026-07-29 15:13)
<!-- concepts: logging-granularity, a2c-entropy-collapse, method-comparison -->
- Discovered an asymmetry that makes the DQN-vs-A2C training-reward comparison
  invalid as logged: DQN writes one `dqn_train` row per *episode* (6500 rows at
  the 7500 budget), while PG writes one `pg_train` row per *iteration* — 300 rows
  for 7500 episodes, each holding only `mean_return_raw` over the 25-episode batch.
- Why it matters beyond plotting: the batch mean is exactly the statistic A2C is
  optimising, and it kept improving (-695 -> -435) while the *best* candidate
  froze. So logging only the mean makes the failure mode invisible in the log —
  you cannot see the tail thin out, which is the thing materials discovery cares
  about.
- Fix: emit a `pg_episode` row per sampled episode in `train_pg`, reusing existing
  column names (`return`, `return_raw`, `repeat_penalty`, `visit_count_before`,
  `terminal_comp_key`) so `MetricsLogger.to_csv`'s key-union needs no new columns
  and old readers that filter on `phase` are unaffected.
- The 27 archived benchmark runs predate this, so their A2C arms only have batch
  means. Any plot over that data must label the two granularities differently
  rather than silently mixing 300 means with 6500 raw samples.

### EARS — Progress (2026-07-29 15:31)
<!-- concepts: logging-semantics, method-comparison, discounted-return -->
- Found a genuine apples-to-oranges bug while answering "why does A2C look better
  in training but worse in generation?". The two loggers record DIFFERENT
  QUANTITIES under the same column name `return`:
    * DQN (training.py:657): `episode_reward = env.path[-1].reward` — undiscounted
      TERMINAL reward, i.e. the actual temperature.
    * PG  (training.py:1272): `mean_return_raw` = mean of `returns[0]` — the
      DISCOUNTED return G_0 = gamma^(n-1) * r_T.
- With gamma=0.9 and n_components=5, gamma^4 = 0.6561. So A2C's logged "437 K" is
  really 437/0.6561 = 666 K. That reconciles exactly with its generation best of
  649 K — there was never a training/generation contradiction, only a unit error.
- My compare_training_rewards.py figure put both on a shared y-axis, which made
  A2C look ~100 K better than DQN when it is in fact worse. Caught only because
  the training-vs-generation gap (216 K for A2C vs 19 K for DQN) was too large to
  be explained by any plausible mechanism — the discrepancy was the clue, not a
  finding.
- Ruled out first, in order: constraint mismatch (`constrain_training: True` for
  both, so train and generate search the same space), policy drift after the best
  iteration (batch means were flat at ~437 for the final 2500 iters), and
  generation decode mode (both use gen_temperature=1.0 softmax sampling, and PG
  generation is the same softmax-over-allowed as the training rollout). Only after
  all three failed did I check what the column actually meant.
- Lesson: when two logs share a column NAME, verify they share a DEFINITION before
  plotting them on one axis. Grep for every assignment to the column
  (`grep -n '"return"'` found 3 sites, 2 semantics) rather than trusting the header.
- Fix: `pg_episode` rows now carry an explicit `terminal_reward` column so no
  reader has to re-derive gamma from run_config.json.

### EARS — Progress (2026-07-29 16:23)
<!-- concepts: logging-granularity, budget-accounting, method-comparison -->
- A user question ("why does the 45k MC panel only show 20,000 eps?") surfaced two
  separate things behind one confusing label:
    * 20,000 was MY scatter thinning (--max-points default). The best-so-far curve
      always used all 44,000; only the cloud was thinned. Raised the default to
      60,000 so the largest arm draws in full, and reordered the panel title to
      state the true point count FIRST — "44,000 pts (per episode)" — because
      "20,000 of 44,000" reads as missing data.
    * 44,000 != 45,000 because `dqn_warmup_eps: 1000` is NOT LOGGED. train_dqn_online
      only emits `dqn_train` rows for the `dqn_num_train_eps` loop.
- The warmup gap is the substantive one. DQN warmup calls _rollout_random_episode,
  which goes through env.step -> reward_fn -> predictor: 1,000 real predictor calls
  that appear nowhere in training_log.csv. At the 2,500 budget that is 40% of the
  whole budget invisible, and it biases best-so-far curves and any cost-to-best
  claim read off the log.
- Asymmetry worth remembering: PG warmup is FREE. _fit_scaler_from_warmup
  temporarily replaces reward_fn with a no-op (training.py:846), so pg warmup pays
  zero predictor calls and has no rewards to log. DQN warmup pays full price. So
  "warmup_eps: 1000" means completely different things for the two methods, and
  only DQN's belongs on the reward axis.
- Fix: emit `phase="dqn_warmup"` rows, and have compare_training_rewards.py prepend
  them to the dqn_train rows with a continuous re-indexed episode axis (warmup
  1..1000, then training 1001..45000) so the x axis is the true cumulative budget.

### EARS — Progress (2026-07-29 17:20)
<!-- concepts: csv-schema-evolution, resume-safety, logging-granularity -->
- Caught a data-corruption bug that MY OWN change introduced, before it ever ran.
  Adding `phase="dqn_warmup"` rows changed which row is `metrics.rows[0]`, and
  `RunMetrics.to_csv` seeded its DictWriter fieldnames from exactly that row:
      fieldnames = list(self.rows[0].keys())
  A fresh DQN run now opens with a dqn_warmup row (6 keys), but a run resumed with
  --resume-training SKIPS warmup (training.py:553 takes the resume_state branch, so
  warmup_rows stays empty) and opens with a dqn_train row (18 keys, different
  order). Resume appends with mode="a" and writes no header, so the appended rows
  would land under the original header in a DIFFERENT COLUMN ORDER — silently
  misaligned numbers, no exception, no warning.
- Pre-existing code was safe only by accident: both fresh and resumed runs used to
  open with a dqn_train row, so the orders happened to match.
- Fix: in append mode, read the existing file's header and use THAT as fieldnames;
  add restval="" so a row missing a column writes blank. extrasaction="ignore"
  was already there and now does useful work (drops keys the old header lacks
  instead of shifting every later column).
- Generalisable lesson: any append-mode CSV writer that derives its schema from
  in-memory data is one schema change away from silent corruption. The schema must
  come from the FILE being appended to, not from the rows being written. Worth
  checking anywhere else we append to a CSV.
- How it was found: not by running anything. Tracing "what else depends on row
  order?" after adding rows at the FRONT of the metrics list. The question to ask
  after any insertion at position 0 is "who reads rows[0]?".

### EARS — Progress (2026-07-29 18:00)
<!-- concepts: scope-calibration, sweep-design, budget-confounds -->
- Over-engineered a request and got corrected. User asked for "a bash script to
  submit the CLI commands"; I started building scripts/make_budget_configs.py to
  materialise budget-scaled YAML per (scenario, method, budget). Their actual
  workflow is simpler: edit ONE yaml by hand, run the sweep, repeat per budget.
  Deleted the generator. Second time this session the failure was the same shape —
  adding unrequested machinery on top of the thing that was actually asked for
  (cf. the compare_methods restyling). The ask WAS the deliverable.
- What survived from the over-build, correctly, as COMMENTS rather than code: the
  two config keys that silently invalidate short-budget arms when a 50k-episode
  config is reused at 2.5k.
    * dqn_eps_anneal_eps: ships at 30000. At budget 2500 epsilon only reaches
      1 - 2500/30000 = 0.92, so the DQN arm is ~92% random search. Confirmed in the
      archived runs, which ended at epsilon=0.950 with training bests matching
      random draws. Should be ~60% of dqn_num_train_eps (the reference's 30k/50k).
    * pg_batch_eps: must stay FIXED while pg_num_iters varies. The archived sweep
      used 25 at small budgets and 15 at 45k, confounding budget with collapse rate.
- Also worth stating in the script: budget in PREDICTOR CALLS != budget in episodes.
  DQN pays dqn_warmup_eps real calls, PG's warmup pays zero. Matching on total
  episodes hands DQN ~1000 fewer paid evaluations than PG at the same nominal budget.
- Lesson: when the user's process is manual-by-choice, encode the knowledge as
  warnings at the point of use, not as automation that takes the choice away.

### EARS — Progress (2026-07-29 18:27)
<!-- concepts: scope-calibration, relative-path-configs, sweep-design -->
- Third time this session I added machinery the user did not ask for, and the
  correction each time was the same: deliver the literal ask. Here they wanted "a
  series of CLI commands with 10 seeds" and I built config-dir resolution, a
  WORK_DIR cd-shim, absolute-path normalisation and a job-slot limiter. Their
  actual setup already works: they run rl-matdesign from a directory that has the
  yaml and models laid out relatively, so none of it was needed.
- The cd-shim did come from a REAL failure though, worth recording: running the
  sweep from outside the repo made all 6 smoke runs die with
  FileNotFoundError: 'models/sinter_calcine/optimal_sinter_RF.joblib'. The
  scenario configs name models by RELATIVE path, so cwd is load-bearing. That is a
  genuine constraint on where these runs can be launched from — it just happens
  not to be the user's problem, because their working dir already satisfies it.
- Worth remembering: relative model paths in config files make cwd part of the
  contract. Anything that launches runs on the user's behalf either has to
  preserve cwd or resolve the paths, and only running it for real surfaces it —
  the dry run passed cleanly and told me nothing.
- Process lesson (repeat of the compare_methods restyle and the budget-config
  generator): when the user describes their workflow, build to THAT, not to the
  generalised version of it. Ask what their working directory looks like before
  assuming it needs fixing.

### EARS — Progress (2026-07-30 09:30)
<!-- concepts: config-precedence, run-metadata, verification-by-testing -->
- Writing a budget-config checker surfaced a real metadata bug in
  run_experiment.py. run_config.json was built as:
      run_config = {"config_file":..., "method": method, ...seeds..., **cfg}
  with **cfg spread LAST, so a YAML `method: dqn` OVERWROTE the resolved method
  whenever --method selected a different arm. An A2C run recorded method="dqn"
  while correctly writing policy.pt and value_net.pt. Same hazard for
  train_seed/dp_seed/gen_seed if a config defines them.
- Newly exposed by the workflow I had just recommended: selecting the arm with
  --method against the shared oxides_<scen>.yaml (which pins method: dqn at line
  143). The archived a2c runs were unaffected because they used oxides_*_a2c.yaml,
  whose `method:` already said a2c. So the bug was latent until the configs and the
  CLI disagreed.
- Fix: spread **cfg FIRST so resolved runtime values win. Precedence rule worth
  keeping: run_config.json is meant to record WHAT RAN, so anything computed at
  runtime must override the file it came from, never the reverse.
- timing.json was correct throughout (t.get("method") == "a2c"), which is what let
  me detect it. Two independent records of the same fact caught a bug neither would
  have caught alone — the checker now cross-checks them and flags disagreement, so
  existing affected runs are identifiable rather than silently mislabelled.
- Found only by running the checker against REAL run dirs. Reading the code would
  not have flagged the dict-spread order; the false-positive triage did.

### EARS — Progress (2026-07-30 09:40)
<!-- concepts: in-flight-verification, run-metadata, config-precedence -->
- Requirement shift: the checker must work on runs that are STILL RUNNING, so it
  can only rely on run_config.json. That file is written early (right after
  os.makedirs, before training), while training_log.csv / generated.csv / qnet.pt /
  policy.pt / timing.json all appear later or at the end.
- Consequence for the method cross-check: for an in-flight run there is nothing to
  corroborate run_config.json against, and run_config's `method` is exactly the
  field that was wrong before commit 14790cf (YAML `method: dqn` clobbered the
  --method arm). So jobs launched with the old code are mislabelled AND unverifiable
  by file presence.
- Fallback chosen: the output DIRECTORY NAME. submit_sweep.sh encodes the arm in it
  (sinter_a2c_eps2500_seed7), so comparing dir name against cfg["method"] catches
  the mislabelled case while a run is in flight. Weak evidence, but it is the only
  other independent record of intent, and it is flagged as "(from dir name)" rather
  than presented as ground truth.
- Design rule this reinforces: a verification tool must degrade by CHECKING LESS,
  never by reporting false problems. Missing execution artifacts mean "not finished
  yet" (status), not "broken" (problem). Splitting checks into config-only vs
  execution-dependent is the structure that makes that possible.

### EARS — Session Start (2026-08-04 13:07)
<!-- concepts: budget-benchmark-analysis, dqn-vs-a2c-comparison, submit_sweep-sweep-results -->
- Task: analyze the completed 10-seed submit_sweep.sh benchmark (3 scenarios x 3
  arms x 4 budgets x 10 seeds) shipped as ~/Downloads/compare_time.tar.bz2;
  extracted to scratchpad/compare_time_extract/compare_time/.
- Why: user wants a per-scenario comparison of dqn_bootstrap / dqn_mc / a2c across
  the 2500/5000/10000/20000 budget sweep that was the subject of most of the prior
  session's tooling work (submit_sweep.sh, check_budget_config.py,
  compare_training_rewards.py, compare_timing.py all exist for exactly this).
- Directory also contains older single-seed archived runs (e.g.
  sinter_dqn_eps_7500_temp1, sinter_calcine_mc_eps_45000_temp1_25_batch) mixed in
  alongside the new seed-swept ones (sinter_dqn_bootstrap_eps10000_seed7) — need to
  filter to only the *_seedNN dirs matching the 10-seed sweep for a clean
  apples-to-apples comparison.
- Result: all 360 runs (3 scenario x 3 arm x 4 budget x 10 seed) completed with
  generated.csv present. check_budget_config.py flagged only one class of issue:
  all 120 A2C runs lack pg_episode rows (predate that logging commit) -- so A2C
  training-curve granularity is batch-mean only, but generated.csv (what the
  quality comparison uses) is unaffected. No budget mismatches, no epsilon-anneal
  failures, no gen_epsilon/pg_batch_eps inconsistencies, no generation-diversity
  collapse (n_unique_formula == n_candidates almost everywhere).
- Two-part finding, written up for the user with figures in
  runs/compare/seed_sweep_2026-08-04/:
  1. Quality (best temperature found, mean+-std over 10 seeds): welch t-tests show
     most arm-vs-arm differences at a given (scenario, budget) are NOT significant
     at n=10 -- no arm is a consistent winner. A few budgets are exceptions
     (calcine@5000: bootstrap significantly better than both, p<0.01; sinter@20000:
     mc significantly better than bootstrap, p=0.011).
  2. Cost: DQN(bootstrap) wall-clock is ~10x DQN(mc)/A2C at the SAME budget-in-
     predictor-calls, consistent across all three scenarios and all four budgets
     (e.g. sinter@10000: 495 min vs 46 min vs 58 min). timing.json phase breakdown
     confirms this is 100% in the `train` phase, not `predictor.t_predict_s` (which
     is near-identical across arms, ~250-370s) -- i.e. it's RL-side overhead
     (target-network forward passes for the bootstrap TD max_a' term), not extra
     lab calls. Combined with (1), this means DQN(bootstrap) is currently paying a
     large wall-clock tax for no measurable quality advantage on this benchmark.
  3. Actionable framing given to user: plot best-temp vs actual wall-clock (fig3)
     rather than vs budget -- on that axis DQN(mc) and A2C reach comparable-or-better
     temperatures in the time DQN(bootstrap) needs for its smallest budget.

### EARS — Progress (2026-08-05 09:19)
<!-- concepts: ood-benchmarking, data-split-integrity, active-learning-indexing -->
Repaired the round-4 split in the OOD property benchmark and extended it to 7 rounds.

Discovery (the real bug, not the one I first named): rounds 1,2,3,5,6,7 form a
strictly nested chain where a composition keeps its train/valid side forever.
Round 4 was split independently, so 31 points that are `valid` elsewhere sat in
`iter-4_train.csv` and 32 that are `train` elsewhere sat in `iter-4_valid.csv` —
**287 cross-round side conflicts** in total, and `va_4` shared only ~48% of its
points with neighbouring validation sets. Consequences: (a) round 4's in-dist MAE
is measured on a different population, so it is not comparable along the curve —
visible in prop_v2 as a kink in *opposite directions* per model (DPA3 peaks 14.1,
RF/SVR dip, KRR spikes); (b) a *cumulatively fine-tuned* model has trained on
24/65 of `va_4` (via tr_3) and 26/65 of `va_5` (via tr_4), leakage that
retrain-from-scratch baselines do not have — so the DP reference is optimistically
biased at exactly rounds 4-5.

Key decision: **redistribute rather than renumber.** I first offered drop-round-4 /
absorb-iter-4-forward / minimal-patch, all aimed at *pool* nesting. User asked
"is it possible to redistribute" — better framing. Keeping pool_4 fixed and
re-deriving only the sides from a canonical map built off the conflict-free chain
takes conflicts 287 -> 0 and `va_4 ∩ va_3` 31/61 -> 57/61, without inventing data or
disturbing rounds 5-7. Pool nesting is deliberately NOT restored: under
retrain-from-scratch each round is an independent fit, so pool membership need not
nest — nesting was a side effect of the AL loop, not a requirement. 38 round-4-only
orphans have no canonical answer and are split deterministically (seed 0) to hold
the 20% val fraction. Script: `redistribute_iter4.py`, idempotent, verifies before
writing. Also found + fixed 1 within-round train/valid duplicate in iter-7.

Interpretation trap worth remembering: 299/391 measurements are tagged iter-1 and AL
adds only 12-14 train points/round, so `va_k` stays ~54/69 iter-1 points even at
round 6. The rising in-dist MAE across rounds is **dilution away from the iter-1
distribution, not degradation on new chemistry** — the natural reading of that curve
is backwards.

Dead end / still blocked: user said they appended iter-7 measurements, but
`data/measurements.csv` is byte-identical to my pre-edit backup (md5 a2ba96b5…),
still 398 rows, tags iter-1..iter-6. So round-7 in-dist and round-6 OOD cannot run
yet. Made `load_rounds` skip incomplete rounds loudly instead of KeyError-ing at
`targets[ck]` — a partially-labelled round yields a number that *looks* comparable
but is fit on less data, so silent absorption is the failure mode to avoid.

### EARS — Progress (2026-08-05 09:35)
<!-- concepts: ood-benchmarking, data-split-integrity, defensive-tooling -->
Dataset was replaced wholesale mid-edit (09:20): measurements.csv 398 -> 320 rows,
every split file shrank (iter-1_train 216 -> 170). My iter-4 redistribution from
yesterday was overwritten. Re-ran the diagnostics on the new data before touching
anything — and the new splits are **already clean**: 0 cross-round side conflicts
(was 287), 0 within-round overlap, chain 1,2,3,5,6,7 nested. The regeneration fixed
the assignment problem at source, so the repair is obsolete.

Key defensive lesson: `redistribute_iter4.py --dry-run` on the clean data reported it
would still move 10 orphan compositions, purely to force VAL_FRAC=20% that the new
data (~18%) doesn't use. An idempotent-on-its-own-output script is NOT the same as
safe-to-rerun on different input. Added a guard: refuse when cross-round conflicts
are already 0, `--force` to override. Verified it now no-ops and leaves md5 unchanged.

Round 4 remains off-lineage in *pool membership* (34 orphans; the iter-4 batch enters
pool_4 and vanishes at pool_5). Deliberately left alone — under retrain-from-scratch
each round is an independent fit, so pools need not nest.

Benchmark rerun (prop_v3, 7 models, KRR dropped): in-dist rounds 1-6, OOD rounds 1-5.
Two guards added because DP now carries reference values for rounds no baseline can be
fitted on: (a) `common_rounds()` restricts the degradation summary + bar chart to
rounds every model has — otherwise DP's mean OOD would average over 7 rounds including
the two new low values (6.77, 7.34) against the baselines' 5, and look far stronger
than a like-for-like comparison; (b) plot.py draws DP-only points as open markers so
the absent baseline curve reads as "not run", not "failed".

Planned verification VOID: I intended to check rounds 1,2,3,5,6 reproduce prop_v2
exactly as an integrity check. The dataset changed underneath, so nothing is expected
to reproduce and the check carries no signal.

Still blocked: measurements.csv STILL has no iter-7 rows (user believed they appended;
file went down 78 rows instead). Round-7 in-dist and round-6 OOD cannot run.

### EARS — Progress (2026-08-13 17:02)
<!-- concepts: perovskite-design, config-authoring, generated-csv-formula-column -->
Wrote configs/perovskite_level1.yaml (multi_group env, two 1-slot categorical
groups A_site/B_site over the 73-element pool, site_pick builder, geo_opt with
perovskite_dpa4.ckpt.pt, MGTransformerPredictor FQN property) and
scripts/submit_perovskite_sweep.sh (5-arm sweep: dqn_bootstrap/dqn_mc/a2c via
rl-matdesign CLI + bo/ga via their own scripts, budget as a required numeric
arg forwarded to BO/GA's --budget, RL episode counts still hand-edited in the
YAML per the established submit_sweep.sh convention — deliberately did NOT
build a budget-to-YAML auto-generator, that was explicitly rejected before,
see the 2026-07-29 "scope-calibration" entries above).

Two real bugs caught by actually running things instead of just reading code:
(1) submit_perovskite_sweep.sh's first draft used `declare -A` (bash 4+
associative arrays) — macOS ships bash 3.2 by default (no assoc-array
support), which produced a confusing "unbound variable" error that looked
unrelated to the real cause. Rewrote as a `case` statement, portable
everywhere. (2) Validated configs/perovskite_level1.yaml for real:
`build_env()` + a full random episode against it works (species_set union
size 2, fraction_set union size 73, valid terminal), but
`env.terminal_formula` comes back EMPTY — CategoricalGroup's
`assembled_composition()` only sums values that are `isinstance(val,
(int,float))`; ours are element-symbol strings. That's a documented, expected
limitation (the builder's own `composition_formula` hook is supposed to cover
this, per structure_score.py's docstring — SSESupercellBuilder already
implements it for exactly this reason). Added `composition_formula()` to
SitePickBuilder mirroring sse.py's pattern (reads the template's spectator
atoms, e.g. O, plus each site_map group's picked element at its real site
count) so generated.csv's formula column isn't blank for this scenario.: MGTransformer featurizer gap + generic structure-predictor hook

### EARS — Progress (2026-08-13 16:29)
<!-- concepts: perovskite-design, multi-group-env, mgtransformer-integration, predictor-registry -->
New campaign: ABO3 perovskite level 1 (A-site + B-site each 1 of the same 73-element
pool -> exactly 73*73=5329 candidates, verified). Plan approved at
~/.claude/plans/you-need-to-think-streamed-toucan.md after 3 rounds of user correction:
(1) no lookup-table shortcut for training-time reward — every method (BO/GA/DQN-bootstrap/
DQN-mc/A2C) must call the real DPA4-relax->MGTransformer pipeline for every composition,
same-run result cache (existing `_stats_cache`) is the only memoization, never cross-run;
(2) the missing MGTransformer raw-structure->graph featurizer belongs in ../MGTransformer/
itself, not this repo; (3) the rl-matdesign-side predictor bridge must be generic
(config-driven target/ckpt), reusable for e.g. oxides with a different MGT head, not
perovskite-specific.

Key discovery from reading ../MGTransformer end-to-end: its finetune.py/pretraining.py/
tutorial.ipynb ONLY ever load a pre-built `dft_3d_processed.pt` dataset via
CrystalDataLoader — there is NO code anywhere in that repo that turns a raw POSCAR into
the model's graph input (se3_graph needs x/edge_index/edge_attr/edge_nei_angle/
edge_nei_len; so3_graph needs x/edge_index/edge_attr). `from jarvis.core.graphs import
nearest_neighbor_edges` is imported in utils/dataset.py but never called — the actual
offline preprocessing script that built the dataset was not shipped. Reverse-engineered
the exact field contract by reading models/{mgt,nnutils}.py + models/se3/{utils,layers}.py
+ models/so3/{utils,atoms}.py: edge_attr = raw Cartesian displacement vector (confirmed via
so3/atoms.py's torch.norm + so3/utils.py's raw-vector spherical harmonics use);
edge_nei_len/edge_nei_angle are [N_edges,3] triplet features (3 nearest other bonds per
edge), angle range confirmed [-1,1] via the RBF embedding domain -> these are bond-angle
cosines, not degrees. atom_input_features=92 strongly suggests CGCNN's atom_init.json
table. Real unknowns that can't be recovered from this repo: neighbor cutoff/max_neighbors,
which endpoint's neighbors fill the 3 triplet slots, and the JARVIS-dataset mean/std needed
to un-normalize the output back to eV/atom (decided: don't even try — argmin ranking is
invariant to that fixed affine transform, so report raw model output as an uncalibrated
relative score, never as eV/atom). Plan requires a calibration gate (known compounds
SrTiO3/BaTiO3/CaTiO3/LaFeO3 + hyperparameter sensitivity sweep) before trusting any of it.

Started implementing the rl-matdesign side (independent of the MGTransformer work, can
proceed in parallel): extending structure_score.py so an FQN/registry predictor leaf can
opt into being a **structure** objective (gets built+relaxed ASE Atoms) instead of always
being treated as composition-only, by exposing `predict_structures(atoms_list)->(mean,std)`
— detected via `hasattr`, no new YAML flag. Mirrors the existing optional-method pattern
already used for OOHCatalystPredictor.predict_raw/check_phase. This is what makes the
planned MGTransformerPredictor bridge (not yet written) usable from any structure_score
config, not just perovskite. Renamed the old `is_structure` (which meant "is dp_energy/
dp_property") to `is_dp_backend` to free up `is_structure` for the real semantic meaning
now that it covers three backends (energy/property/structure_fqn) instead of two.

### EARS — Progress (2026-08-13 16:51)
<!-- concepts: mgtransformer-integration, subprocess-bridge, jarvis-tools-api -->
User corrected scope mid-implementation, twice: (1) no local conda env / no
local test execution — everything runs on a separate GPU machine, so all
MGTransformer-side work here is write-only (syntax-checked via `ast.parse`,
never actually run); (2) confirmed jarvis-tools API by WebFetching the real
usnistgov/jarvis source (graphs.py, atoms.py, specie.py) rather than trusting
the earlier subagent's paraphrase — `nearest_neighbor_edges`/
`build_undirected_edgedata`/`Atoms.from_poscar`/`get_node_attributes(...,
atom_features="cgcnn")` all confirmed to exist with exactly the signatures
used. Also fully confirmed (not just inferred) from se3/layers.py +
so3/utils.py source: `edge_attr` is the RAW displacement vector for both
graphs (so3's UpdateConvEqui feeds it raw into `o3.spherical_harmonics`);
`edge_nei_len` is pre-transformed to `-0.75/length` by the featurizer (the
model's edge_embedding does NOT transform it again, unlike the primary
edge_attr which the model transforms internally) — this asymmetry was a guess
in the plan, now verified from actual model forward-pass code.

Also found and understood a red herring: `mgt.py:106` reads
`config_model['text_encoder_num_layers']`, a key genuinely absent from every
shipped `config/*.yml`. Looked scary (would KeyError on model construction)
until checking: it's inside `if pn.endswith("c_proj.weight")` over
`named_parameters()` — this architecture apparently has no such-named layer,
so the branch never executes and the missing key is never touched. Confirmed
via tutorial.ipynb cell 5-7, which loads the YAML as-is and constructs the
model with no patch — so this is the shipped, presumably-working path, not a
bug I need to route around.

Wrote (untested, no local env): MGTransformer/graph_builder.py (featurizer),
predict.py (single-structure inference + MGTPredictor class), serve.py
(persistent stdin/stdout JSON-lines server), calibrate.py (sanity gate on
SrTiO3/BaTiO3/CaTiO3/LaFeO3 across a small grid of the unverified featurizer
hyperparameters — deliberately does NOT hardcode "expected" formation-energy
values, since inventing literature numbers would be a second unverified guess
stacked on the first). Also wrote rl-matdesign's
src/rl_matdesign/predictors/mgtransformer.py (MGTransformerPredictor): talks
to serve.py as a persistent subprocess over JSON lines, one reused scratch
POSCAR path per instance (calls are sequential, no concurrency hazard).
Exposes predict_structures() per the structure_score.py hook added earlier
this session. None of this can be smoke-tested here — the calibration gate
(calibrate.py) and a first real run are both deferred to the user's GPU
machine.

### EARS — Session End (2026-08-13 17:18)
<!-- concepts: perovskite-level1-campaign, mgtransformer-integration, session-wrapup -->
All 12 plan tasks (~/.claude/plans/you-need-to-think-streamed-toucan.md) done
in one session, entirely write-only on the rl-matdesign side (no local conda
env, no local execution — deferred to the user's GPU machine, confirmed
mid-session). Full suite green except the one pre-existing
`test_lips_masking_and_charge_neutrality` flake (confirmed unrelated by
stashing all changes and reproducing it identically on bare HEAD).

Three deliverables, in three different locations, per the user's explicit
repo-boundary corrections:
1. `../MGTransformer/` (separate repo): graph_builder.py, predict.py, serve.py,
   calibrate.py — the missing raw-structure featurizer + inference stack.
   UNTESTED — needs the calibration gate run for real before anyone trusts it.
2. `rl-matdesign` (this repo): structure_score.py's predict_structures hook,
   SitePickBuilder (+composition_formula), MGTransformerPredictor bridge (all
   target-agnostic, reusable beyond perovskite — e.g. oxides with a different
   MGT head, just a YAML change), configs/perovskite_level1.yaml,
   submit_perovskite_sweep.sh (5 arms, real predictor every episode, no
   lookup-table), compare_to_ground_truth.py. Full test coverage on everything
   testable without the real model (fake serve.py subprocess, real
   perovskite.vasp fixture, synthetic compare_to_ground_truth.py fixtures).
3. `../perovskite_ground_truth/` (new standalone project, NOT part of either
   repo): enumerate.py — the one-off brute-force 5,329-candidate ground truth,
   resumable, imports rl-matdesign as a library.

Open items for the user's GPU machine, in order: (1) set `geo_opt.head` in
perovskite_level1.yaml once the DPA4 checkpoint's heads are known; (2) run
calibrate.py — if it fails the sanity gate, fall back to a DPA4-only formation-
energy proxy instead of MGTransformer; (3) run enumerate.py once for the
ground truth table; (4) run submit_perovskite_sweep.sh per budget
(100/250/500/1000), editing dqn_num_train_eps/dqn_eps_anneal_eps/pg_num_iters
by hand each time per the YAML's budget table; (5) compare_to_ground_truth.py
for the final gap-vs-budget figure.

### EARS — Progress (2026-08-13 19:23)
<!-- concepts: perovskite-level1-campaign, sweep-tooling -->
User asked to extend submit_perovskite_sweep.sh to support picking a single
arm (`./submit_perovskite_sweep.sh 100 bo`) alongside the existing -seed
filter, rather than always launching all 5 arms. Added an optional second
positional ARM argument between BUDGET and -seed, defaulting to "all" (5
arms) when omitted -- fully backward compatible with every existing usage
example already given to the user.

### EARS — Progress (2026-08-14 10:39)
<!-- concepts: perovskite-level1-campaign, baseline-scripts -->
User pasted a run_bo.py crash from a remote GPU box: `score_composition`
(scripts/baselines/_common.py:171) did `round(float(v), 6)` over
`comp.items()` and hit a dict value -> TypeError. Root cause: `_common.py`
(BO + GA baselines) predates `MultiGroupEnv` (perovskite ABO3). Single-group
envs' `terminal_cation_fractions()` returns flat `{element: fraction}`, but
`MultiGroupEnv.terminal_cation_fractions()` returns structured
`{group_name: {element: fraction}}` (env_multigroup.py:526-533) — and that
structured dict is exactly what `predictor.predict()` expects for the
perovskite `structure_score`/`site_pick` path (confirmed via
env_multigroup.py:498 and structure_score.py:298's `candidate: Any` passthrough
to the builder), so the fix must keep passing the nested dict through, not
flatten it. Fixed by making the cache-key builder recurse (`_comp_cache_key`)
instead of assuming every composition value is a float. `decode_choices` /
`random_choices` / `terminal_formula` were already fine for MultiGroupEnv —
only the BO/GA cache-key builder was flat-only. Both run_bo.py and run_ga.py
share this via `_common.py`, so one fix covers both baselines for the
perovskite scenario.

### EARS — Progress (2026-08-14 10:49)
<!-- concepts: perovskite-level1-campaign, structure-score-predictor -->
Follow-up to the score_composition fix: after that landed, BO trial 2 hit the
*same* ValueError one layer deeper — now inside
`StructureScorePredictor._key` (structure_score.py:547-558), the predictor's
own internal LRU cache key builder (`_raw_stats` -> `_key`), used by every
caller (RL training included, not just BO/GA). It had the identical bug:
`float(f)` on every leaf of a group's composition dict, with no fallback for
`CategoricalGroup`'s non-numeric picks (element symbols / O-form labels like
'oxide', stored verbatim per env_multigroup.py:230). This is the more
important half of the fix — it means any RL run (not just the baselines)
touching a categorical perovskite group would have hit this once it sampled
a non-numeric leaf. Fixed with the same try/float-except/str(v) fallback
pattern as `_common.py`'s `_comp_cache_key`. Noted but did NOT touch:
`rf_magpie.py:72` has the same `float(f)` cache-key pattern, but it's only
ever fed flat (single-group) compositions today (OOH/oxides), so left alone
unless it's later wired to a multi-group scenario.

### EARS — Progress (2026-08-14 11:05)
<!-- concepts: perovskite-level1-campaign, mgtransformer-bridge -->
Third error in the same BO run, different class of bug: trial 5 hit a bare
`JSONDecodeError('Expecting value: line 1 column 1 (char 0)')` inside
`MGTransformerPredictor._score_one` (mgtransformer.py:166), talking to the
external `MGTransformer/serve.py` subprocess over stdin/stdout JSON lines.
Confirmed via a quick `json.loads` repro that this exact error message
(`char 0`) means the read line was non-empty (the `if not line` EOF guard
upstream didn't fire) but was NOT valid JSON from its very first character
-- could be a stray control byte, a crashed/partial write, anything; can't
tell which without seeing the raw bytes, and serve.py isn't in this repo so
its internal logic isn't inspectable here. What *was* fixable on our side:
`_score_one`'s `json.loads(line)` had zero error handling, while the
near-identical call in `_await_ready` (a few lines up) already wraps decode
failures with the raw line + subprocess returncode. Brought `_score_one` up
to the same standard: on decode failure it now raises a RuntimeError naming
the exact POSCAR path, subprocess returncode, and `repr(line)`. Left the
underlying "why did serve.py send garbage" question open for the user --
next step is to rerun and read serve.py's stderr (inherited to this
process's stderr, printed just above the new, more informative error) for
the real traceback. Suspect it's connected to the same categorical-group
'V' pick from the two composition-key bugs earlier this session, now
surfacing on the structure-building side instead, but unconfirmed.

### EARS — Progress (2026-08-14 11:19)
<!-- concepts: perovskite-level1-campaign, cache-key-duplication -->
User then interrupted mid-fix (declined the MGTransformer stdout-noise
defensive-read change I'd proposed) and pasted a *real training run* crash
instead of another BO trial: train_dqn_online -> _rollout_random_episode ->
env.step -> mg_reward_fn -> PredictorTimer.predict -> _record ->
candidate_key (utils/timing.py:45-46), same `float(f)`-on-every-leaf bug,
now on `'Hf'` instead of `'V'`. This is the third independent copy of the
same "flatten {group:{el:val}} into a hashable key" logic in this repo
(_common.py's _comp_cache_key, structure_score.py's _key, timing.py's
candidate_key) -- timing.py's own docstring says it "mirrors
StructureScorePredictor._key in shape", i.e. it was already known to be a
duplicate and got the same bug copy-pasted along with the shape. Confirms
this bug family reaches real RL training, not just the BO/GA baselines --
PredictorTimer wraps every predictor call in every phase per its own
docstring, so DQN warmup, online training, and generation all go through
candidate_key. Applied the identical try/float-except-ValueOrTypeError/
str(v) fallback as the other two fixes. Flagged to the user (not yet acted
on): three independent copies of this exact logic is a real duplication
risk -- worth a follow-up to consolidate into one shared helper so a fourth
occurrence can't reintroduce the same landmine, but held off since it wasn't
asked for and each fix so far has been minimal/targeted.

### EARS — Progress (2026-08-14 11:51)
<!-- concepts: baseline-budget-accounting, ga-bo-baselines -->
User asked to change BO/GA budget semantics: dead-end (invalid) candidates
currently consume a budget slot (1 Optuna trial in run_bo.py, 1 of the
pop_size*n_gen evaluate() slots in run_ga.py) even though they never reach
the predictor. Rationale: the RL env guarantees every episode completes, so
RL never "spends" an episode on an infeasible trajectory the way BO/GA can
-- for a fair budget comparison, invalid decodes shouldn't count either, but
duplicates of an already-seen valid composition should (RL pays an episode
for those too, just with a cached predictor call).

Fixed run_bo.py: replaced `study.optimize(objective, n_trials=budget)` with
`n_trials=None` + a stop callback that only calls `study.stop()` once
valid_count[0] >= budget, with a `_safety_cap = max(budget*20, budget+1000)`
backstop to avoid an infinite loop if a config makes almost everything
infeasible. TrialPruned (dead-end) trials now retry for free; valid_count
only increments past the decode-None check, so duplicates (which still
reach score_composition, cache hit or not) count normally. run_config.json
gains `valid_trials` / `invalid_trials_skipped` for visibility.

run_ga.py not yet fixed -- same principle applies but is more invasive:
DEAP's `algorithms.eaSimple` has no repair hook, so eliminating this needs a
custom generational loop (variation via `algorithms.varAnd`, then a repair
step that replays each offspring via `C.decode_choices` and resamples a
fresh valid individual in place of any dead-end before `evaluate()` is
called, so `pop_size*n_gen` stays an exact count of scored -- possibly
duplicate -- individuals). Planned but not yet written; next step picks up
there.

### EARS — Progress (2026-08-14 12:14)
<!-- concepts: multi-group-constraint-filters, perovskite-level1-campaign -->
User asked to add smact_charge/pauling_en filters to configs/perovskite_level1.yaml
(two categorical single-atom sites, A_site + B_site, ABO3). Discovered the existing
SMACTChargeFilter genuinely cannot attach to a CategoricalGroup as-is: its
filter_actions indexes `allowed_units[argmax(comp_oh)]`, but CategoricalGroup always
passes `allowed_units=[]` (empty) -> IndexError. Also, for CategoricalGroup the real
picked element lives in the `comp_oh` code (decoded via a per-slot code->value map
internal to CategoricalGroup), not in `elem_oh`/species_set like CompositionEnv
groups -- so even fixing the indexing crash wouldn't let the filter recover the real
chemistry. The existing top-level `constraint_filter: null` line in
perovskite_level1.yaml is also dead for multi_group envs -- build_env only reads it
for env_type != multi_group; multi_group filters must live per-group under
`groups[i].constraint_filter` / `groups[i].filters`.

Fix: added a new `code_to_value` context kwarg (CategoricalGroup.allowed_actions ->
env_multigroup.py, documented in constraints/base.py's ConstraintFilter interface
alongside the existing prior_groups kwarg) and branched SMACTChargeFilter.
filter_actions on its presence into a new _filter_categorical path: decodes each
candidate's real value via code_to_value, folds prior_groups' string-valued picks in
as +1 atom each (mirrors MultiGroupEnv.assembled_composition's own categorical-value
interpretation), adds scaffold_formula (e.g. O3) as the fixed part, and reuses the
same charge_neutral() amount-weighted SMACT check. ElectronegativityFilter (pauling_en)
inherits this for free since it only overrides use_pauling default.

Filters must be attached to B_site only (not A_site) -- A charge check needs both
sites' picks, and prior_groups only has A's completed pick by the time B_site's
filter runs; A_site is picked first so it has no prior_groups to check against yet.

Not yet done: haven't actually edited perovskite_level1.yaml itself or smoke-tested
end-to-end (constructing the MultiGroupEnv with this filter chain and confirming it
prunes non-neutral B-site candidates without crashing, plus checking the "never
strand agent with zero actions" fallback triggers sanely given a large 73-element
pool). Also haven't checked whether generate_candidates' post-episode drop
(charge_check_enabled/charge_use_pauling in registry.py) reads per-group filters
correctly for multi_group scenarios, since those helper functions were written
checking cfg.get("constraint_filter")/cfg.get("filters") on a single flat cfg -- for
multi_group the relevant config lives inside cfg["groups"][i], not top-level, so this
may currently be a no-op (silently skip the post-episode neutral-only filter) for
perovskite_level1.yaml even after this fix. Need to verify before calling this done.

### EARS — Session Start (2026-08-25 15:51)
<!-- concepts: perovskite-defect-doping, clc-md-pipeline-bridge -->
- Task: Plan revisions to configs/perovskite.yaml for a new A/B-site doping + vacancy/interstitial
  defect scenario on a 64Sr/64Fe perovskite.vasp, using perovskite_dpa4.ckpt.pt (3 fparams:
  temperature, partial_oxygen_1, partial_oxygen_2), with per-candidate 200ps LAMMPS MD (dpa4
  spin, 100000 steps @ 0.002ps) -> last-20ps averaged structure -> DP geometry optimization
  (different dpa4 model) -> delta_delta property prediction as the RL reward.
- Why: User wants to keep rl-matdesign generic (not hardcode this MD-heavy workflow into it);
  the MD run + 20ps-averaging machinery already exists and is proven in
  chemical_looping_beyond_combustion/code/structures/ (CLC_workflow stages 2-6: gen_md.py,
  submit.py, collect_md.py, dp_opt.py, collect_opt.py). Currently scoping what's genuinely NEW
  for this task (defect/vacancy doping grammar, 3-fparam delta_delta prediction) vs. what to
  reuse unmodified from CLC_workflow, and where a thin bridge between rl-matdesign's generated
  candidates and CLC_workflow's POSCAR+manifest.csv tree should live.

### EARS — Progress (2026-08-25 16:48)
<!-- concepts: perovskite-defect-doping, clc-md-pipeline-bridge -->
Implemented the plan from configs/perovskite.yaml's Level-2 redesign:

1. utils/structure.py: added `insert: Dict[str,int]` (+ `min_dist`/`max_attempts`) to
   SublatticeOp, and `_insert_interstitials` in build_substituted_structure — random
   fractional positions, minimum-image distance check via ase.geometry.get_distances,
   resampled on collision. Generic, not perovskite-specific.
2. New src/rl_matdesign/predictors/builders/defect_site.py (DefectSiteBuilder): pure
   structure construction (no physics) for A/B-site independent-dopant doping + one
   signed A-site defect (vacancy/interstitial). Key subtlety found during
   implementation: build_substituted_structure resolves `sites=` against the
   ORIGINAL template symbols, not the post-op symbols within the same call — so a
   vacancy of a dopant species (e.g. "remove 2 Ca") can't be a separate SublatticeOp
   selecting sites="Ca" (the template has zero Ca atoms before substitution runs).
   Fixed by folding the vacancy into the SAME op as the A-site doping: reduce that
   species' `put` count and add to `remove` on the sites="Sr" selection. Verified by
   hand (4 cases: dope-only, vacancy-of-dopant, vacancy-overflow-clamp,
   interstitial) against perovskite.vasp — atom counts and formula labels correct,
   interstitial min-distance (1.53 A, above the 1.5 A floor) confirmed via
   get_distances.
3. Registered "defect_site" in registry.py's BUILDERS dict.
4. Design pivot mid-session (before coding): originally planned a custom FQN
   predictor class doing MD+opt+fparam-predict in one. Realized structure_score.py's
   existing `share_structure: true` + the built-in `dp_property` backend (already
   fparam-aware) make that unnecessary — moved MD+averaging+DP-relax into the
   BUILDER instead, so exploring N temperature/pO2 combos is just N ordinary
   `properties:` entries (dp_property, different fparam), sharing one MD run. No new
   predictor code needed at all.
5. New file OUTSIDE rl-matdesign: CLC_workflow/src/clc_workflow/rl_builder.py
   (MDAveragedOptBuilder) — wraps DefectSiteBuilder, runs LAMMPS as a LOCAL
   subprocess (no dpdispatcher/Bohrium — user confirmed RL trains on a plain GPU
   machine), reuses lammps_io.py's write_conf_lmp/render_input_lammps/
   read_frames_since/average_frames directly, then rl_matdesign.utils.structure.
   relax_structure for the post-MD optimization with a second model. Added a new
   `rl_reward` optional-deps extra to CLC_workflow's pyproject.toml (ase only —
   deepmd-kit and rl_matdesign itself are assumed already present in the training
   env, not PyPI deps of this package). Syntax-checked via py_compile; not runnable
   end-to-end without a local LAMMPS+DeepMD env, which wasn't available this
   session.
6. Rewrote configs/perovskite.yaml for the new scenario. Left several REQUIRED USER
   EDIT placeholders (dopant fraction upper bound, defect species pool now that
   A-site dopant was corrected Co->Ca mid-design, md/opt model paths + local
   lmp_bin, delta_delta head name, fparam triples, direction sign) — matching the
   existing perovskite_level1.yaml convention for un-confirmable specifics.

Not yet done: end-to-end smoke test of MDAveragedOptBuilder (needs a real local
LAMMPS+DeepMD environment) and a full run_experiment.py dry run of the new config.

### EARS — Progress (2026-08-25 17:01)
<!-- concepts: public-repo-hygiene, config-confidentiality -->
User flagged a security concern: ti_alloy/perovskite/ooh-related YAML configs
(formulation/design details, no credentials found on inspection) are pushed to a
PUBLIC GitHub repo and shouldn't be. Scoped down through discussion: yaml only (not
the related source, e.g. src/abcde_ooh/*, predictors/ooh.py/perovskite.py, which stay
public), and only two branches need cleanup — main and feat/multi-sublattice-lips
(not the other 5 branches: feat/classical-dqn, feat/sinter-calcine, general-framework,
main_backup, feat/paper-aligned-loops).

Recommended against a git-history rewrite/force-push (destructive to any existing
clone, GitHub doesn't guarantee removal from forks/caches anyway, and there are no
leaked secrets forcing urgency) in favor of untrack-going-forward: `git rm --cached`
+ .gitignore entries, so future pushes stop carrying them but old history is left
alone. User accepted this framing implicitly by not pushing back on it.

main tracks a different, smaller subset than feat/multi-sublattice-lips: only
configs/hpo/ooh_a2c.yaml, configs/hpo/ooh_dqn.yaml, configs/perovskite.yaml (no
ti_alloy.yaml/ooh.yaml/ooh_dqn.yaml/ooh_fine.yaml/perovskite_level1.yaml there).
Plan: untrack the 8 relevant files on feat/multi-sublattice-lips (done: git rm
--cached + .gitignore, not yet committed/pushed), then do the equivalent on main via
a separate `git worktree` (to avoid disturbing this branch's substantial pre-existing
uncommitted changes from other work) rather than switching branches in place.

### EARS — Progress (2026-08-26 14:31)
<!-- concepts: perovskite-level1-campaign, dqn-augmentation-safety -->
User asked to add DQN-related parameters to configs/perovskite_level1.yaml (already
had a fairly complete dqn_* block from earlier work). Diffed against
run_experiment.py's actual argparse/config surface and found two real gaps:
dqn_hidden_dim (driver defaults to 256 via cfg.get, was never set explicitly here)
and dqn_loss (smoothl1/mse). Added both explicitly.

Also traced dqn_augment_permutations (mentioned in CLAUDE.md as a DQN sample-
efficiency knob) and found it would be UNSAFE to enable for this specific config:
training.py's _augment_episode_in_buffer only no-ops for
episode_style=="fixed_order_amount", but this scenario's MultiGroupEnv sets
episode_style="multi_group" with two heterogeneous, fixed-order groups (A_site then
B_site — different chemistry, not interchangeable dopant picks). The guard doesn't
catch this case, so a nonzero K would attempt to replay episodes with A_site/B_site
actions swapped, which the env's group-ordered action space can't decode correctly.
Added dqn_augment_permutations: 0 explicitly with a comment explaining why, rather
than silently omitting it, so a future edit doesn't "helpfully" turn it on. Left
dqn_target_mode (bootstrap/mc) out of the YAML on purpose -- it's the per-run
ablation arm already documented as a CLI-only choice in this file's own usage
example/header, matching the DQN(bootstrap)/DQN(mc) convention used elsewhere.

Not yet done: haven't run this config end-to-end to confirm dqn_hidden_dim=256
trains sanely on the 73x73 action space, and haven't checked whether the
episode_style=="fixed_order_amount"-only guard in _augment_episode_in_buffer should
itself be widened to also catch heterogeneous multi_group scenarios generically
(flagged, not fixed -- out of scope for this ask).

### EARS — Progress (2026-08-26 15:36)
<!-- concepts: perovskite-defect-doping, env-group-design -->
User pushed back on the A_defect_species/A_defect_amount split (2 RL steps) asking
why it's not one combined step like A_dopant/B_dopant. Traced the real reason:
IndependentDopantsGroup (what A_dopant/B_dopant use for joint element+amount picks)
has a terminal_comp_key() that does `if units > 0` when converting fraction->units --
silently drops negative-fraction (vacancy) picks from the dedup key used by
generated.csv, a real correctness bug if reused for a signed defect value.
CategoricalGroup.terminal_comp_key() has no such filter (just str(v)), which is why
I'd used two categorical slots instead. Proposed and now implementing the safe
combined alternative: ONE categorical group with a single slot whose 24 values are
flattened "<species>_<signed amount>" compound labels (3 species x 8 amount levels),
parsed by the builder. Still CategoricalGroup under the hood (same bug-avoidance),
just one step instead of two -- shrinks the episode from 6 to 5 total RL steps.
Mid-edit: configs/perovskite.yaml's A_defect_species+A_defect_amount groups replaced
with one A_defect group; defect_site.py's _decode_defect (and its
a_defect_species_group/a_defect_amount_group config keys) still need updating to
match, then re-verify via the same env/builder smoke tests used earlier.

### EARS — Progress (2026-08-26 15:44)
<!-- concepts: perovskite-defect-doping, env-group-design -->
Combined-defect-step change complete and verified: configs/perovskite.yaml's
A_defect_species+A_defect_amount (2 groups) replaced with one A_defect categorical
group (24 flattened "<species>_<signed amount>" labels); defect_site.py's
__init__/_decode_defect updated to match (a_defect_group config key, label.partition
("_") parsing). Episode length confirmed 5 steps (was 6) via MultiGroupEnv. Re-ran
the full smoke-test battery (5 random rollouts through env->builder, plus hand-built
vacancy/interstitial/no-defect cases) -- all atom counts and formula labels correct,
including the "Sr_0.00000" no-op case regardless of which species was nominally
picked. StructureScorePredictor still constructs cleanly end-to-end with the new
group shape. No changes needed in the external CLC_workflow rl_builder.py -- it
delegates to DefectSiteBuilder via cfg passthrough with no hardcoded group names.

### EARS — Progress (2026-08-28 13:11)
<!-- concepts: perovskite-defect-doping, deepmd-lammps-deployment -->
User debugging their real GPU-machine training run of configs/perovskite.yaml,
across several sessions/turns (separate from the design work). Chain so far:
lmp_bin placeholder -> unfrozen .ckpt.pt md.model -> wrong pair_style/plugin
convention guessed twice before asking for `lmp -h` ground truth -> deepmd-kit
missing libdeepmd_backend_ptexpt.so (added md.env passthrough) -> NPT pressure/
temp runaway ("Non-numeric pressure") traced via a differential test (their
manually-run conf.lmp/input.lammps was stable, pipeline run wasn't) to a
sm_90-compiled+recompressed model being numerically unstable specifically under
the Kokkos pair style (deepmd/kk) -- stable with the same model under plain
deepmd, and stable with a different (non-sm_90) model under deepmd/kk. Root
caused to a GPU compute-capability mismatch, not an rl-matdesign/CLC_workflow
bug -- pointed at `nvidia-smi --query-gpu=name,compute_cap` and recompressing
for the actual GPU as the real fix, unblocking via plain `deepmd` (no Kokkos)
or falling back to their working non-sm_90 model in the meantime.

Since then, hardened rl_builder.py against exactly this class of problem
recurring: (1) per-realization try/except in build() so one bad MD/relax no
longer kills the whole training run (skips and continues, only raises if ALL
n_configs realizations fail) -- verified with a mocked _md_average_and_optimize
(2/5 partial failure returns 3 successes; 3/3 total failure raises cleanly).
(2) os.path.abspath() on md.model/md.lmp_bin/opt.model at construction time,
since md.model/md.lmp_bin are read by a LAMMPS subprocess run with
cwd=<scratch dir> -- a relative path there was silently resolving against the
wrong directory (base_poscar/opt.model/properties[*].models were already fine,
loaded in-process with no cwd switch).

Currently mid-task: user reports post-MD DP geometry optimization isn't
converging and wants to save both the MD-averaged (pre-relax) and post-relax
structures as POSCARs to inspect visually. Found relax_structure() (rl-matdesign
utils/structure.py) had a real gap: LBFGS.run() returns a bool (converged or
not) that was never checked -- running out of `steps` without reaching fmax is
NOT an exception, so the existing try/except was silently swallowing
non-convergence with zero signal to the caller. Fixed to check the return value
and print the actual final fmax reached when it doesn't converge. Next: add an
optional md_debug_dir (or similar) config knob to rl_builder.py so both
structures get written to disk per MD run, named/tagged so they can be
correlated with the new convergence message.

### EARS — Session Start (2026-08-31 11:24)
<!-- concepts: perovskite-defect-doping, formula-label-drift -->
- Task: Explain a confusing generated.csv formula "Ca1.31Mn1.75" from a real
  training run of configs/perovskite.yaml, then fix the underlying bug once found.
- Why: User is actively running/debugging the perovskite Level-2 MD-in-the-loop
  scenario on their GPU machine and needs to trust generated.csv's labels to
  interpret results.

### EARS — Progress (2026-08-31 12:45)
<!-- concepts: perovskite-defect-doping, action-space-constraints -->
Follow-up to the Ca1.31Mn1.75 formula-label bug fix: user correctly pushed back
that the underlying issue isn't just display -- the RL agent can still WASTE a
full real-MD episode on an action sequence (e.g. two Ca picks summing past 1.0)
that clamps to a structure a different, single valid pick could reach directly.
Found the fix needs zero new code: src/rl_matdesign/constraints/sum_bound.py
(IndependentSumBoundFilter) already exists and does exactly this -- caps an
IndependentDopantsGroup's running+final pick sum via constraint_filter: sum_bound
+ sum_amount: {min,max}, reading the SAME `running_amount` context
MultiGroupEnv already threads into every group's phase_filter. Traced the
resolution path (run_experiment.py's build_env -> per-group
build_constraint_filter -> registry.build_constraints -> resolve_constraint)
to confirm `constraint_filter: sum_bound` on a group dict is the right, already-
wired-up way to attach it -- no new filter class needed, no env changes needed.
Editing configs/perovskite.yaml (gitignored, local-only) to add
constraint_filter: sum_bound + sum_amount: {min: 0.0, max: 1.0} to both
A_dopant and B_dopant groups. In progress: A_dopant done, B_dopant next, then
verify via allowed_actions() that a second Ca pick landing above 1.0 combined
is actually excluded post-first-pick.

### EARS — Progress (2026-09-01 14:57)
<!-- concepts: env-config-api, multi-group-env, refactoring -->
Implementing the approved "one physical concept -> one public parameter"
cleanup plan for env/group config (see
.claude/plans/abstract-roaming-sedgewick.md), in auto mode per user request.
Completed so far: env.py gained expand_fraction_set/derive_total_units
(Fraction-exact LCM, handles both regular {min,max,step} grids and irregular
explicit lists, verified against ti_alloy/perovskite/cs2agbicl6/lips_sse
grids). env_multigroup.py: normalize_group_spec rewritten to drop the old
amount:/host:/n_dopants:/independent: handling, now composition-only and
derives total_units via the new env.py helpers; deleted _grid_decimals/
_amounts_to_strs (dead code) and the entire IndependentDopantsGroup class.
env_integer.py: IntegerRatioEnv.allowed_actions gained a prior_groups=None
kwarg (mirroring CompositionEnv's signature) so kind: integer can wrap it
directly inside MultiGroupEnv the same way kind: composition already wraps
CompositionEnv directly. Next: update MultiGroupEnv.__init__'s group dispatch
loop to remove the kind=="independent" branch and add a kind=="integer"
branch instantiating IntegerRatioEnv, then registry.py/chain.py's
constraint_filter -> type rename, then config migrations.

### EARS — Progress (2026-09-01 15:10)
<!-- concepts: env-config-api, constraint-filters, scope-decision -->
Continuing the env/group config cleanup. Finished Task 3/4: deleted
IndependentDopantsGroup, host_complement.py, sum_bound.py, their registry.py
CONSTRAINTS entries; wired kind: integer to IntegerRatioEnv directly inside
MultiGroupEnv (added prior_groups=None kwarg + cation_fractions() alias to
IntegerRatioEnv so it matches the uniform inner-group interface). Smoke
tested a MultiGroupEnv mixing kind: integer + kind: composition groups
end-to-end - works.

Scope discovery: the plan's "remove env_type, always route through groups:"
task only audited 9 configs, but configs/*.yaml actually has ~14 more files
on the old flat/env_type schema (oxides_calcine*, oxides_sinter_calcine*,
oxides_smoke, hea.yaml, test_dummy.yaml, ooh_dqn.yaml, ooh_fine.yaml).
Asked the user whether to migrate all of them or keep build_env
backward-compatible; user chose migrate all (one schema, no permanent
dual-path). Added task #11 to track the expanded list.

Now mid-Task 6: renaming filters: entries' constraint_filter: sub-key to
type: in chain.py (done, plus bare-string shorthand for parameter-free
filters) and registry.py's _cfg_names_constraint/_has_constraint helpers
(done - now only scan filters:, no longer the removed group-level singular
constraint_filter: key). Next: build_constraints' fallback to
cfg.get("constraint_filter"), then build_env's env_type removal, then the
~23 config file migrations.

### EARS — Progress (2026-09-01 15:22)
<!-- concepts: env-config-api, fraction-grid-formatting, bug-fix -->
Bug found and fixed while verifying the lips_sse.yaml migration end-to-end:
expand_fraction_set()'s explicit-list branch (env.py) used naive str(v) per
element, so a grid like [0.00, 0.02, ..., 0.98] rendered "0.00" as "0.0" (1
decimal) while siblings like 0.02 rendered "0.02" (2 decimals) - internally
inconsistent. CompositionEnv separately re-derives its decimal count from
fraction_set via _decimals_of (max decimals seen across tokens, min 2), then
formats candidate actions at that count and looks the string up by exact
match - so it looked for "0.00" but the list only had "0.0", crashing
encode_choice. Fixed by having expand_fraction_set compute the same
max-decimals-min-2 count up front and re-render every list entry at that
one shared precision, so the list is self-consistent by construction and
matches what CompositionEnv independently re-derives. Caught by actually
DFS-enumerating the migrated lips_sse.yaml P_site group's reachable
terminal_comp_key() set (not just unit-testing the two helper functions in
isolation) - exhaustive-enumeration verification is doing its job.

### EARS — Progress (2026-09-01 15:35)
<!-- concepts: env-config-api, feasibility-checking, bug-fix -->
Second bug found+fixed verifying lips_sse.yaml's P_site migration:
CompositionEnv._completable() (env.py, used by _allowed_units_for_symbol for
element_then_amount + per-element-bounds) only did a range check
(sum(lo)<=target<=sum(hi)), which assumes a DENSE/regular grid where every
integer in range is reachable. On the new irregular union grid
({0,2..8,92..98} out of 100), targets inside the range but not actually
summable from real grid points (e.g. target=1) were wrongly marked
reachable, so allowed_actions() offered an action that step() then
correctly rejected -- "Action makes valid terminal composition impossible."
Fixed by ANDing in an exact check against self._possible_sums_by_k[k_slots]
(the same exact-reachability table already used elsewhere in the file) --
provably safe since that table is a superset of what's reachable under any
narrower per-element bound. Converted _completable from @staticmethod to a
regular method to access self._possible_sums_by_k.

After both fixes, exhaustively DFS-verified P_site's new composition-kind
config reaches exactly 7192 candidates (217 single-dopant + 6975
two-dopant), matching the plan's closed-form derivation exactly. Used
in-place mutate/undo instead of deepcopy + a stub state_featurizer to make
the ~7k-leaf enumeration fast (deepcopy of CompositionEnv + real Magpie
featurization per node was too slow to finish).

### EARS — Progress (2026-09-01 15:33)
<!-- concepts: env-config-api, perovskite-builder, config-migration -->
Migrated configs/perovskite.yaml to the new schema: A_dopant/B_dopant went
from kind: independent + constraint_filter: sum_bound to kind: composition
with the host species (Sr/Fe) now explicit in species_set, fraction_set:
{min:0,max:1,step:0.03125}, no filter needed (sum-to-1 is structural).
Smoke-tested MultiGroupEnv construction+rollout on the migrated config -
works, terminal_cation_fractions/assembled_composition look correct.

Now updating defect_site.py's DefectSiteBuilder docstring + _dopant_counts
logic for Task 8: the candidate dict's A_dopant/B_dopant keys now include
the host species explicitly (composition group includes ALL picked species,
not just dopants), whereas the old independent-kind group's
cation_fractions() never included the host at all. _dopant_counts needs to
exclude the host symbol (a_site_symbol/b_site_symbol) from the "put" counts
it computes, otherwise the host gets double-counted against the vacancy math
in _resolve_ops (n_a - sum(a_counts.values()) assumes a_counts excludes the
host). Docstring rewritten first; _dopant_counts code fix in progress next.

### EARS — Progress (2026-09-01 15:50)
<!-- concepts: env-config-api, test-suite, config-migration -->
Migrated all 23 config files in configs/ to the new groups:/kind:/filters:
schema (the originally-planned 9 plus 14 more discovered mid-implementation:
oxides_calcine*, oxides_sinter_calcine*, oxides_smoke, hea, test_dummy,
ooh_dqn, ooh_fine). All build via build_env() and complete 3 random rollouts
each with zero failures. Audited the sse builder (predictors/builders/sse.py)
against lips_sse.yaml's new explicit-P candidate shape: _decode() already
excludes host_P via `el != self.host_P`, so it handles both old (implicit
host) and new (explicit host key) candidate dicts with no code changes
needed - confirmed via direct unit test.

Discovered CLAUDE.md's "no test suite" claim is stale: tests/ has real
pytest files. tests/test_multigroup_env.py directly tested the deleted
amount:/host:/kind:independent/_amounts_to_strs machinery and would have
failed outright. Rewrote it in full to exercise the new schema
(fraction_set: {min,max,step} or explicit list, explicit host species +
element_bounds for the "host absorbs remainder" pattern, filters: list with
type: keys) while preserving the same test intent/coverage. Two tests
(kind:independent-specific merge/repeat behavior, host_complement precision)
were deleted outright since the behavior they tested no longer exists by
design. tests/test_sse_builder.py did NOT need changes - its candidates
already mix explicit-P and implicit-P dicts and both work through the same
_decode() guard. Next: run pytest on both files to confirm, then check
tests/test_order_invariance.py and any other test files for schema
dependencies.

### EARS — Progress (2026-09-01 16:00)
<!-- concepts: env-config-api, test-suite, constraint-filters -->
CLAUDE.md's "no test suite" claim is confirmed stale - ran the full tests/
directory (24 files) and found a real, substantial pytest suite. Full run:
15 failures. 2 are pre-existing/unrelated (test_site_pick_builder.py's two
perovskite tests fail against the untracked local perovskite.vasp 64-atom
supercell fixture, expects a 1-formula-unit POSCAR instead - site_pick.py
untouched by this refactor, not my bug). The other 13 are real fallout from
the schema cleanup: test_chain.py (8), test_charge_neutrality.py (2),
test_dqn_augmentation.py (1), test_lips_integration.py (2) - all use the old
constraint_filter: sub-key spelling in filters: entries, the removed flat
top-level constraint_filter: fallback in build_constraints, or old
env_type/group-level metal_only/oxide_only placement. Fixing each file now.
Also worth noting: test_chain_non_dict_child_raises tested that a bare
string entry raises "must be a dict" - now invalid premise since I added
bare-string shorthand support; needs a different invalid-type example (e.g.
an int) to still exercise that branch.

## 2026-09-01 — env/group config API cleanup: full implementation complete

### EARS — Session End (2026-09-01 16:15)
<!-- concepts: env-config-api, refactoring, test-suite -->
Implemented the full approved plan (.claude/plans/abstract-roaming-sedgewick.md)
in auto mode: removed kind: independent/IndependentDopantsGroup/sum_bound/
host_complement/n_dopants/amount:/host:/env_type from the public schema;
generalized everything to kind: composition (now zero-fraction-slot aware)
plus new kind: integer (wraps IntegerRatioEnv directly, same pattern as
composition wraps CompositionEnv); fraction_set now takes {min,max,step} or
an explicit list and total_units is always derived (env.expand_fraction_set/
derive_total_units); filters: entries use type: (+ bare-string shorthand)
instead of constraint_filter:; build_env always routes through groups:,
collapsing a single composition OR integer group to its flat env. Migrated
all 23 config files in configs/ (9 originally planned + 14 more discovered
mid-work: oxides_calcine*, oxides_sinter_calcine*, oxides_smoke, hea,
test_dummy, ooh_dqn, ooh_fine — user chose to migrate all rather than keep
build_env permanently bilingual).

Two real bugs found only by actually exercising the new schema (not just
unit-testing helpers in isolation):
1. expand_fraction_set's explicit-list branch used naive str(v), producing
   inconsistent decimal counts across a list (0.00 -> "0.0" vs sibling 0.02
   -> "0.02") that later failed to round-trip through CompositionEnv's own
   decimal inference.
2. CompositionEnv._completable (bounds feasibility check) only did a
   Sigma-lo/hi range check, correct only for dense/regular grids; on the new
   irregular union grids (lips_sse.yaml's P_site) it accepted an
   arithmetically-in-range target that no real grid point could reach. Fixed
   by ANDing in an exact possible_sums_by_k membership check.
3. (found via test rewrite, not exploratory testing) ChainConstraintFilter
   isolated each filters: entry to its own dict, silently dropping the
   parent group's shared context (e.g. a categorical group's choices) that
   sse_doping's slot auto-discovery depends on -- worked under the old
   singular constraint_filter: spelling (which passed the whole group spec)
   but broke silently under filters:. This affected the ACTUAL migrated
   lips_sse.yaml, not just a test fixture. Fixed by merging parent context
   into each child's cfg (child's own keys still win).

Verified end-to-end: exhaustive DFS enumeration of lips_sse.yaml's P_site
matches the plan's closed-form proof exactly (7192 = 217 single-dopant +
6975 two-dopant candidates); all 23 configs build + roll out 3 random
episodes each with zero failures; defect_site.py and sse.py builders
checked against the new explicit-host candidate shape (defect_site.py
needed a real fix -- _dopant_counts now excludes the host symbol from "put"
counts since composition groups include the host explicitly; sse.py's
_decode already handled it defensively, no change needed).

Discovered CLAUDE.md's "no test suite" claim is stale -- tests/ has 24 real
pytest files. Ran the full suite: 15 failures, 13 caused by this refactor
(test_chain.py, test_charge_neutrality.py, test_dqn_augmentation.py,
test_multigroup_env.py, test_lips_integration.py -- all fixed and now
passing), 2 pre-existing/unrelated (test_site_pick_builder.py's perovskite
tests fail against an untracked local perovskite.vasp fixture that doesn't
match that older test's small-POSCAR assumption; site_pick.py untouched by
this work). Full suite is green except those 2 known-unrelated failures.

### EARS — Progress (2026-09-01 18:32)
<!-- concepts: reward-fn, fault-tolerance, clc-workflow-integration -->
User hit a real training crash on Bohrium: perovskite.yaml's
MDAveragedOptBuilder (external CLC_workflow repo) raised RuntimeError when
all 5 random realizations for one candidate failed MD/relax (atom overlap
below md.min_dist=1.7). Traced it to CLC_workflow's actual source
(../../../chemical_looping_beyond_combustion/code/structures/CLC_workflow):
_check_structure's own docstring reveals interstitial_min_dist=1.5 (rl-
matdesign's DefectSiteBuilder default) produces exactly the 1.5-1.58 A
contacts seen in the error - almost certainly the remote perovskite.yaml
(gitignored, local-only, separate deployment) is missing/outdated on
interstitial_min_dist, not a code bug. Also found MDAveragedOptBuilder
already skips bad REALIZATIONS gracefully (per-realization try/except) but
has no handler when ALL realizations fail for one candidate - that
RuntimeError propagates uncaught through env.step() to train_dqn_online
and kills the whole run since rl-matdesign's reward_fn/mg_reward_fn never
catches predictor.predict() failures at all.

Implementing the fix now: wrap predictor.predict() in both reward_fn and
mg_reward_fn (scripts/run_experiment.py's build_env) in try/except,
returning a new _FAILED_CANDIDATE_REWARD=-2000.0 sentinel (reusing the
existing malformed-formula convention) instead of crashing. Also recommend
the user bump interstitial_min_dist to 1.7+ in the actual remote config
separately (config fix, not code).

### EARS — Progress (2026-09-01 19:05)
<!-- concepts: reward-fn, fault-tolerance, dqn-training, pg-training -->
Extending the skip-and-continue fix: user wants a failed candidate build
(MD/relax, any kind of md/opt failure) to not consume a real episode-budget
slot -- i.e. retry with a genuinely NEW candidate rather than accepting a
fake -2000 reward that eats one of the limited dqn_warmup_eps/
dqn_num_train_eps/pg_num_iters*pg_batch_eps slots. This supersedes the
previous sentinel-return approach with an exception-based retry: added
CandidateEvaluationFailed exception + _rollout_with_retry helper
(_MAX_CANDIDATE_RETRIES=10) to training.py. Surveyed every rollout call
site: _rollout_random_episode (DQN warmup + PG scaler-fit, the latter never
hits the real predictor so is unaffected), DQN online training's inline
step loop, _rollout_pg_episode (PG/A2C online training),
_rollout_policy_episode + _pg_single_episode_generate (both only used
inside generate_candidates, which already has its own attempted/accepted
attempts-budget bookkeeping distinct from training episode budget - decided
generation failures should just count as one more "attempted" like an
existing duplicate/infeasible rejection, no special retry-without-counting
needed there, just don't let it crash). Next: change run_experiment.py's
reward_fn/mg_reward_fn to raise CandidateEvaluationFailed instead of
returning the _FAILED_CANDIDATE_REWARD sentinel, then wrap the training
call sites in _rollout_with_retry and the generation call sites in a plain
try/except-continue.

### EARS — Progress (2026-09-01 19:20)
<!-- concepts: reward-fn, fault-tolerance, dqn-training, pg-training -->
Finished implementing retry-without-counting-against-budget. Summary of
the final design: reward_fn/mg_reward_fn (run_experiment.py) now RAISE
CandidateEvaluationFailed on any predictor.predict() failure instead of
returning the old -2000 sentinel. training.py's _rollout_with_retry
(new helper, max 10 retries) wraps every TRAINING rollout call site (DQN
warmup's _rollout_random_episode, DQN online training's inline eps-greedy
loop -- refactored into a closure to make it wrappable, PG/A2C's
_rollout_pg_episode) so a failed candidate is discarded and replaced with a
genuinely fresh one, never consuming a real episode-budget slot; exhausting
10 consecutive failures raises loudly (systemic-failure signal) rather than
hanging or silently burning the whole budget. generate_candidates instead
treats a failure as an ordinary "attempted" (like a duplicate/infeasible
rejection) since it already has its own generous attempts budget separate
from n_target -- caught this needed to cover TWO call sites there, not one:
the rollout itself, and a second, separate predictor.predict() call further
down used to fetch raw stats for CSV columns (usually a cache hit reusing
the reward-computation's cached result, but not guaranteed for a
non-caching predictor).

Verified: BO/GA baseline scripts (scripts/baselines/_common.py) replace
env.reward_fn with a no-op immediately after build_env(), so they never
call the modified reward_fn/mg_reward_fn at all -- confirmed zero regression
risk there. plot_design_space.py uses a _DummyPredictor whose predict()
never raises -- same, zero risk. Smoke-tested all three real scenarios
directly: (1) transient failure (2 fails then succeeds) -> retries silently,
returns the real reward, no budget consumed; (2) persistent/systemic
failure -> raises loudly after 11 consecutive attempts rather than hanging;
(3) generation with an intermittently-failing predictor -> still reaches
its exact target count, failures just inflate the attempts counter. Full
test suite green except the 2 known pre-existing test_site_pick_builder.py
failures. All 23 configs still build via build_env.

### EARS — Progress (2026-09-02 12:41)
<!-- concepts: interstitial-placement, voronoi-geometry, periodic-boundary-conditions -->
Started implementing the Voronoi-void interstitial placement plan (v3,
approved after 3 rounds of user revision -- see
.claude/plans/abstract-roaming-sedgewick.md). Replaced
utils/structure.py's _insert_interstitials (was: uniform random rejection
sampling against one flat interstitial_min_dist) with a deterministic
pipeline: periodic Voronoi void candidates (+-1 image shell,
scipy.spatial.Voronoi) -> hard filter on interstitial_min_dist ALONE (no
species-aware term in the accept/reject gate, per the user's explicit
correction) -> rank survivors by a dimensionless normalized-clearance score
min_j[d_ij/(r_insert+r_j)] using ASE's generic covalent-radius table (no
hardcoded Ba/Fe/O pair table) -> pick rank #1 deterministically (no RNG,
no top-K). Added 4 new helpers: _atomic_radius, _candidate_free_radius,
_species_clearance_score, _voronoi_void_candidates (+ a small
_candidate_free_radius_from taking pre-fetched positions/cell to avoid
redundant atoms.get_positions() calls in the hard-filter pass). No new
YAML config keys -- interstitial_min_dist unchanged, interstitial_max_attempts
kept for backward compat but now vestigial. PBC-aware dedup uses a
ghost-padded cKDTree (plain Euclidean dedup on wrapped positions alone
would miss cross-boundary duplicates near opposite cell faces). Next:
smoke-test this against a real structure, add scipy to requirements.txt,
update defect_site.py's docstring, then write the new test file.

### Cleanup and compatibility validation — 2026-09-22
<!-- concepts: behavior-preserving-refactoring, checkpoint-compatibility, regression-validation -->
- User requested cleanup and then explicitly chose not to merge main. Isolated codex/cleanup-integration from 08bb24a; original dirty experiment work retained.
- Package experiment/configuration split retains legacy CLI/imports; shared encoding and canonicalization retain cache precision. Seven moved runner functions are AST-identical.
- Original suite: 359 pass/2 fixture failures; clean checkout: 348 pass/4 optional skips; original local-work overlay: 372 pass. Eight RL before/after plus four BO/GA comparisons identical, including old checkpoint generation and RL resume. Wheel A2C smoke passes.
- Reflection: validate both tracked and dirty-overlay states; derive fixture assertions from actual supercell site counts. Pattern recorded in original .Codex/memory/patterns.yaml. Details: docs/validation/cleanup_20260922.md.

### 2026-10-14 — Integrate existing OOH fixes into the cleanup branch
<!-- concepts: phase-constraint-semantics, compatibility-validation, branch-integration -->
- User requested that the two unpushed feature commits and local phase fixes be included in `codex/cleanup-integration`. Both commits were already ancestors of `1231b055`; restored an isolated checkout at `/private/tmp/rl-matdesign-cleanup-20261014` and applied only the three core diffs.
- Added portable primary-phase/sampler tests with inline configuration, leaving analysis scripts, private configs and results out of the commit. Default strict presence is preserved; explicit false permits absent primary members. Every outside-primary cation counts toward the dopant cap.
- Validation: 24 targeted tests passed; full tracked-source suite 372 passed, 4 optional-file skips, one SMACT deprecation warning. Independent review found no blocking issue. Evidence: `docs/validation/ooh_phase_integration_20261014.{md,json}`. No real-model long rerun, main merge or push.
- Reflect: source checkout memory already records dynamic dopant sums and explicit presence semantics (pitfalls 008/016); no duplicate memory entry added. The same portable-test boundary was checked across all six phase targets and both presence modes. Original feature checkout retained unchanged.

### 2026-10-15 — Withdraw optional-primary behavior and revalidate
<!-- concepts: constraint-design, compatibility-validation, cleanup-scope -->
- User requested complete withdrawal of the optional-primary extension. Restored sampler and registry byte-for-byte from `1231b055`, retained dynamic outside-primary dopant accounting, and aligned portable core tests and active docs. October 14 evidence is historical rather than evidence for this final state.
- Fresh suite: 364 passed, 4 optional-file skips, one SMACT deprecation warning; 16 OOH cases included. Main-generated CPU dummy DQN weights/scaler loaded for generation; a full old checkpoint resumed from episode 4 to 6. Baseline artifact hashes remained unchanged.
- Main config audit confirms a pre-existing merge concern: old flat YAML without `groups:` fails on the feature/cleanup runner. Record this boundary; do not claim full old-main compatibility or expand the current revert into schema redesign. No main merge or push.
- Reflect: recorded cleanup-specific decision in `.Codex/memory/decisions.yaml`. Historical analysis membership choices do not determine which features enter the reusable core. Preserve original feature checkout/artifacts and review new generic versus scenario-specific constraints separately. Validation: `docs/validation/ooh_phase_revert_20261015.{md,json}`.

### 2026-10-15 — Prepare cleanup-branch runtime configurations
<!-- concepts: configuration-lifecycle, private-configs, compatibility-validation -->
- User requested removing inactive fields from configurations used by the cleanup branch. Copied13 private runtime/HPO files into the isolated checkout and kept them Git-ignored; retained the16 existing public files (one usage-comment correction only).
- Removed one OOH presence toggle, three derived environment-type fields and twelve derived composition-grid unit fields. Updated two HPO base-config references for the copied directory layout and two obsolete CLI seed examples. Scientific settings/budgets otherwise match parsed sources.
- All23 runtime configs completed a constant-reward episode; all6 HPO configs passed base-reference/search-space validation. All original configs and historical analysis definitions retain their hashes. Persisted a complete29-config ignored snapshot in the original checkout's `runs/cleanup_integration_configs_20261015/` so private files do not depend on the temporary worktree surviving.
- Reflect: applied existing cleanup-scope decision; historical analysis semantics stay separate. No new parameter, core-code change, real-model run, main merge or push. Private configuration persistence is recorded explicitly because Git branches carry only tracked files. Evidence: `docs/validation/config_cleanup_20261015.{md,json}`.

### 2026-10-27 — Generic gated rewards and DeepMD classification
<!-- concepts: reward-composition, deepmd-inference, uncertainty-aggregation -->
- Implemented in an isolated worktree from main 354b0979 on codex/generic-gated-classification; original dirty experiment checkout was preserved. Saved as a local feature commit; no merge or push.
- Default weighted sum is retained; gated supports multi-property raw-mean gates and a separately weighted objective. No product, forced delta normalization or Pareto training. Direct DeepMD predict_proba supports binary and multiclass models with explicit class selection and configuration-then-model averaging.
- Fixed shared DeepProperty tuple unpacking; inspection found all main raw property eval calls use this helper. Training, generation, cached diagnostics and operating-condition sweeps use the same reward rule.
- Validation: full suite 465 passed / 4 optional-fixture skips; three subsequently added gated DQN/REINFORCE/A2C subprocess tests passed (468 tested passes total). Real supplied three-class checkpoint passed the new loader/evaluation/fold path on two synthetic SrTiO3 cells, using latest user source plus the installed native library in a process-local import bridge. This validates API behavior, not synthesizability accuracy. No environment installation was performed.
- Reflect: persisted the DP tuple pitfall and generic reward/classification decision. Class probabilities and ensemble std remain distinct; failure baselines must be chosen against the actual feasible objective range.

### EARS — Commit Digest (2026-10-27 17:58)
<!-- concepts: worktree-isolation, reward-composition, deepmd-inference -->
- The EARS notification named an unrelated generated-CSV-columns commit in the original checkout. That work is outside this task; no findings about it are inferred or recorded here. This worktree's task is generic gated rewards and direct DeepMD classification, with design and validation captured above. Keep the checkpoint and inference-contract fix with this isolated main-based implementation.

### 2026-10-28 — Automatic multi-GPU configuration execution
<!-- concepts: gpu-scheduling, error-propagation, reproducible-ensembles -->
- Continued from main-based gated/classification commit 04c3da7d in isolated branch codex/multi-gpu-structures; original dirty checkout and external clc_workflow source were preserved.
- Added generic persistent subprocess workers for full builder MD/opt plus optional top-level relaxation. Each worker binds one GPU before imports, retains its optimizer, returns calculator-free structures, and consumes seeds assigned by configuration index.
- User requested automatic GPU detection and per-GPU concurrency. Auto mode respects CUDA_VISIBLE_DEVICES, optionally reserves devices, and measures one vs two workers on the same candidate/seed. The initial probe costs up to five extra full executions per tested GPU and is excluded from reward; 15 percent throughput gain is required to retain two workers. Parent DP models preload before calibration; unused probe workers are retired.
- Review found optimizer exceptions could be swallowed as apparent fast successes. Added worker-scoped strict error propagation while preserving legacy serial behavior and existing nonconvergence warnings. CLI cleanup now handles setup exceptions, Ctrl+C and SIGTERM; timeout cleanup includes LAMMPS descendants.
- Validation: full suite 584 passed, 4 optional-fixture skips, one pre-existing SMACT warning. Three subsequently added regressions passed (587 tested passes total): external-builder optimization OOM, serial behavior, and unused calibration-slot retirement. Tests use real subprocesses and ASE with simulated CUDA/models, including 4 GPUs x 2 workers, calibration exclusion/RNG, genuine SIGTERM cleanup and unchanged gated aggregation. No real CUDA/MD speedup claim.
- Generated an ignored private multigpu YAML beside the user's previous gated YAML; parsed MD, opt, scientific, model and RL settings remain unchanged. Reflect recorded one pitfall and one decision; no configured auto-memory project directory exists on this host.

### EARS — Commit Digest (2026-10-28 16:51)
<!-- concepts: worktree-isolation, gpu-scheduling, calibration-validation -->
- The hook reported a generated-CSV-columns commit from the original experiment checkout, not this branch's multi-GPU changes. No conclusions about that unrelated work are inferred. The current branch's implementation and validation are recorded above; preserve original checkout edits and keep this feature's commit isolated.

### 2026-10-29 — Diagnose DPA4 classification runtime mismatch
<!-- concepts: runtime-compatibility, deepmd-inference, evaluation-budget -->
- User's new runtime failure rejects fitting `classification`. The exact error exists in the parent of supplied DeepMD commit c856a77bfddce66afd0956c24487999a5c69c7cd; that commit explicitly adds DPA4 classification factory dispatch and the public predict_proba API. The installed/imported runtime therefore lacks that support or resolves to a stale copy. No access to the failing container was available to verify its import path or install a correction.
- Failure is during classification model construction, before probability evaluation. Updating rl-matdesign alone, changing the class index, or relabeling the fitting as property does not supply the missing runtime support. Python package imports and the separately built LAMMPS/Kokkos binary require separate verification; the prior V100 Kokkos initialization error is a different failure.
- Confirmed MC episode budgets count successful duplicate rollouts, with per-candidate predictor caching avoiding repeated MD in the same process. CandidateEvaluationFailed retries do not advance the episode count, explaining 0/400 despite elapsed time in this error. No training or inference logic changed; one runtime compatibility pitfall recorded through reflect.

### EARS — Session Start (2026-10-30 09:50)
<!-- concepts: episode-budgeting, composition-deduplication, checkpoint-compatibility -->
- Task: Add a configurable choice of whether duplicate training episodes count toward the training budget, preserving the current default.
- Why: Distinguish sampled episode count from exploration of new material compositions while retaining generic multi-system training support and bounded retry behavior.
- Work continues in the isolated multi-GPU feature worktree; the hook named the original dirty checkout, whose unrelated changes are preserved.

### EARS — Session End (2026-10-30 10:03; early hook)
<!-- concepts: episode-budgeting, checkpoint-compatibility, branch-integration -->
- Accomplished so far: implemented optional unique-candidate training budgets with duplicate learning preserved, resume state, guard checkpoints, documentation and targeted tests. Reflect recorded the decision and preprocessing-checkpoint pitfall in .Codex/memory/.
- Next: finish the full regression run and inspect fetched origin/main before committing/pushing. The remote parallel branch no longer exists and main advanced to 86d5fd90, so publication must use the current main baseline.
- Open issues: this hook fired during a read-only branch-ancestry check; the session has not finished, and full-suite results and final branch integration remain pending.

### 2026-10-30 — Optional unique-candidate training budgets
<!-- concepts: episode-budgeting, composition-deduplication, checkpoint-compatibility -->
- User explicitly chose to retain duplicate episodes for learning while optionally excluding them from budget. Added train_count_duplicates (default true) and train_max_duplicate_attempts (default 1000), with CLI overrides, strict early validation and effective run-config values.
- Shared canonical-key bookkeeping applies to all environments, DQN mc/bootstrap, REINFORCE and A2C. DQN warmup and online training share seen keys; PG scaler warmup is excluded. Actual sampled episodes continue to drive gradient updates and DQN schedules. PG keeps sampled batch sizes and can run extra updates, stopping exactly at its unique target with a partial final batch.
- Checkpoints retain seen keys, counting mode and independent counters; legacy unique-mode resume is rejected rather than inferring history from incomplete caches or replay. Added diagnostic columns and an incomplete-history marker. Duplicate guards train collected samples first, then stop with a checkpoint when configured. Saved the DQN scaler before intermediate checkpoints and preserved explicit input scaler files. CSV append now honors the existing header instead of leaking new columns past it.
- Independent review found and corrected the input-scaler save destination. Validation: full suite 674 passed, 4 missing optional-fixture skips and one existing SMACT deprecation warning in 162.18s. This includes 87 new tests across budget bookkeeping, controlled real-optimizer DQN/PG runs, and 14 CLI cases. The strengthened guard/resume test separately verified the explicit input scaler remains untouched.
- Fetched remote main 86d5fd90 (merge of the earlier feature branches); its tree exactly matches the previous 104d39a9 baseline. Continued on new branch codex/training-duplicate-budget based on that current main. Original dirty checkout was not changed. Reflect recorded one budget decision and one checkpoint-prerequisite pitfall; checkpoint prepared for handoff.

### EARS — Commit Digest (2026-10-30 10:06)
<!-- concepts: episode-budgeting, checkpoint-compatibility, worktree-isolation -->
- The hook again reported the original checkout's unrelated generated-CSV-columns commit. This isolated branch implements configurable duplicate training budgets, with the user's explicit decision to retain duplicate learning, complete seen-key checkpoint state, and 674 passing regression tests. No conclusions about the unrelated commit are inferred; the design and recovery requirements are captured above and in .Codex/memory/.

### 2026-10-30 — Complete perovskite formulas in generated.csv
<!-- concepts: composition-reporting, sublattice-defects, formula-validation -->
- User reported incomplete perovskite formulas. DefectSiteBuilder formatted only resolved dopants, omitting surviving hosts and untouched template atoms. Formula reporting now applies the construction operations to the template elemental counts and normalizes all species by the original A-site count. Oxygen comes from the template; vacancies/interstitials change elemental coefficients, and 1/32 fractions retain precision.
- Existing predictor, external MD-wrapper and worker forwarding use the corrected hook without additional construction, MD or optimization. The optional generation charge filter also sees the complete formula. Other builder formula hooks were inspected and already retain template species; no changes were needed there.
- Validation: 21 new tests passed, including actual structure-count comparisons, mixed anions, unequal A/B counts, defects, CSV generation with shared/separate structures and charge filtering, and a real subprocess forwarding test. The related builder, structure-score, charge, parallel and interstitial regression selection passed with two optional perovskite.vasp fixture skips. No physical GPU/MD run was necessary for this formula-reporting change.
- Independent review found no issue. Reflect recorded the dopant-count versus complete-composition pitfall. Work remains isolated on codex/training-duplicate-budget after 08145da1; the original dirty checkout is untouched. New output uses the full formula; existing CSV files are not rewritten.

### EARS — Commit Digest (2026-10-30 11:06)
<!-- concepts: composition-reporting, sublattice-defects, worktree-isolation -->
- The hook named the original checkout's unrelated generated-CSV-columns work. This worktree's change instead corrects DefectSiteBuilder's full elemental formula, validated against built atom counts and both serial and parallel output paths. The original A-site normalization preserves vacancy and spectator ratios without an extra physical calculation. The implementation, tests and reflection are recorded above; no conclusions about the unrelated hook diff are inferred.

### 2026-11-03 — Cross-formula structure evaluation
<!-- concepts: cross-formula-scheduling, episode-budgeting, predictor-contracts -->
- User requested filling spare GPU slots with other formulas when each formula has fewer configurations than available workers. Continued from origin/main d1727c50 in isolated branch codex/cross-formula-parallel, preserving the original dirty checkout.
- Added opt-in structure_parallel.candidate_batch_size (default 1, positive integer or auto). One persistent queue schedules candidate/configuration tasks, then groups successful structures and ordinary failures per formula. Auto sizing follows measured worker counts; min_successful_configs stays independent and defaults to 1. Corrected the reference YAML's overly restrictive example and prepared an ignored private cross-formula YAML without changing its scientific or training settings.
- Terminal reward snapshots allow DQN, REINFORCE/A2C and generation to evaluate waves without sharing mutable environment state. Duplicate/cache hits reuse scoring while preserving duplicate learning and budget rules. Budget, duplicate, failure, checkpoint and PG batch boundaries cap waves. DQN freezes policy and epsilon during collection before sequential updates, so opt-in batching changes sampling trajectories; PG remains inside existing on-policy batches. Property inference stays in the parent process.
- Independent review caught timing wrappers silently disabling signature-only third-party batch predictors. Shared capability detection and regression coverage now preserve that contract. No other actionable ordering, budget or checkpoint issue remained.
- Validation: full regression suite 773 passed, 4 optional-fixture skips, one pre-existing SMACT deprecation warning in 226.30s. Real subprocess/barrier tests prove four worker tasks overlap across formulas; end-to-end MC/bootstrap tests cover gated reward aggregation and duplicate cache reuse. These tests simulate CUDA and physics; no real GPU/MD acceleration measurement was performed. git diff --check passed.
- Reflect recorded the bounded-batch architectural decision and wrapper-contract pitfall. A checkpoint captures enablement, sampling tradeoffs and publication steps; do not confuse pushing this feature branch with merging main.

### EARS — Commit Digest (2026-11-03 12:42)
<!-- concepts: cross-formula-scheduling, predictor-contracts, worktree-isolation -->
- The hook again named an unrelated generated-CSV-columns commit from the original checkout. This isolated branch implements bounded cross-formula evaluation, with default single-formula behavior, explicit DQN sampling tradeoffs and independent per-formula acceptance. The review fix and 773 passing tests are recorded above. No conclusions about the unrelated hook diff are inferred; keep its original checkout unchanged.

### 2026-11-03 — Fixed GPU allocation and usable-configuration filtering
<!-- concepts: gpu-scheduling, convergence-validation, ensemble-aggregation -->
- User superseded the earlier concurrency choice: one structure task per GPU, no one-versus-two timing trials, automatic cross-formula filling and fewer required parameters. Removed the autotune implementation and tests. structure_parallel: {} now detects GPUs and defaults to ceil(GPUs / configs-per-formula) candidates per wave. Explicit candidate_batch_size: 1 remains available for the original DQN sampling schedule.
- User also specified that MD failure or unconverged optimization discards only that configuration; any survivors are averaged, and a formula with none is skipped. Removed the configurable minimum-success requirement; legacy values above one are accepted but ignored with a deprecation warning. Old workers_per_device: auto maps to one; min_speedup is unused; two workers per GPU is rejected.
- Previously, shared relaxation only warned on optimizer.run(False). Strict scoring contexts now reject it, using ASE's full convergence result including cell stress, and reject non-finite final geometry/cached results without an extra DP evaluation. Both serial and parallel structure-scoring paths use these checks. Top-level serial optimization filters each failure independently; external CLC MD builder already isolates per-config exceptions and imports the shared helper, so its source needs no change. Plugins with private optimizers must report their own convergence failures.
- Independent review confirmed no repeated top-level optimization, preserved multi-template serial counts, empty-ensemble rejection before scoring/cache, and unchanged failed-candidate budget/11-consecutive-failure guard. Real subprocess tests confirm eight GPUs execute exactly eight configurations from two formulas, with no probes, and a free GPU takes the next queued job without overlapping tasks on the same GPU.
- Validation: full suite 746 passed, 4 optional-fixture skips, one existing SMACT warning in 219.95s. The lower count reflects removal of obsolete calibration tests. Targeted serial/batch filtering tests verify means use only survivors, and worker tests verify both internal-builder and top-level nonconvergence rejection. No actual GPU/MD speed benchmark was run.
- Simplified both ignored private perovskite multigpu/cross-formula YAMLs to keep only their existing 7200-second timeout inside structure_parallel; parsed scientific/training settings, including five configs per formula, are unchanged. Reflect updated two existing decisions and one pitfall instead of duplicating them. Original unrelated source edits remain untouched.

### EARS — Commit Digest (2026-11-03 14:27)
<!-- concepts: gpu-scheduling, convergence-validation, worktree-isolation -->
- The hook reported the original checkout's unrelated generated-CSV-columns commit. This isolated follow-up instead removes GPU concurrency tuning and rejects failed/unconverged configurations, following the user's simplified defaults. Its 746 passing tests and compatibility choices are captured above. No conclusions about the unrelated diff are inferred; preserve that checkout's source edits.

### 2026-11-03 — One-day HPO proposal for four H20 GPUs
<!-- concepts: hpo-budgeting, gpu-allocation, configuration-merging -->
- User has four H20 GPUs and one day. Read-only HPO audit confirmed shallow overrides, process-local reward caches, no intermediate pruning, stage2 retraining with unchanged fixed physics/config overrides, and single-GPU trial assignment when parallel HPO uses GPU IDs. Choose one trial at a time using all visible GPUs; do not promise wall time from GPU model alone.
- Created ignored private perovskite_dqn_hpo_timing.yaml and perovskite_dqn_hpo_4h20_24h.yaml beside the existing base. Preserve 100ps MD, opt fmax/step cap, model mappings and gated reward; reduce to two configs. Timing and stage1 use 32 warmup + 64 train + 16 generated; stage2 uses 64 + 128 + 16. Plan 12 trials x one seed and top two x two seeds, nominally 4352 config executions excluding cache hits, extra generation attempts and failures. Count unique training formulas; tune only learning rate, neural batch size, gradient steps and exploration-anneal duration.
- Validated both effective HPO stage dictionaries through the real driver and Optuna FixedTrial without launching training, CUDA, MD or model loading. Nested scientific settings match the source exactly. Local Optuna 4.9.0 and official stable docs use ten startup random trials, so this is a coarse screen, not mature Bayesian optimization.
- The saved base omits dqn_target_mode and currently defaults to bootstrap. Asked whether the user intends their earlier MC mode; pending clarification, preserve that effective mode. One representative timing run must guide reducing the trial count if needed. Final candidates should be re-evaluated with the original five configurations; built-in stage2 does not do that automatically. No source code changed or GPU experiment launched; reflect recorded the HPO configuration pitfall.

### 2026-11-03 — Per-episode MD, optimization and RL update timings
<!-- concepts: performance-instrumentation, gpu-scheduling, episode-accounting -->
- User requested an episode-time breakdown to identify the dominant cost before HPO. Continued from the cross-formula GPU feature in isolated branch codex/episode-stage-timing; the original unrelated checkout remains untouched. No YAML parameter was added.
- Implemented automatic live episode_timing.csv and training-log timing fields; run timing.json also summarizes recorded attempts. Wave wall time is measured once and shared across attempts, while MD/OPT task seconds sum overlapping configurations and are never added to wall shares. Cache hits/coalesced duplicates carry zero fresh physical cost; failed evaluations retain cost without a budget charge. DQN updates synchronize the training device; PG update cost is shared over its actual learning batch.
- Stage hooks are ContextVar-local, survive exceptions and avoid nested duplicate stage charges. Workers send timings on success and error. Incomplete worker waves retain completed records and mark unavailable candidate totals rather than fabricating zeros. Generic serial builders do not expose exact attempted counts, so those remain blank; stage invocation count is not a configuration count.
- External CLC_workflow MDAveragedOptBuilder needs a hook around LAMMPS subprocess.run. Applied that small optional hook locally and included integrations/clc_workflow_stage_timing.patch for deployment; verified patch application against the original snapshot and Python syntax. Shared relax_structure times optimizer.run, including failed convergence. No physics settings or model inference results changed.
- Independent review hardened optional telemetry against malformed plugin entries and added timing_session to distinguish resumed invocations. Generalized checks covered scalar/batch predictors, MC/bootstrap DQN, REINFORCE/A2C, cache reuse, failures, and external builder compatibility. Reflect records the wall/task accounting decision; actual GPU/MD timing has not been benchmarked locally.
- Validation: full regression run passed 768 tests, with four optional-fixture skips and one existing SMACT deprecation warning (216.00s). Sixteen newly added predictor timing cases passed in a separate 44-test targeted run; the subsequently added PG partial-batch abort regression passed together with all episode/batch training tests (34 passed). Real four-worker IPC integration checks the CSV and MC/bootstrap paths, without executing actual GPU physics. git diff --check passed.

### EARS — Commit Digest (2026-11-03 16:12)
<!-- concepts: performance-instrumentation, episode-accounting, worktree-isolation -->
- The hook again described the original checkout's unrelated generated-CSV-columns commit. This isolated commit adds episode timing: separate actual evaluation wall shares from overlapping MD/OPT task seconds, retain failed work, and avoid cache double counting. Review, validation and external CLC deployment requirements are recorded above. Preserve the unrelated original checkout and verify the actual worktree commit before retrying a command reported as failed by this hook.

### EARS — Session Start (2026-11-04 10:07)
<!-- concepts: configuration-failures, structure-persistence, gpu-scheduling -->
- Task: Diagnose why the user's new perovskite run produced 22 VASP files in each UUID directory, using its actual YAML and final error log.
- Why: Establish whether repeated evaluations, worker organization or a systematic MD/optimization/scoring failure explains the output before the user spends more GPU budget.
- Continue in the existing isolated timing worktree; preserve unrelated changes in the original checkout named by the global hook.
- Evidence: this new YAML sets two configs, one DQN warmup, zero train episodes and zero generation episodes; structure_parallel is now an empty mapping (enabled). Latest error is strict OPT nonconvergence at fmax=0.01 within 500 steps with cell stress; last candidate had 0/2 usable configs. Warmup stayed 0/1 and the guard stopped after 11 consecutive failed candidate evaluations. If all 22 saved VASPs are md_avg, 11 attempts times two configs explains their count; the log tail cannot establish every earlier failure cause or file suffix.
- Source audit: CLC writes MD-average POSCAR before OPT, and failed OPT prevents a final optimized POSCAR. The 12-hex directory is one ParallelStructureBuilder lifetime; GPU worker directories are nested beneath it. Five such parents indicate five initializations, not five GPUs; four same-minute parents suggest multiple launches but require the exact command to establish. Requested launch command and filename/subdirectory sample asynchronously. The traceback imports /aisi/yxliu/code/test_rl_material/oxyhydroxide-catalyst-gen, while the prompt cwd is /aisi/yxliu/clc/rl-matdesign; installation/source selection should be verified before assuming newly pushed code is active.
- Reflect updated existing convergence and imported-runtime pitfalls rather than creating duplicate entries. No physics run or application-source change was made. Further OPT diagnosis needs final LBFGS convergence history; raising the iteration cap is only useful if residuals continue to decrease, not proof of resolution.
- Follow-up launch script resolves the GPU visibility issue: CUDA_VISIBLE_DEVICES=0 is exported twice, so the parent and discovery process see one GPU regardless of an eight-GPU allocation. Preserve scheduler-provided visibility or set the explicitly allocated eight tokens once, then verify torch.cuda.device_count in the activated environment. NUM_WORKERS is not read by this scheduler. With warmup=1 and configs=2, even eight visible GPUs supply only two concurrent tasks; four available candidate evaluations are needed to fill eight workers.
- The same script exports LMP=/aisi/yxliu/code/lammps-dpa4-v321/bin/lmp, but the YAML md.lmp_bin still names the conda binary. CLC calls md.lmp_bin directly; exporting LMP does not override it. This path discrepancy does not establish the cause of OPT nonconvergence, which occurs in the in-process DeepMD/ASE optimizer. Script itself contains one CLI invocation; multiple outer UUID directories still require run history/platform launch semantics to explain.
- Platform identification: user confirms Volcengine H20 distributed across multiple nodes. Official Volcengine PyTorchDDP docs (https://docs.volcengine.com/docs/ml-platform/launch-pytorchddp-distributed-training?lang=zh) define MLP_ROLE_INDEX as instance index, MLP_WORKER_NUM as instance count, MLP_WORKER_GPU as GPUs per worker, and MLP_WORKER_0_HOST/PORT as rendezvous information. GPU model alone does not identify the job template or actual launcher. Requested a read-only, whitelisted runtime metadata report instead of guessing ranks or dumping unrestricted environment variables.
- Read-only architecture audit found a clean extension boundary at the builder protocol: one coordinator retains RL/cache/budget/output; node agents reuse existing one-GPU worker physics and return ordered configuration results/timings. Detect total registered slots for wave sizing. Current local multiprocessing.Pipe/Popen transport cannot span hosts. A shared-filesystem queue would require verified cross-node mount visibility and atomic semantics; /aisi naming alone does not prove these. No cross-node implementation or remote experiment has been claimed or launched pending actual runtime metadata.

### 2026-11-04 — Generated synthesizability probabilities and gate semantics
<!-- concepts: reward-gating, probability-calibration, configurational-averaging -->
- Read-only audit of the supplied generated (11).csv found 200 unique formulas, 188 gate passes and 12 failures. All rows reconcile with a probability threshold of 0.8 and failure reward -10 minus bound violation. This differs from the last supplied YAML's 0.7; do not infer the generating run's configuration count or training budget from that different YAML.
- 181 probabilities exceed 0.999999 and 129 raw CSV values equal 1.0; passing minimum is 0.8102640989025152. Thus passing probabilities are not forcibly set to one, and display rounding alone cannot explain the raw values. All classification ensemble standard deviations are zero, consistent with a single checkpoint; this does not measure config dispersion or prove calibrated confidence.
- generate_candidates writes gate diagnostics then unconditionally appends successfully evaluated unique candidates. Gated reward penalizes failed candidates but does not hard-filter generation output. The current direct predict_proba path neither discretizes probabilities nor clips/rounds them. Successful configurations are arithmetically averaged, then model means and model standard deviations are reported.
- Determining whether extreme confidence is justified, miscalibrated or caused by inference-domain mismatch needs the actual binary checkpoint, per-config logits/probabilities, effective run config and held-out labeled validation data. An aggregate near 0.5 alone cannot distinguish individually ambiguous configs from opposing confident predictions. Reflected these generic output/uncertainty semantics in the existing reward decision rather than duplicating memory entries; no application source or supplied CSV was modified.
- Follow-up proposal: n independent classifiers score the same m usable configurations, average configs per model, then compute model mean and population std (ddof=0). This aggregation already exists. Recommend treating mean minus k times model std as a conservative gate score, separately reporting probability mean/std; it is not a calibrated probability or coverage-guaranteed confidence bound and cannot detect a unanimous shared error. Existing gate code explicitly reads raw means, so merely selecting property objective mean_minus_kstd will not activate this proposed threshold. No implementation change was requested or made; a future generic gate-statistic extension must preserve current raw-mean semantics and avoid inheriting property sign/scale transforms unintentionally.

### 2026-11-04 — Automatic classification ensemble gate margin
<!-- concepts: reward-gating, ensemble-uncertainty, output-contracts -->
- User authorized a minimal implementation with no new parameter: when classification model paths are supplied, use S=mean-std for synthesizability gates and show original probability mean/std in generated.csv. Supersedes the earlier optional-statistic proposal. The implementation changes only gate inputs in StructureScorePredictor._reward_details; coefficient is exactly one and independent of global k, objective direction/scale and raw_combine's objective-only std exemption.
- Existing folding already averages the same usable configs per model before model mean/population std. Existing obj_<property>_mean/std CSV fields retain raw statistics; gate_<name>_value records the adjusted (possibly weighted) gate score. Single-model scores are unchanged. Regression gate terms and weighted objective behavior are unchanged. No generation hard filter, extra MD calls, output columns or configuration settings were added.
- Eight new regression cases cover multi-model/config folding, surviving configs, shared/separate structures, single-model behavior, fixed coefficient despite k=0/7, mixed regression/classification gates, raw objective separation, unchanged weighted sums and generated CSV. The existing reward/structure-score/DeepMD-eval/batch-predictor/config-filter selection passed; the complete reward integration plus cross-formula training/IPC selection passed 54 tests in 33.84 seconds. Tests use fake physics/model outputs; actual DeepMD/GPU calculations were not run.
- Independent review found no code issue. Clarified that the lower-score interpretation is conservative for desired-class lower bounds with positive coefficients; upper bounds still use the explicitly requested mean-minus-std score. Updated README/YAML reference and the existing architectural memory entry. Work remains local and uncommitted on codex/episode-stage-timing; no unrelated checkout edits were touched.

### EARS — Commit Digest (2026-11-04 15:42)
<!-- concepts: reward-gating, ensemble-uncertainty, worktree-isolation -->
- The global hook again described the original checkout's unrelated generated-CSV-columns commit. This worktree's requested commit implements automatic classification gate mean-minus-std without new parameters, preserving raw CSV statistics and objective semantics. The shared gate path prevents training/raw/generation disagreements; 219 relevant tests passed, including eight new regression cases. Reflection is recorded in the existing reward decision. Verify this worktree's actual commit before retrying a command reported as failed by the hook, and preserve the original checkout.

### 2026-11-04 — Sum accepted classification classes before ensemble statistics
<!-- concepts: class-probabilities, ensemble-covariance, configuration-compatibility -->
- User requested implementation of nearly-pure plus pure probability for ternary classifiers, retaining the prior mean-minus-std gate. Extended the existing classification output_index to accept a nonempty list of distinct nonnegative integers with aggregator index. Integer and regression selectors retain their prior behavior; no configuration key was added.
- Shared validation rejects empty/duplicate/negative/noninteger/bool/nested selections and conflicting aggregators before inference; class bounds are checked against model output. Sum selected probabilities for each model/configuration before existing config/model folding, preserving covariance between classes. Never add separately computed class standard deviations. Raw generated mean/std describe the combined probability; gate diagnostics apply the existing one-std margin. Existing structure/model caches avoid extra MD or duplicate predictions.
- Added 31 test cases for selection, invalid inputs, compatibility and actual classification-helper integration through folding/gating/generated CSV. Model class-swaps with constant accepted probability correctly give zero model std; a three-model/two-usable-config case verifies nonzero std and discarded-config normalization. Focused cases passed; the complete inference/reward/cross-formula selection passed 198 tests in 24.43 seconds. The prior inference/structure-score selection also passed 100 tests before these new cases were added. Tests use fake model outputs rather than physical DeepMD/GPU execution.
- Independent review found no actionable issue. README and YAML reference now show output_index [1, 2] and merged probability columns. Updated the existing reward decision to capture sum-before-std semantics. Changes are local on codex/episode-stage-timing after pushed commit 1b5a99d2; no commit or push performed for this new implementation request.

### EARS — Commit Digest (2026-11-04 18:38)
<!-- concepts: class-probabilities, ensemble-covariance, worktree-isolation -->
- The global hook again referenced an unrelated commit in the original checkout. This worktree's requested commit adds class-subset summation through the existing output_index field. Summing before model statistics preserves covariance and prevents false uncertainty when classifiers agree on the accepted class union. Validation rejects malformed or duplicate indices; raw CSV statistics and the mean-minus-std gate share the same merged probability. The preceding entry records 198 passing regression tests and independent review. No new architectural lesson beyond the updated reward decision; verify this worktree's actual commit rather than retrying based on the hook's status.

### 2026-11-10 — Export budget-consuming training samples across scenarios
<!-- concepts: episode-budgeting, prediction-provenance, checkpoint-compatibility -->
- User clarified that training samples consuming budget should be retained across all scenarios with generated.csv-style material/property fields. Implemented automatic training_samples.csv in isolated codex/training-samples from origin/main 06360488; preserve the original checkout's unrelated dirty state.
- DQN rewarded warmup and online training, REINFORCE and A2C record each budget_counted terminal episode before learning updates. Existing duplicate-budget mode decides retention; gate-failed successful predictions remain, while failed retries, PG scaler warmup, replay updates, permutations and generation add no rows. Only-generate leaves the file unchanged.
- Evaluation snapshots preserve scalar, per-objective and gate properties from the exact prediction used for reward. Built-in hooks read cached statistics without structure/property inference. Custom predictors with unavailable raw diagnostics retain observed output plus an explicit diagnostic error rather than silently re-running stochastic or expensive predictions.
- Streaming rows are flushed/fsynced. Resume preserves session provenance, archives rollback tails and marks legacy/missing histories incomplete. Independent review caught latest-session inference after a weights-only restart; fixed by persisting training_sample_session_id in both DQN and PG checkpoints and restoring it explicitly. Tests cover interleaved sessions and CLI resume.
- Validation: 129 focused and existing regression tests passed in 52.78s, including writer durability/schema evolution, scalar/batch predictions, all three methods, duplicate modes, gate failures, interrupted collection, DQN MC/bootstrap, augmentation, timing and resume. git diff --check passed. Tests use fake physical predictions; no real GPU/MD/model run was launched. A separate virtualenv segfaulted while importing pytest/readline; /opt/anaconda3/bin/python completed validation.
- The supplied perovskite ZIP contains generation records only: training_log.csv has 200 generate rows matching the generated temperature CSV. Prior analysis artifacts are in the original checkout at artifacts/perovskite_delta_analysis_20261110. Historical training delta cannot be recovered from that ZIP; new exports provide the required data. Reflect recorded one architectural decision and generalized snapshot/session checks across both training paths.

### 2026-11-10 — Adapt budgeted sample export to general-refactor
<!-- concepts: scientific-outputs, prediction-provenance, branch-integration -->
- User identified codex/general-refactor as the required baseline. Both remote branches shared main 06360488 but had separate commits; five overlapping files conflicted. Integrated remote target 20acd567 into codex/training-samples while retaining the already pushed a10ecbcb history. The target branch itself is unchanged.
- Rebuilt export against ScientificOutput/_EvaluationRecord: preserve EpisodeSnapshot.prediction tuple for generation, keep CSV data in prediction_record, retain unavailable spread as None, preserve selected uncertainty/gates and paired winning-condition metadata, and use structured candidate_json including typed fields and sequences. Lookup uses its actual returned tuple; merely exposing predict_outputs does not imply that tuple lacks usable raw statistics. OOH exports cached positive overpotential, separately from the signed reward.
- PredictorTimer can implement a batch by serial predict calls. With export enabled the adapter performs the same timed scalar loop and captures each record immediately, before a single-entry plugin cache is overwritten. Native candidate-seeded shared batches remain shared. Regression tests verify no extra inference, RNG consumption, ledger changes or failure misalignment. Generation behavior and its column projection remain unchanged.
- Budget filtering, pre-update streaming, duplicate handling, archived rollback tails and checkpoint sample session IDs are retained. Existing source/environment/protocol checks are not bypassed for old checkpoints; documented that missing historical properties cannot be reconstructed.
- Independent review found no remaining actionable defect. Final full suite: 1903 passed, 5 skipped for missing external model/template assets, 24 existing deprecation warnings, 318.79 seconds. Ruff 0.14.3 passed over src/scripts/tests, and git diff --check passed. No real GPU/MD or scientific checkpoint accuracy test was run.
- First full run exposed a subprocess importing an older editable installation; stopped it and reran with PYTHONPATH=src. Reflection updated the existing imported-runtime pitfall and training-sample architecture decision rather than adding duplicate memory entries. Checkpoint captures the new baseline and exact validation command.

### 2026-11-11 — Implement reusable two-part HPO with independent candidate costs
<!-- concepts: hpo-budgeting, scientific-evidence, checkpoint-compatibility -->
- User authorized implementation of the agreed HPO v1 plan. Created isolated codex/hpo-v1 from runtime baseline 771d68d7; preserved the original checkout's unrelated changes. New installed CLI supports validate/plan/run/status/resume and separate ranges/search stages. YAML supplies generic property direction/threshold, scoring, strict efficiency limit, parameter ranges and bidirectional budgets. Scene constraints and predictor assets remain in base_config.
- Added immutable evaluated-candidate archives and independent train/generation ledgers. Every actual attempt is charged, including duplicates, retries and scaler-only preparation; only successfully evaluated canonical identities earn unique credit. Strict cap is ceil(ratio*B)-1, with impossibility checked after pending work settles. Frozen temperature-only generation counts its first training-seen material in its own budget.
- Added boundary diagnosis, independent Optuna studies per selected budget, full-grid finalist validation, generation temperature/quantity search and explicit convergence evidence. Reviews fixed cross-configuration false plateau claims, stale successful seed subsets, configurations unable to update due to insufficient budget/replay capacity, terminal result reconstruction, and unknown resume-time aggregation. No code-derived experiment can silently reset consumed costs.
- Validation: related regression 468 passed/1 external-asset skip; final frozen HPO suite 164 passed. Non-editable wheel console/module CLIs validated outside repository. All three actual dummy CLI campaigns completed four stages. Training budgets 48/64/96 and generation 8/16/32 were tested; each method correctly retained costs for six greedy generation efficiency failures. Model/record hashes and physical cost reports verified. A2C completed resume and separate ranges/search reuse produced no new candidate records or attempts. Detailed evidence is in docs/hpo_v1_validation.md.
- Development-time source edits initially caused the correct model-contract rejection; retained failed evidence, froze source and reran fresh campaigns without bypasses. Storage waits materially increased wall time, so timings are recorded as execution costs rather than a model-speed benchmark. All final Python source remained unchanged during validation.
- Per user clarification, delivered three standalone editable GlassNet HPO YAMLs referencing their benchmark scene paths; T3 threshold remains null, model paths and CTE/Tg inherit the scene. Real GlassNet scientific runs are intentionally left to the user. Reflection saved one decision and one validation pattern; checkpoint records completed local implementation, tests and next review steps. No commit, merge or push performed.

### 2026-11-11 — Publish the reviewed HPO implementation branch
<!-- concepts: hpo-budgeting, worktree-isolation, checkpoint-compatibility -->
- User explicitly requested commit followed by push. Publish the tested implementation, templates, documentation and session evidence on codex/hpo-v1 to the existing origin remote; no merge requested. Recheck tested source fingerprint and staged scope before committing. Reflection adds no new finding beyond the HPO decision and validation pattern already recorded.

### EARS — Commit Digest (2026-11-11 18:14)
<!-- concepts: hpo-budgeting, worktree-isolation, checkpoint-compatibility -->
- The global hook reported the original checkout's unrelated generated-CSV-columns commit. This worktree's requested commit is the HPO v1 implementation: independent cost ledgers, direction-aware scoring, evidenced range and budget decisions, frozen generation optimization, and strict resume contracts. The preceding implementation entry records the completed tests and scientific limits. Verify this worktree's actual HEAD before retrying a command reported as failed by the hook; preserve the original checkout. No new architectural finding beyond the recorded HPO decision and validation pattern.

### 2026-11-12 — Simplify HPO configuration and unify experimental repeats
<!-- concepts: hpo-configuration, scientific-evidence, checkpoint-compatibility -->
- User requested implementation of the revised interface: infer the single scientific objective by scene property name, keep threshold in evaluation, include threshold equality, use an internal mapping valid across signs, expose only total-score tolerance, and unify training repeats with separate generation repeats per model. Updated all six HPO templates; GlassNet scientific threshold remains null and its constraints/model paths remain in the scene.
- Added immutable reference quality calibration with archive/ledger validation and provenance checks. Mixed fractional/absolute phase budgets work without the old hidden fractional 100-candidate floor; CLI reports omitted infeasible tiers. Fixed range repeats do not silently append seeds. Generation uses the last explicitly authored strategy, persists selection through sorted config exports, and evaluates every frozen-model/repeat pairing.
- Independent review found duplicate TPE trials occupying multiple finalist slots; deduplicate before selecting top configurations. Full subprocess regression found generation-selection metadata incorrectly entering the oracle contract; classify metadata separately and lock effective selection only in the generation sampling contract. Invalid/partial reference archives cannot freeze quality scale; deleted calibration blocks cached or new jobs before additional sampling.
- After all Python edits were frozen, the complete suite passed: 2208 passed, 5 external-asset skips, 93 warnings, 686.41 seconds. Three actual dummy campaigns completed all stages using A2C temperature, bootstrap epsilon and MC top fraction. A2C verified two models times two sampling repeats. All model/archive/calibration hashes and physical cost sums matched; all completed resumes and A2C split-stage reuse consumed no new sampling. Evidence is recorded in docs/hpo_v2_validation.md. Ruff was unavailable in this interpreter; no lint pass is claimed.
- Real GlassNet inference was intentionally not run. Reflection added one interface decision and one metadata-contract pitfall, and extended the source/environment freeze pattern to subprocess regressions. Saved a checkpoint; this revision remains uncommitted and unpushed for review on codex/hpo-v1.

### 2026-11-12 — Keep HPO protocol limits internal
<!-- concepts: hpo-configuration, reproducible-seeds, validation-provenance -->
- User requested hiding the training range's extra-probe limit and both budget factors. Fixed these to 2 internally, removed the corresponding fields from all six templates, and reject retired fields in simplified YAML. Legacy v1 parsing and the separate generation range-probe control retain their existing behavior.
- Verified the exact exploration/validation cohorts derived from master seed 42 and three repeats; documented them together with budget-driven search rounds and per-frozen-model generation repetition. Reflection extends the existing HPO interface decision; no new pitfall or duplicate pattern is needed.
- All HPO tests passed: 310 passed, 69 warnings in 43.73 seconds. Six template schemas and three dummy resolved plans passed; git diff --check passed. Current package digest is d8b3f5748e3a0c36413bd85a92e5ddae6c0b7cf71f11d1973971813639a7a8e6. Earlier full-suite and actual campaign evidence belongs to the preceding source snapshot; these were not rerun for this schema-only follow-up. No commit or push performed.

### 2026-11-12 — Unify the public generation repeat field name
<!-- concepts: hpo-configuration, experimental-repeats -->
- User chose generation.repeats with the existing per-frozen-model meaning. Updated the public parser, six YAMLs, guide and existing regression inputs; normalized internal repeats_per_model retains its explicit meaning. Old public spelling is rejected rather than silently ignored.
- Simplified HPO regressions passed: 108 passed, 9 warnings in 9.69 seconds, including three frozen models times two repeats yielding six generation jobs. Six templates parsed and git diff --check passed. Reflection updated the existing interface decision; this routine rename adds no new pitfall. No commit, push or real GlassNet run performed.

### 2026-11-12 — Fix validation finalist count internally
<!-- concepts: hpo-configuration, finalist-selection -->
- User requested fixing per-round validation finalists at 3 without a public control. Added one internal constant, removed training.validation from the simplified schema and six templates, and updated the guide. Existing distinct/eligible selection and retained comparison panel remain; fewer than three eligible candidates uses the available count.
- All simplified HPO tests passed: 110 passed, 8 warnings in 7.83 seconds. Updated the existing deduplication regression to exercise the actual public plan and verify that only the top three distinct candidates enter validation. Reflection extends the existing interface decision, with no new pitfall. No commit, push or real model campaign performed.

### 2026-11-12 — Verify both DQN methods and publish simplified HPO
<!-- concepts: hpo-configuration, algorithm-parity, validation-provenance -->
- User requested applying the same strategy to DQN MC/bootstrap and committing then pushing. Independent review confirmed both already use the shared simplified parser and controller; preserved bootstrap-only target-update search and fixed scenario-derived gradient-step count. Extended existing schema/template tests across all three algorithms and all six templates, including internally fixed controls and public generation.repeats.
- Final relevant regression passed: 396 passed, 68 warnings in 35.68 seconds. Frozen package digest remains 81dd419e6177da9b87d716f3138d110677da21bec8d36effa85c2010bd69b27b. Reflection finds no new pitfall beyond the existing interface decision; all related templates are covered. Prepare the complete reviewed HPO simplification for the requested commit and normal push to origin/codex/hpo-v1; no merge or real GlassNet inference requested.

### EARS — Commit Digest (2026-11-12 15:37)
<!-- concepts: hpo-configuration, algorithm-parity, worktree-isolation -->
- The global hook again reported an unrelated generated-CSV commit from the original checkout. This isolated worktree's requested commit contains the reviewed shared HPO configuration, fixed protocol controls, seed/repeat semantics and scene-derived objective/generation selection. A2C and both DQN methods share the same policy while preserving algorithm-specific search dimensions. Relevant regression passed 396 tests; real GlassNet inference remains user-run. Existing memory records the interface and provenance decisions. Verify this worktree's HEAD before retrying a commit reported as failed by the hook; preserve the original checkout.

### 2026-11-12 — Confirm three sampling repeats per frozen model
<!-- concepts: experimental-repeats, hpo-configuration -->
- User confirmed generation.repeats should be 3 per frozen model. Updated the shared parser default and all six templates, keeping explicit overrides and Cartesian model-by-repeat semantics. Clarified conditional generation parameter boundary probes separately from budget expansion/repeats. Updated GlassNet template paths to the supplied coarse/medium/fine archive and dqn_bootstrap filename.
- Simplified HPO regression passed121 tests with8 warnings in7.73 seconds, including omitted/explicit3 producing nine jobs across three models and explicit2 producing six. Delivered standalone hpo_dqn_mc.yaml and hpo_dqn_bootstrap.yaml alongside updated scene artifacts; threshold remains user-owned null. Reflection updated the existing interface decision rather than adding a new pattern. This follow-up is uncommitted; earlier publication e0d67bf2 remains intact.

### 2026-11-12 — Internalize generation boundary probes
<!-- concepts: hpo-configuration, experimental-repeats -->
- User requested the generation range extension cap follow training's internal fixed policy. Fixed it at 2 per direction, removed the public field from all six templates and both delivered DQN HPO files, and retained generation.repeats3. Legacy v1 remains unchanged; simplified YAML rejects retired fields rather than silently ignoring user edits.
- All simplified HPO tests passed: 123 passed, 8 warnings in 9.04 seconds. Both delivered files resolve against the latest scene constraints using a transient test threshold; their delivered threshold remains null. Reflection updates the existing interface decision, with no new pitfall. No commit or push performed for this follow-up.

### 2026-11-12 — Publish generation settings correction
<!-- concepts: experimental-repeats, hpo-configuration, worktree-isolation -->
- User explicitly requested commit then push. Reviewed all 14 changed files and verified the tested source fingerprint d36cb3421288539990253b5954d0c6a2dda8cbb231008ab408fc647f17a29981 is unchanged since 123 passing tests. Independent parity review found no blockers; remote codex/hpo-v1 still points to the preceding e0d67bf2 publication. Commit the shared three-repeat default, internal two-probe generation limit, six templates, documentation and regression evidence; preserve original-checkout artifacts and unrelated work.
- Pre-commit reflection: the existing interface decision already captures both changes, so there is no additional pitfall or pattern. The global commit hook may report the original checkout's unrelated commit; verify the isolated worktree HEAD instead of retrying blindly. No merge or real GlassNet run is part of this publication.

### 2026-11-12 — Add optional bounded parallel HPO jobs
<!-- concepts: hpo-concurrency, deterministic-scoring, recovery-accounting -->
- User requested parallel independent range combinations and seed repeats because one GlassNet process underuses their GPU. Added one public parallel_jobs integer (default1), all six templates and both delivered standalone DQN YAMLs. One bounded pool covers initial range probes, fixed budget/validation/generation grids and random startup proposals; adaptive decisions remain ordered, with their repeats parallel.
- Split independent worker execution from coordinator-only ordered scoring. Independent review caught cleanup choosing a later calibration reference and existing terminal recovery erasing known nonzero exits; fixed both, preserving costs, artifacts and known timings without treating pending results as scored. Worker groups are cancelled and reaped on interruption. Reflection updates the interface decision and records the two generalized pitfalls.
- Frozen source de0877ab451bccee168e8c8dee02c92eca9a64ba246bc0589a3d766d762286d8 passed454 HPO/generation-selection/numerical-contract tests,77 warnings in30.92 seconds. Real three-algorithm serial/parallel dummy validation completed72 worker jobs with identical scientific outputs, unchanged frozen-model hashes and no new sampling on reuse. Results: /private/tmp/rlmat-parallel-runtime-sg8ncnnw/verification.json. Initial temporary A2C warmup0 fixture failed scaler fitting; corrected the fixture to2 and reran in a new directory. No real GlassNet or GPU speedup claim. Save the checkpoint per repository protocol; no remote publication was requested in this turn.

### 2026-11-12 — Verify underfilled parallel batches and publish
<!-- concepts: hpo-concurrency, boundary-testing, worktree-isolation -->
- User confirmed parallel_jobs10 may run fewer ready jobs and requested commit/push. Read-only review verified the queue never pads or waits for ten jobs. Added explicit0/1/3-job cases with a ten-worker limit, and clarified the user guide.
- Scheduler/controller regression passed18 tests with9 existing legacy warnings in2.19 seconds. No production source changed after the prior454-test and72-worker validation. Reflection finds no new pitfall beyond the existing global-cap decision. Publish both the implementation commit and this boundary-test follow-up to origin/codex/hpo-v1; no merge requested.

### 2026-11-13 — Bound HPO checkpoint history and preserve old-run recovery evidence
<!-- concepts: checkpoint-retention, hpo-recovery, disk-accounting -->
- User reported GPU disk exhaustion stopped all a2c/dqn_bootstrap/dqn_mc coarse/medium/fine campaigns. Root cause: JobRunner requests checkpoint frequency1 while both training paths preserve every numbered full-state snapshot; DQN repeatedly serializes the growing replay buffer. HPO scoring/generation does not use within-job checkpoint history.
- HPO now atomically overwrites the latest complete checkpoint without changing save frequency, budget, learning or public YAML. Non-HPO numbered history and generation's existing single-checkpoint behavior remain. A standalone standard-library dry-run/apply cleanup tool protects latest symlink targets and metadata references; it can be copied to old environments without changing their source fingerprint. No GPU-server files were accessed or deleted.
- Validation: 486 HPO/cleanup/numerical-contract/generation-selection tests passed with77 existing legacy warnings in63.13s. Separate related training/resume regression passed74 tests in54.07s. New actual CPU subprocess tests cover all3 algorithms: synchronized interruption and same-directory recovery retain identical weights, optimizer/replay, RNG, candidate archives and paid budgets. Atomic save-failure tests preserve previous checkpoint; ledger-ahead failures explicitly refuse rollback. Cleanup preserves original result artifact hashes. Test-only fixture derived iteration counts and greedy exploration were corrected before final passing run; production scientific settings unchanged.
- Recovery limit communicated: completed intact jobs can be reused; disk-full incomplete jobs can continue only with synchronized checkpoint/accounting. User must keep original source/config/assets for old campaign resume; changing to this source snapshot requires a new campaign under the existing strict contract. Actual server recovery remains unverified pending cleanup and original-version resume output. Reflection records the generalized retention/accounting pitfall rather than weakening recovery guards.

### 2026-11-13 — Restart old HPO campaigns with the bounded storage repair
<!-- concepts: checkpoint-compatibility, hpo-recovery, scientific-evidence -->
- User explicitly required restart and the checkpoint-retention fix together. Added restart --check-only plus restart/resume preflight; intact cached jobs are reused, synchronized incomplete jobs continue, and all blocked job paths/reasons are reported before any worker starts. Preserved fail-closed handling for lost unsaved updates, ledger-ahead archives, corrupt state and known terminal failures.
- Added an exact reviewed old5d→new fingerprint registry covering Campaign, training checkpoints, frozen model loading and generation checkpoints. Original manifest/artifact hashes stay untouched; migration evidence is separate and idempotent. Unchanged scientific/runtime/configuration contracts remain mandatory. Source freezing and bundled JSON avoid self-referential hashes; future changes require a fresh review, not a blanket bypass.
- Final source909f265f(package)/e5716b0e(worker) passed619 relevant regression tests with77 existing warnings in74.23s. Additional registry-target regression module passed27 tests. Exact old-source subprocess validation passed all3 train restarts and old-frozen-model generation, plus old-generation checkpoint continuation; completed jobs were byte-identical, candidates/costs/tensors equaled uninterrupted old controls, and no numbered history was added. Read-only final review found no material blockers. Evidence: /private/tmp/rlmat-oldnew-restart-0ozktp2x/verification.json.
- Updated reflection with controlled storage-upgrade decision, and retain the explicit limit that no software can restore never-saved updates from an incomplete old checkpoint. No real GPU-server data accessed/deleted. Save a session checkpoint and publish the bounded fix on the existing codex/hpo-v1 branch; no merge.

### EARS — Commit Digest (2026-11-13 10:32)
<!-- concepts: hpo-recovery, checkpoint-retention, source-compatibility -->
The commit hook reported the unrelated original checkout's generated-CSV commit, so that diff was not used as evidence for this worktree. This HPO repair retains one atomic latest training checkpoint per job and permits only the explicitly reviewed old-to-new source fingerprints to resume. Original manifests, candidate accounting, model hashes, and configuration contracts remain intact; unsynchronized or damaged jobs block before any worker starts. The final related regression passed 619 tests, and real old-code to new-code restarts for A2C, DQN MC, DQN bootstrap, and interrupted generation matched uninterrupted controls. Verify this worktree's HEAD before retrying a commit when the hook obscures the command result.

### HPO restart contract diagnosis (2026-11-13)
<!-- concepts: hpo-recovery, provenance, checkpoint-retention -->
The GPU user encountered the broad Campaign contract rejection before any checkpoint inspection. Verified published registry matches actual package and worker hashes. HPO frequency is 1: DQN per completed episode, A2C per completed batch/update. Added a read-only standalone diagnostic reporting actual imported package, saved/current source fingerprint, registered upgrade, manifest integrity, and exact plan/domain/asset/YAML differences. No production package Python changed, so existing exact compatibility stays valid. Added regression coverage for source upgrades, config/domain/model changes, YAML-only changes, corrupt manifest, missing environment, and no writes. Targeted diagnostic/compatibility/CLI suite: 48 passed. Actual server mismatch still requires the user's diagnostic output; do not assume corruption or relax contracts.

### Server restart source mismatch (2026-11-13)
<!-- concepts: hpo-recovery, source-fingerprints, schema-evolution -->
User's diagnostic shows intact manifest, unchanged YAML/domain/assets, and only missing old plan.parallel_jobs / plan.sources.parallel_jobs versus current1/default plus unregistered source change. Neither server package digest (d495c572... old,5621cee8... current) matched any of276 known commits after fetching integration history, or accessible worktrees. Missing-to-default1 means serial semantics but source compatibility cannot be inferred from that fact. Extended standalone diagnostic with tracked source blob comparison, ignored/untracked Python detection, and bounded recorded-invocation source history. Tests include ignored notebook backup files, actual source edits/deletions, archive-export exclusions installed packages without Git, and malformed provenance objects;53targeted tests pass. Production sources and registered hashes unchanged. Actual server file differences remain pending; no source pair was blindly registered and no experiment evidence changed.

### Audited legacy serial restart with runtime concurrency (2026-11-13)
<!-- concepts: hpo-recovery, source-fingerprints, concurrency -->
Server source evidence identified six legacy predictor modules rather than tracked edits. Recovered exact historical Git blobs and reproduced original d495c572... from50c25e9a+six and installed5621cee8... from1a3e26fd+six; recorded workers also use5d0d0dae+six. Registered six exact forward source pairs (three reviewed starting versions × clean/same-six variant), no cross-variant removal or arbitrary dirty-source allowance. A known old serial plan normalizes only two absent fields to1/default while original manifest and scientific contract remain intact. Added restart/resume --parallel-jobs as a runtime-only override with separate execution_options history; check-only and blocked jobs write nothing. Relevant regression:668passed,77existing warnings. Three actual old+six training restarts at parallel_jobs10 match old uninterrupted controls exactly in archives/counts/modeltensors, preserve completedjobs and originalmanifest, and create no additional numberedcheckpoint history. Oldmodel generation and interruptedgeneration also pass. Evidence /private/tmp/rlmat-preparallel-restart-0au08yu6/verification.json; actual GPU checkpoint integrity still requires user preflight.

Mixed-version real fixture also passed: original50c+six campaign with a5d+six synchronized worker resumed at parallel10, preserving prior evidence and matching uninterrupted controls. Source freeze unchanged. Use /opt/anaconda3/bin/python for YAML checkpoint writing; system python3 lacks PyYAML.

### Diagnose the one remaining generation restart blocker (2026-11-13)
<!-- concepts: hpo-recovery, generation-accounting, read-only-diagnostics -->
User check.results confirms the reviewed legacy source/serial migration and parallel_jobs10 were accepted;698 jobs are CACHED and only generation jobdd2b3a16877e54f40cdc52f3 is BLOCKED, with disk attempts7/unique7 differing from checkpoint accounting. This report does not include checkpoint counters or establish recoverability. Audit confirms unique observations/ledger are persisted before the generation RNG/cache checkpoint, so this mismatch does not prove frozen training weights were lost. Unique-success archives cannot reconstruct omitted duplicate/failure/pending attempts.
Added standalone scripts/diagnose_hpo_job.py, outside the frozen production source: one trusted job only, CPU checkpoint/tmp inspection, signed counter differences, exact archive/prefix fingerprints and identities, frozen input hashes, bounded observation/timing/error summaries; never restore RNG, instantiate predictors, repair files or promote tmp. Process full checkpoint payloads sequentially to avoid retaining two large replay buffers. Reflection updates the existing retention/accounting pitfall rather than duplicating it.
Relevant regression:143 passed in11.58s. Independent fixture derived from a real historic generation checkpoint reports synthetic stale3/3 versus disk4/4, matching checkpoint prefix and complete tmp, matching frozen input hashes, and byte/mtime-identical artifacts before/after. Fixture /private/tmp/rlmat-job-diagnostic-k4iwdsbd; report /private/tmp/rlmat-job-diagnostic-k4iwdsbd-report.json. Initial local unpickle accidentally used the unrelated checkout's package and lacked _EvaluationRecord; rerunning in the active worktree with PYTHONPATH=src succeeded. Diagnostic deliberately does not override the user's package path and reports any implicitly loaded RL package. Production package hash remainsf46e85e2ade8649a7daf97bd1e5b589de4ce21f43d0e85359593aa847636af7c. No server experiment file has been inspected directly or modified; precise repair remains pending single-job server evidence.


### One-observation generation checkpoint repair (2026-11-13)
<!-- concepts: hpo-recovery, rng-replay, paid-accounting -->
The user's per-job report establishes intact cp6 and complete paid records7, a corrupt128-byte tmp, no duplicate/pending/failed requests and unchanged frozen policy/scaler. PredictorTimer isolates oracle RNG from policy RNG, permitting a bounded replay of one fixed-policy episode with its already recorded reward. Added standalone recovery outside frozen src: match original contracts/runtime/assets; reproduce prefix cache/ledger; forbid predictor calls; require exact raw candidate, typedidentity and formula; back up all job evidence and atomically replace only generation checkpoint. No paid budget rollback, no attempt to repair unsaved training updates.
Independent review closed nested group-filter scope, tail uncertainty validation, late BLAS environment setup, and final external model/config recheck gaps. Serialization verification includes dict-subclass scientific outputs and cache order. CPU real-worker failures for all three algorithms reproduce correct cp7 and unchanged future candidates without re-evaluation; ordinary restart/preflight/compatibility diagnostics regression passed138. Fresh-process CLI on a DQN fixture also proves readonly6to7 validation, zero oracle calls. Actual server recovery remains user-run; original source fingerprints unchanged. Reflection updates the existing retention pitfall and adds the bounded recovery decision rather than weakening general resume checks.

Final repair integration/IO suite41passed in45.03s; with existing regression138, total179passed. No production source changes. Prepare publication on codex/hpo-v1; server apply remains pending.

### EARS — Commit Digest (2026-11-13 13:45)
<!-- concepts: hpo-recovery, rng-replay, worktree-isolation -->
The global hook again reported the unrelated original checkout's generated-CSV commit. This isolated HPO worktree contains only the reviewed one-observation recovery scripts, tests, docs and memory. Preserve the original checkout. The decision is to reconstruct the proven frozen-policy RNG/cache gap using an already paid reward, with exact prefix/runtime/assets checks and a backed-up atomic checkpoint replacement; never erase paid costs or infer lost training updates. Final validation179passed, production source digest unchanged. Verify this worktree HEAD before any commit retry.


### 2026-11-13 — Fresh HPO native restart with cooperative stopping
<!-- concepts: hpo-recovery, graceful-shutdown, checkpoint-retention -->
- User explicitly accepts recomputing existing campaigns and ends old disk-full/glibc recovery work. Scope is native restart and no per-step full checkpoint accumulation; no old campaign data or unrelated checkout was modified.
- Confirmed existing HPO retention overwrites checkpoint.pt per complete training unit and generation_checkpoint.pt per evaluation wave. Found normal Ctrl+C previously killed active workers mid-unit, so paid ledger and model state could diverge even without a storage fault. Added worker signal deferral until atomic complete checkpoint, parent PID-only cooperative stopping, SIGTERM routing, and second-Ctrl+C forced group cleanup. Initialization/warmup waits for the first complete checkpoint; no extra YAML controls or learning/budget changes.
- Independent review caught interruption at terminal completion: parent KeyboardInterrupt is control flow, not a worker failure. Preserve it separately when worker finishes normally or settles expected efficiency/numerical terminal outcomes; keep exit codes, hashes and all paid evidence. Repeated worker SIGTERM is idempotent for scheduler broadcasts. Successful terminal exports can finalize on restart without resampling.
- Final frozen-source validation: 169 related tests passed (9 existing warnings), plus 35 integration/compatibility tests passed, total204. Real CPU dummy subprocess cases cover all three algorithms, training/optimizer/RNG/candidate equivalence against uninterrupted controls, generation continuation, serial final-batch interruption, and parallel controller SIGTERM with no orphan workers. No real GlassNet/CUDA run claimed. An earlier in-progress integration run correctly rejected source edits while another agent was editing; after freezing code all final cases passed.
- Historical exact source-upgrade registry stays pinned to daa04012 reviewed targets; tests now prove no implicit upgrade to this new source, including the six-extra-predictor variant. Fresh runs require new empty output directories; native resume continues under unchanged code/config/assets. Hard kills, disk full and power loss remain outside graceful-stop guarantees. Reflection updates the terminal-recovery pitfall and records the revised user scope.


### 2026-11-13 — Remove retired HPO recovery tooling
<!-- concepts: hpo-recovery, dependency-cleanup, scientific-contracts -->
- User explicitly requested removing the old repair additions after choosing to recompute old campaigns. Removed five standalone repair/diagnosis/pruning scripts, their five direct test modules, the source-upgrade Python/JSON registry, registry tests and old serial-upgrade tests (14 retired files total). Removed migration reporting/history, legacy-plan normalization, source opt-ins and JSON package data. Native restart/check-only, exact manifest/accounting checks, cooperative stopping, runtime concurrency and latest-only checkpoint behavior remain. No experiment directories or unrelated checkout changed.
- Replace source-upgrade comparators with a shared strict JSON contract comparison; bool/int mismatches and nonfinite values remain rejected. Added tests proving model loading and generation reject changed code, assets, seeds and runtime before restoring state, including HPO paths. Keep native terminal-result recovery and failure diagnostics; these are not historical repair exceptions.
- Dependency-order review initially refused module deletion while it believed references remained; explicit absolute-path checks established controller/import/resource cleanup before the now-unreferenced modules were deleted. Final worktree application uses one complete dependency-consistent patch. Independent final review found no actionable issues and executable/docs references to retired helpers are absent.
- Final frozen-source regression:605passed,77existing warnings in244.07s across all HPO tests plus exact resume, model/numerical contracts and generation selection. A fresh wheel built and installed outside the source checkout, includes native restart/stop, omits the retired module/registry, and installed CLI validates the dummy A2C plan without predictor evaluation. No real GlassNet/GPU experiment run. Reflection marks old migration/repair decisions superseded and removes stale operational guidance from active memory.


### EARS — Commit Digest (2026-11-13 18:08)
<!-- concepts: hpo-recovery, graceful-shutdown, worktree-isolation -->
The global hook again reported the unrelated original checkout's generated-CSV commit. This HPO worktree contains the requested native cooperative stop/restart and removal of retired repair/migration tooling, with strict original input/source/accounting contracts and bounded checkpoint retention preserved. Final605tests passed, installed-wheel CLI validation passed, and all94production source files match that validated snapshot. Keep the unrelated dirty checkout untouched. User now authorizes commit and push on codex/hpo-v1; verify this worktree's actual HEAD before retrying because the hook obscured the commit command result.


### 2026-11-15 — DQN performance optimization with audited native restart
<!-- concepts: checkpoint-performance, scientific-equivalence, hpo-restart -->
- User requests faster MC/bootstrap training and continuation of currently running slow HPO after a normal stop. Work is isolated on codex/dqn-hpo-performance at ba6bc1cf; unrelated peptide and HPO worktrees were preserved. This is a new narrow source-upgrade request, not revival of the retired disk-full/glibc repair tooling.
- Shared checkpoint path now packs replay columns with lossless selective zlib compression and pickle protocol5, transparently restoring original dictionary rows. Candidate archive hash is maintained incrementally after durable appends, verified in full once on restore; PredictorTimer avoids copying cumulative sets before replacing them. Bootstrap caches exact scalar target forwards with bounded LRU memory and clears after every target copy. Learning rules, update counts, RNG, budgets and save cadence unchanged. Separate checkpoint timing log records preparation/packing/serialization/replace/bytes; telemetry I/O errors warn without suppressing a committed cooperative stop. Original structure timing functions remain unchanged.
- Source evidence identifies clean tracked ba6bc1cf plus exactly six obsolete predictor modules, all recovered byte-identically from Git history and unused by builtin GlassNet. User server package0570e95.../execution8315d282... is now precisely registered alongside clean baseline. Exact target inventory is sealed; config/runtime/models/seeds/scientific contracts remain strict. Original manifests/results are immutable; only actual restart writes an independent source-upgrade receipt.
- Final regression757passed with77existing legacy warnings in245.86s. Separate exact old→new native CLI integration passed MC/bootstrap for clean source and server-retained six-file source (four full scenarios): readonly preflight, real SIGTERM boundary, exact final candidates/weights/target/Adam/replay/RNG/accounting compared with old uninterrupted controls. Dedicated compatibility110passed, including fail-closed variants. Wheel built/installed into isolated target, validates both baselines and dummy MC plan. Source stayed frozen throughout final runs.
- Local synthetic20k-row checkpoint median save0.919→0.351s including packing/compression;69.76→9.58MB. This is local CPU/storage evidence, not measured server GlassNet/CUDA/NAS speedup. GPU-server artifacts were not modified. Normal DQN shares code; default checkpoint frequency0 avoids periodic saves, whereas HPO saves every complete DQN episode.
- Reflection updated project and automatic memory. Restore steps: stop old controller once and wait; install this exact release without changing YAML/assets/environment; run native restart --out ORIGINAL --check-only, then restart. Later source edits must not silently regenerate approval hashes.

### EARS — Commit Digest (2026-11-15 09:36)
<!-- concepts: checkpoint-performance, hpo-restart, worktree-isolation -->
The global hook reported an unrelated generated-CSV commit from the default checkout, not this isolated performance branch. Preserve that checkout. This branch contains only the validated replay serialization, cumulative snapshot cost reductions, exact bootstrap target cache and narrowly audited native source upgrade. Final validation757tests plus four real old-to-new equivalence scenarios and installed-wheel checks passed; source inventory remains sealed. Inspect this branch HEAD/status before retrying the local commit, because the hook obscured the command result.


### 2026-11-18 — Unified material groups and removal of retired compatibility
<!-- concepts: chemical-amounts, structure-pipeline, schema-cleanup -->
- Implemented the discussed composition amounts and categorical assignments API, parent/novel peptide assembly, singular composable POSCAR pipeline and explicit LiPS temperature properties on codex/unified-material-groups. Original dirty checkout is untouched. All 36 local full scenario configs pass configuration/domain/structure metadata auditing; preexisting proprietary ignore rules are preserved.
- User explicitly confirmed “Remove retired compatibility code.” Deleted superseded composition/integer/sequence engines, old standalone structure builders, oxygen-last/SSE filter compatibility, old OOH wrapper and migration utility; migrated consumers, docs and meaningful tests. New descriptor contract is v4. Removed settings reject explicitly; unrelated training aliases and sealed historical source evidence stay intact.
- Initial cleanup full run found 28 remaining old-API test fixtures (2496 passed). Ported their scientific, worker, uncertainty, cache and provenance assertions to the current pipeline. Frozen full suite then passed 2523 tests, with 3 unavailable external-asset skips and 76 existing HPO warnings in 592.78s (/tmp/rlmat-cleanup-final.xml).
- A read-only audit additionally found PhasePatternFilter still inferred old fractional units from 1 minus the last action. Fixed it using actual accumulated amounts and normalization of the whole candidate; integer Ni1Fe1 total2, repeats, arbitrary positive totals, zero actions and invalid chemistry are covered. The affected 268-test suite passed after applying this final fix (/tmp/rlmat-cleanup-phase-final.xml). No later production edits.
- Final installed-wheel verification passed outside the checkout: 14 current modules load from the installed wheel, all 13 retired modules are absent, and the installed Ni1Fe1 phase regression passes. All 94 packaging-source hashes stayed unchanged (/private/tmp/rlmat-wheel-check-j_dkoo0c/verification-report.json). Python AST and diff-whitespace checks pass. Ruff is unavailable in this interpreter. Real DeepMD/GP/GlassPy/MD assets were not evaluated; software checks do not establish numerical production parity.
- Reflection records actual-amount filter normalization, historical fixture isolation and deterministic chemical identities; checkpoint updated. No commit, merge or push requested or performed.


## 2026-11-18 — Standard inline properties and checkpoint cache ownership
<!-- concepts: configuration-contracts, scientific-model-sharing, checkpoint-accounting -->
Removed flat predictor expansion and named model registries. Twenty-five full scenarios now use inline properties/models, with model loading and identical-condition outputs reused internally. The attached perovskite MD/opt/reward values and actual two samples are preserved. Full-suite migration exposed a real cache-resume mismatch: old DQN checkpoints only captured _cache, while the shared engine stores _stats_cache/_batch_stats. Training now shares result-cache snapshots with generation; exact weight, RNG and ledger checks remain. OOH canonical FQN dispatch and partial-constructor cleanup were also corrected. Initial full run: 2578 passed, 20 failures, 3 external-asset skips; failures included the cache regression and retired-format fixtures. Final frozen-source suite:2606 passed,3 external-asset skips,76 existing warnings in730.76seconds; see /tmp/rlmat-standard-properties-final.xml. After a docstring-only cache-ownership correction, final offline wheel validation passed (/private/tmp/rlmat-standard-wheel-sk_2z20h/verification-report.json); all94 packaging hashes stayed unchanged during that check. The25-file review ZIP is byte-identical to current configs.


## 2026-11-18 — Reward-only coefficients
<!-- concepts: configuration-ownership, feasibility-gates, regression-validation -->
Removed propertyweight parsing, fallback maps and internal storage from the engine, schema, HPO objective inference and benchmark reporting. Reward terms now exclusively own coefficients; a sole property defaults to1 and multi-property weighted/gated objectives require explicit terms. Removed13redundant propertyweights across29configs while preserving existing coefficients/scientific/training settings. Perovskite score remains an unscaled gate statistic; ActMOF remains q/100000. Review found that unused/gate-only objective transforms could still fail on unavailable uncertainty; now only referenced reward objectives are adjusted, preserving raw gates and all scientific outputs.
Validation:218core tests and433consumer tests passed. Full suite produced2630passes,5metadata-fixture failures and3unavailable asset skips in603.66seconds. All5failures shared one indirect multi-property fixture; adding explicit equal reward coefficients fixed all15metadata tests without production changes. Combined unique verification is2635passed/3skipped, recorded in /tmp/rlmat-reward-only-final-verification.json. Offline installed-wheel checks passed16schema/runtime retired-format rejections and actual reward/model-sharing probes; final94packaging hashes match that wheel. All29config/domain audits pass;25config review ZIP and combined YAML exactly match current files. Reflection updates coefficient ownership and gate-only uncertainty guidance. No commit, merge or push performed.


## 2026-11-18 — Verify actual repository YAMLs and keep changes local
<!-- concepts: configuration-ownership, local-artifacts, submission-scope -->
User asks that YAML configs be updated in the repo even though they will not be uploaded. Verified the actual codex/unified-material-groups configs directory, not only the ZIP:25application files exactly match the final bundle and use groups/optionalstructure/properties/reward with no retired model/propertyweight syntax.29application/support YAMLs validate. Current application files are5tracked,6ignored,14untracked; no config changes are staged. They were already up to date from the implementation, so no content rewrite was needed. Recorded the user's local-only submission constraint while preserving Git status/ignore rules and the unrelated original checkout. Routine verification found no new technical pitfall.


## 2026-11-18 — Plain filter lists and consistent training controls
<!-- concepts: constraint-composition, training-phases, schema-cleanup -->
User requested removal of unused phase_patterns and explicit chain. Read-only inventory found no such declarations in all40local YAML files. Deleted both runtime modules/factories/registrations and superseded tests, moved group storage to plain filters lists, and consolidated strict subset/mutation/empty-result validation in constraints.base.apply_filters. Both chemical and categorical groups use implicit AND. Counting/HPO consumers now check list truthiness; three scientific built-ins remain. Scientific intervals and unknown-chemistry policies are unchanged.
Audit exposed REINFORCE/A2C scaler warmup occurring before the constrain_training toggle. The flag now applies once before all training collection; generation restores true. Six actual tiny experiment tests cover all3methods × bothvalues, filter invocation counts, warmup observations, generation, and intrinsic oxygen bounds.
Final validation:500unique tests passed (196focused,281integration,23cross-formula),29config/domain audits passed,117source/scriptPython files parse, diffcheck clean, and a fresh wheel contains neither deleted module. Evidence: /tmp/rlmat-filter-cleanup-verification.json. Existing YAMLs already use the required flat list; no config content edits, staging, commit or push. Reflection saved the implicit-AND decision and generalized early-phase toggle pitfall; checkpoint updated. Historical sealed source hashes and dated evidence remain unchanged.


## 2026-11-18 — Configuration presence is the only filter switch
<!-- concepts: configuration-ownership, schema-cleanup, scientific-provenance -->
User superseded the phase-specific design: listed filters apply everywhere, and an absent or empty list skips optional scientific filtering. Removed constrain_training from schema defaults, CLI, experiment, baseline, contract and benchmark consumers. Deleted internal constraints_enabled fields, property and branches. Only explicit retired-key rejection remains. Removed the flag from three oxide YAMLs; intrinsic feasibility and reward gates remain independent.

The broader audit found three unused parallel settings: workers_per_device (fixed at one), min_speedup (ignored), and min_successful_configs (ignored). Deleted their compatibility parsing, warnings and unused fields, and simplified worker keys to GPU indices. One worker per GPU and acceptance of any nonempty successful ensemble remain. Also removed LiPS --no-geo-opt, which bypassed configured structure steps; relaxed and unrelaxed cases now follow the presence of geo_opt. Meaningful unique, train_count_duplicates, relax_cell, energy_per_atom, allow_alloys, keep_scratch and HPO controls remain.

Validation: 543 unique tests passed (272 presence/schema, 127 parallel, 11 LiPS, 133 integration/resume/HPO). The initial focused run had one environment-only import failure from missing PYTHONPATH; rerunning the whole suite with the correct worktree path passed. All 29 config/domain audits passed. The 25-config review ZIP and combined YAML are refreshed and match repository files. A fresh installed-wheel probe passes, and all 90 source Python files match final code. All 117 source/script files parse; diff checks are clean. Evidence: /tmp/rlmat-filter-presence-verification.json. No scientific production models were evaluated. No configs were staged and no commit, merge or push was performed. Reflection supersedes the old toggle guidance and records the no-op cleanup; checkpoint updated.


### EARS — Commit Digest (2026-11-18 16:22)
<!-- concepts: configuration-ownership, schema-cleanup, worktree-isolation -->
The user authorizes a local commit of the completed unified groups, explicit property/reward schema, pipeline and filter-presence cleanup. Stage source, tests, documentation and recorded validation only; all configs/ edits remain local and uncommitted. Latest source validation covers543unique focused tests,29config/domain audits and final installed-wheel parity. No merge or push is authorized. The global EARS hook again returned the unrelated original checkout's generated-CSV commit; leave that checkout untouched and verify this worktree's actual HEAD before considering any retry. Existing memory already records the architectural choices and scope, so no duplicate lesson is needed.


## 2026-11-18 — Canonical training settings and opt-in duplicate counting
<!-- concepts: configuration-ownership, training-budgets, checkpoint-contracts -->
User requests one gamma, no extra exploration quota, fixed internal prediction cache200000, automatic generated CSV fields, positive-only duplicate-counting flag and no old training aliases. Removed schema/readers/defaults/aliases/reexports/CLI paths and downstream HPO/script handling. DQN and PG warmup settings are independent. Generation has one num_gen_eps argument and loop. Duplicate counting now defaultsfalse in schema and Python APIs; explicit YAMLtrue or --train-count-duplicates enables it. Shared gamma is explicitly frozen in the learning execution contract so resume cannot silently change discounts.

Migrated24of40local YAMLs, preserving active peptide gamma1.0 and combined generation quotas HEA250/dummy30/multigroup20.29scenario/support audits pass;25fileZIP+combinedYAML refreshed and verified. All configs remain local-only, unstaged. Installed-wheel checks from an unrelated directory pass canonical config/import/retired-key checks, fixed cache and current generation signature; all92packaging input hashes still match. Sealed historical fixtures/hashes remain unchanged.

Validation:177schema/CLI and301downstream tests passed. Full suite initially2674passed/11failed/3asset skips in631.57seconds; all11failures were old fixture assumptions about duplicate accounting. Fixed-count tests opt in explicitly; logging tests assert all actual episodes and counted unique totals. Corrective suites4+38+31passed, giving2685unique passes/3external-asset skips with no unresolved failures. No production changes after the full run began.117source/script Python files parse and diff checks pass. Evidence:/tmp/rlmat-settings-final-verification.json. No scientific production inference. Reflection updates duplicate defaults and shared-discount resume membership; checkpoint saved. This follow-up is uncommitted on top of d6aa69c4; no new commit or push.


### EARS — Commit Digest (2026-11-18 16:59)
<!-- concepts: configuration-ownership, checkpoint-contracts, worktree-isolation -->
The user requests a local commit of the verified training cleanup: one gamma and generation quota, fixed internal cache, automatic CSV columns, opt-in duplicate counting, and removal of retired training aliases. Shared gamma remains explicitly included in the resume learning contract. Validation records2685unique passing tests and3external-asset skips,29config audits, and installed-wheel parity. All configs/ changes remain local and excluded; no push or merge authorized. Reflection is already recorded in decisions/pitfalls, with no new technical lesson this commit-only turn. The global EARS hook again reported unrelated original-checkout history; leave it untouched and verify the intended worktree HEAD before retrying.

### EARS — Session Start (2026-11-20 13:30)
<!-- concepts: reward-calibration, value-normalization, exact-resume -->
- Task: Complete the authorized Step1 implementation and obsolete-code cleanup on codex/step1-normalization based on codex/unified-material-groups.
- Why: Reduce scenario-specific RL tuning while keeping scientific priorities and gated rewards explicit. Recover partial implementation after interrupted turns.

### 2026-11-20 — Implement automatic reward calibration and PopArt
<!-- concepts: value-normalization, calibration-lifecycle, checkpoint-contracts -->
- Implemented authorized Step1 on codex/step1-normalization at the c76614665 unified-material-groups base. Native gate decisions stay fixed; pilot observations (including scientific failures) freeze reward calibration, and Q/critic learning uses optional PopArt. GlassNet maximizes T3 with only CTE/Tg gates; perovskite uses aggregate uncertainty-adjusted delta utility.
- Calibration checkpoint settlement persists raw observations, RNG, predictor ledger and paid candidate identities before freezing. DQN reuses pilot trajectories in warmup, A2C charges them to budget without on-policy updates. Generation and HPO load the same hash-bound calibration. Refuse a pilot resume if the evaluation log advanced outside the checkpoint.
- Removed inert DQN-MC target allocation/copies, unused MSE alias, unused batch-calibration entry point, duplicated diagnostics, superseded GlassNet gate/scale/penalty declarations and six retired oxide variants. Preserved active legacy reward contracts.
- Final focused regression suite 258 passed. Earlier broad run had 2656 passes and 19 skips; its 37 failures cleared targeted reruns or the five local ActMOF/peptide fixture overlays absent from the source commit. Full suite was not repeated after final edits. Synthetic 900-case reward-scale benchmark ran with finite losses but did not demonstrate lower sensitivity. No scientific-model evaluations ran.

### EARS — Commit Digest (2026-11-20 15:43)
<!-- concepts: reward-calibration, value-normalization, checkpoint-contracts -->
Separate the frozen scientific reward from the adaptive learning scale. Bind the calibration to the learner and generation contracts, and carry paid pilot observations forward through resume. The Step 1 code, cleanup, and prior reflection are in the feature commit. The final focused run passed 258 tests. The synthetic scale benchmark did not establish lower sensitivity.

### 2026-11-24 — Separate PopArt calibration from fixed RL budgets
<!-- concepts: calibration, training-budgets, exact-resume -->
- User requests 100 distinct valid calibration candidates before A2C, DQN-MC and DQN-bootstrap, excluded from the RL allowance. Removed pilot injection into learner replay/seen sets, the DQN warmup floor of 100, and pilot contributions to HPO scores/efficiency/minimum budgets. Configured DQN warmup remains inside the RL allowance and must be at least one for state scaler fitting.
- Added reward_calibration_budget.json for independent attempt/evaluation costs. HPO reporting includes calibration separately; zero-training-attempt pilots can stop/resume. Both direct resume and HPO restart reject report/checkpoint disagreements, preserving failed-write evidence. Execution contracts explicitly name outside_training_budget accounting; old runs require their archived protocol or fresh output directories.
- Validation: 442 distinct targeted tests passed across calibration, learner budgets, HPO, schema, PopArt, exact resume and reproducibility. The initial broader run found one stale generated documentation row; corrected it and reran that check successfully. Final resume/report guard passed its two corruption tests and both DQN-MC pilot interruption checkpoints. No scientific production training ran.
- Reflect: updated decision-step1-calibration-lifecycle-001 in place, replacing its obsolete pilot reuse/accounting rule. Generalized the budget separation across learner entry points, HPO ranges, archives, cooperative shutdown, restart auditing and physical-cost reporting. Saved a local checkpoint; no commit, merge or push performed.

### 2026-11-24 — Pilot-initialized adaptive gradient clipping
<!-- concepts: adaptive-gradient-clipping, calibration, exact-resume -->
- Implemented the user's single gradient_clipping setting: none preserves existing updates; clipping uses independent adaptive controllers for online Q, actor and critic. No fixed-threshold option or public percentile/window parameters. Remain on codex/step1-normalization in its existing worktree.
- Reuse the same 100 distinct reward-calibration trajectories for gradient probes; raw rewards collect one separate diagnostic pilot without changing rewards. Fixed disposable network copies perform forward/backward only, with pooled copy-only PopArt coordinates and pilot-wide actor standardization. Live weights, normalizers, gradients and RNG are preserved. Pilot trajectories never enter replay or training sample exports and never charge RL/HPO candidate budgets; overhead is reported separately.
- Startup cap is the 90th percentile of positive pilot norms. After 20 positive observations in the previous 200 successful updates, adapt from their raw pre-clipping norms. The current gradient cannot set its own threshold except the documented unresolved all-zero startup fallback. Clip before Adam; commit history after finite optimizer results. Validate both A2C gradient paths before either optimizer step. Save controller/profile state for exact resume and expose clipping/startup-source/update-norm diagnostics.
- Validation: 528 distinct focused tests passed: 60 controller/probe, 64 pilot/restart, 216 config/schema/runtime contract, 9 clipping runner integration, 91 value/budget/capture, 7 existing reproducibility, 14 trainer wiring and 67 downstream CLI/export/cooperative-stop/checkpoint tests. Resume is bit-exact for MC, bootstrap and A2C with raw and PopArt targets. Two earlier calibration resume failures were concurrent source-fingerprint changes; all 13 original calibration tests passed after source freeze. Compilation and diff checks pass. No real scientific model or GPU performance run was performed.
- Reflect: added decision-gradient-clipping-001, updated the raw-mode exception in decision-step1-calibration-lifecycle-001, and reused the existing freeze-source validation pattern. Saved a checkpoint with the implementation and validation state. Changes remain uncommitted; no merge or push.


### EARS — Session Start (2026-11-25 11:18)
<!-- concepts: adaptive-gradient-clipping, git-publication, worktree-isolation -->
- Task: Commit and push the completed adaptive clipping changes on codex/step1-normalization, as requested by the user.
- Why: Publish the verified generalization work while preserving the calibration-only 100-candidate pilot and existing branch.


### 2026-11-25 — Publication reflection
<!-- concepts: adaptive-gradient-clipping, git-publication, worktree-isolation -->
The user requests publication of the completed clipping work on the existing branch. Prior validation covers 528 unique passing tests; no implementation changed in this publication turn. The existing decision-gradient-clipping-001 records the architecture and isolation rules, so reflection adds no duplicate memory. Preserve the unrelated local launcher, older checkpoint and historical trace edits.

### 2026-11-25 — Implement Step 3 and remove superseded exploration controls
<!-- concepts: adaptive-exploration, configuration-cleanup, exact-resume -->
- User authorizes implementation on codex/step1-normalization and complete removal of unused repeat-penalty/epsilon controls. Starting commit381a8c198 includes pilot-based gradient clipping; existing trace changes and untracked checkpoint/replicate script are preserved.
- Implementation split: shared entropy sampler/controller; DQN/PG learner and generation integration; configuration/HPO migration; runner/checkpoint/provenance/docs and complete validation. Public exploration inputs are initial training/generation entropy targets and fixed/adaptive selection; algorithmic constants are versioned internally. Scientific reward gate penalties retain their meaning.


### 2026-11-25 — Implement Step3 adaptive entropy and remove obsolete exploration controls
<!-- concepts: adaptive-exploration, configuration-ownership, exact-resume -->
- Implemented on codex/step1-normalization: shared legal-action H/log(N) sampler, on-policy PG entropy coefficient feedback and observational outer target adjustment. Only exploration_target, gen_exploration_target and exploration_adaptive remain public. Epsilon schedules, repeat-visit shaping, raw-temperature/top-fraction generation, selection metadata and associated HPO/checkpoint/launcher paths are removed; retired YAML keys reject explicitly.
- Outcome updates occur once per complete collection block; no old-target prefetch is credited to new trials. Final postfilter feasibility reaches HPO and normal generation without additional probes. Paid calibration/training identities seed global novelty while learner and output budgets stay phase-local. Controller/profile/history persist through exact resume and frozen weights carry primitive novelty archives.
- The review found finite entropy could still yield nonfinite backward gradients for extreme float32 logits; entropy reduction now uses float64. Actor sampling and log-probability distributions remain on-policy. Scientific gate penalties retain their configured meaning.
- Migrated28 tracked YAMLs with unchanged groups/properties/reward/structure. Recovered5 original ActMOF/peptide scenario overlays from the existing unified-material-groups worktree and migrated only exploration fields; source files and chemistry/budgets are unchanged. Updated the existing untracked replicate launcher to remove automatic exploration overrides.
- Validation: initial full suite2896passed/41failed/18skipped; all41 failures resolved in targeted reruns (3 compatibility fixtures,34 missing-config tests,4 sample/PG API assertions), yielding2937distinct passing tests and18existing private-config/external-asset skips. No production Python source changed after the full run began. Ruff0.14.3, compileall, shell syntax and diff checks pass. Evidence:/private/tmp/step3-final-verification.json. No real scientific training or performance claim.
- Reflect saved2 actionable pitfalls and1 decision, updated auto-memory, clarified calibration budget-vs-novelty ownership. A local checkpoint records state. No commit, merge or push performed.


### 2026-11-26 — Prepare supplied GlassNet configs for all-three-upgrade HPO
<!-- concepts: adaptive-exploration, hpo-configuration, scientific-comparisons -->
- User supplied three base and three HPO YAMLs and requests renamed _popart_exploration variants. Added six portable sibling configs under configs/hpo/glassnet_popart_exploration; base references resolve relative to each HPO file. Removed retired exploration fields, enabled PopArt/clipping/adaptive exploration, and retained scientific gate penalties. No runtime code changed.
- Preserved the supplied T3-minimization objective, three gates, evaluation threshold, fixed HPO budgets (A2C916/MC115/bootstrap458), generation500, scoring, repeats and search allocation. Preserved standalone base budget10000. Pinned every built-in learner search dimension to supplied base values because omitted HPO ranges retain defaults. Only training exploration_target searches (initial0.1..0.9, legal expansion0..1); generation uses built-in entropy targets. These supplied settings are not independently verified as Step1+2 winning artifacts.
- Fixed DQN warmup fractions100/115 and100/458 retain100 warmup candidates, leaving MC15 and bootstrap358 online. Documented MC's limited outer-adaptation evidence rather than silently raising historical budgets.
- Validation: all three actual CLI validate commands pass, exact domain143096; runtime resolution/preflight at targets0,.1,.5,.7,.9,1 passes. Structural comparisons confirm unchanged scientific sections and HPO resource/scoring settings. Independent review confirms only exploration is variable. Exported six-file ZIP and validation/plan JSON under outputs/glassnet_popart_exploration_20261126 in the main checkout. No scientific training, commit, merge or push.
- Reflect: reviewed existing Step3 and clipping decisions; this is a configuration application, so no duplicate architectural memory entry. Applied the singleton-freezing and portable-reference checks across all three methods.


### 2026-11-26 — Publish Step3 and GlassNet exploration HPO configs
<!-- concepts: adaptive-exploration, git-publication, worktree-isolation -->
- User explicitly requests pushing the completed code and six revised configs to origin/codex/step1-normalization. Remote tip matches the local base381a8c198, so publication can fast-forward without merging another branch.
- Publication includes the entropy controller, learner/HPO/checkpoint integration, retired-parameter cleanup, migrated examples/launcher, regression tests and portable GlassNet exploration-only HPO/base configs. Existing local checkpoints and pre-Step3 trace edits remain local.
- The production source digest still exactly matches the implementation covered by2937 distinct passing tests and18 skips; the three new HPO/base pairs passed CLI/schema/domain/budget checks separately. No scientific training ran.
- Reflect: checked the existing Step3/clipping decisions and worktree-import pitfall. No new architectural finding or duplicate memory entry is needed. Publish this feature branch only.

### EARS — Commit Digest (2026-11-26 13:08)
<!-- concepts: adaptive-exploration, hpo-configuration, exact-resume -->
Use normalized entropy as the shared exploration control across DQN and on-policy learners; keep its outcome controller versioned internally and persist its state for exact resume. The GlassNet HPO configs pin every default learner dimension because omitted ranges would silently remain searchable. Preserve scientific gates and historical budgets, but interpret MC's15 online candidates as limited adaptation evidence. The source hash matches prior software validation; scientific gains remain to be measured. Existing memory entries already capture these decisions and numerical pitfalls.


### 2026-11-26 — Correct Step3 HPO scope to joint learner and exploration search
<!-- concepts: hpo-configuration, adaptive-exploration, scientific-comparisons -->
- The user explicitly clarifies that all-three-upgrade HPO must optimize dqn_lr, warmup_budget_fraction, pg_lr_actor, pg_lr_critic, pg_batch_eps, exploration_target and gen_exploration_target. This supersedes the assistant's earlier exploration-only interpretation. Fix dqn_target_update_freq at7 for bootstrap, in both the base YAML and singleton HPO override. MC has no active target network.
- Restore learner learning-rate ranges1e-5..1e-2 (log), warmup fraction0.02..0.20, and A2C batch choices8/16/32/64. Training entropy initially searches0.1..0.9; generation explicitly searches initial targets0/.25/.5/.7/.9/1 on the selected frozen models. Range diagnosis retains its existing legal expansion behavior. DQN batch sizes remain64MC/32bootstrap because the requested tuning list excludes them.
- Preserve scientific definitions, fixed campaign budgets, scoring, repeats, seeds and search allocation. DQN HPO warmup now overrides base100: MC initially uses2..23 (92..113 online); bootstrap9..92 (366..449 online). Standalone base budgets and other learner starting values remain unchanged.
- All three CLI validations and48 runtime/preflight boundary combinations pass. Independent simulated range searches preserve DQN batch and target-frequency singletons. Refreshed Downloads six-file bundle and recorded validation/plan JSON under outputs/glassnet_popart_exploration_joint_hpo_20261126. Runtime code unchanged; no scientific training launched.
- Reflect: distinguish an isolated exploration experiment from optimizing the full upgraded recipe. The requested joint-HPO scope is now explicit in every HPO config; this config-level correction adds no new algorithmic architecture or duplicate memory entry.

### EARS — Commit Digest (2026-11-26 13:23)
<!-- concepts: hpo-configuration, adaptive-exploration, experiment-scope -->
The user wants the best jointly tuned all-three-upgrade recipe, so learner rates, DQN warmup and A2C batches must remain searchable alongside exploration. Fix only explicitly excluded dimensions: bootstrap target frequency7 and the supplied DQN batch sizes. Generation exploration remains a separate search on frozen selected models. Singleton overrides are necessary because omitted HPO dimensions inherit built-in ranges.


### 2026-11-26 — Name generation HPO targets explicitly
<!-- concepts: hpo-configuration, schema-cleanup, exact-resume -->
- User requests an explicit gen_exploration_target entry, complete removal of the former HPO spelling, related code/config migration and push to codex/step1-normalization. Both public generation and resolved/explicit generation_search now use the same candidate-list key; the scalar base/run parameter remains unchanged. No compatibility alias.
- Migrated both loaders, the generation controller, six authored HPO YAMLs, seven current test fixtures and two documents. Updated generation-search documentation to match normalized entropy domains. Kept historical archived-code fixtures and unrelated categorical initial-state schema intact. All joint-HPO ranges, fixed target frequency7, scientific settings and budgets are preserved.
- Validation:194 schema/controller tests,53 worker/CLI/restart/reporting tests and4 real generation-resume/coordinator tests passed (251 total). New nondefault-list regressions verify actual evaluation, selection and best_generation.yaml export; malformed lists and the former key reject. All three GlassNet CLI validations pass. Ruff, diff checks, delivered base references and ZIP parity pass. The first focused run found two newly authored malformed-list fixtures incorrectly treating numeric strings as invalid; corrected them to nonnumeric strings while preserving existing numeric-string parsing, then all194 passed.
- Updated Downloads six-file bundle and saved validation/plan evidence under outputs/glassnet_popart_exploration_explicit_target_20261126. No scientific GlassNet HPO launched. Old campaign contracts remain immutable; use their original source to resume or start a new output directory with the renamed schema.
- Reflect: applied the schema rename across authoring, resolved plans, runtime consumers, examples and export/resume tests; existing configuration-ownership and immutable-contract decisions cover the rationale, so no duplicate memory entry.


## 2026-11-30 — Bounded Step3 DQN construction recovery
<!-- concepts: adaptive-exploration, attempt-accounting, exact-resume -->

Implemented locally on codex/step1-normalization from f94b835b2, preserving the
starting working changes (snapshot /private/tmp/step3-recovery-start-20261130).
Adaptive DQN online sampling now feeds typed construction/predictor failures back
before bounded fresh waves. The versioned adaptive_entropy_v2 profile triggers
at 64 consecutive construction failures or two phase-aligned 64-attempt windows
with at least 58 construction failures each; target 1 then holds for 128 fresh
attempts and requires 64 completed evaluations. Discovery yield and duplicate
successes are separate diagnostics. Lower-target trials/cooldowns reset; learner,
optimizer, replay, normalization and archive persist. Terminal recovery failure
saves latest checkpoint/report and is a terminal HPO result, not SYSTEM_ERROR.
Warmup, PG, frozen generation and legacy sampling do not enable recovery.

Archive audit verified run 007's 999/1,000 final construction failures. Fixed-window
B first fires at online attempt 576 (58+62 failures); A first fires at 10,180. Scalar
and bounded-block controller replay both enter recovery at 576 and stop there;
recorded later outcomes cannot establish changed-policy recovery. The other nine
archived prefixes have no trigger. Initial thresholds remain provisional.

Validation: 361 current selected cases pass across runs. The broader 356-case run
had one new test fixture missing report threshold fields; that fixture was fixed,
and the final 29-case HPO/DQN integration rerun passes (including five added cases).
The 69-case controller suite and 263 other regression cases pass. Coverage includes
actual uniform multi-action sampling, scalar/batch attempt logs, global-budget
preemption, typed predictor errors, and full MC/bootstrap exact resume with raw
and PopArt networks/targets/Adam/replay/RNG. Ruff and diff checks pass. No scientific
GlassNet/oxide reruns, commits, pushes or experiment YAML edits were performed.

Reflection saved pitfall-step3-failure-feedback-001 and
decision-step3-construction-recovery-001. Review caught a final predictor-failure
feedback omission, duplicated scalar wave IDs and timing CSV dropping sampler
target metadata; all fixed and tested. Documentation/evidence:
docs/step3_construction_recovery.md and docs/validation/step3_construction_recovery_*.
Resume context: .Codex/checkpoints/codex/step1-normalization-20261130-construction-recovery.yaml.

### 2026-11-30 — Recovery-only publication validation
<!-- concepts: selective-commits, construction-recovery, reproducibility -->
User authorized commit and push. Prepared an isolated HEAD-based recovery-only tree: ordinary periodic numbered checkpoints retain HEAD behavior, forced recovery failure saves use latest, and prior latest-only edits remain in the original working tree. All 218 selected checks pass in the publication tree; source hashes and log recorded in docs/validation/step3_construction_recovery_tests_20261130.json. Experiment YAMLs and unrelated documentation/tests remain unstaged. Reflection: overlapping refactors require testing the staged content separately from the combined working tree.
