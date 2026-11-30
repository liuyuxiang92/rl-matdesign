# Step3 construction recovery

The `adaptive_entropy_v2` exploration profile adds bounded recovery to adaptive
DQN-MC and DQN-bootstrap **online training after random warmup**. This is a
provisional shared recipe. Uniform legal-action sampling does not guarantee a
feasible terminal construction, new discoveries, or escape from a bad region.

## Detection and response

`InfeasibleEpisode` represents an empty legal continuation. Predictor evaluation
failures use `CandidateEvaluationFailed`; invalid predictor contracts and other
infrastructure errors retain their existing error handling. Only construction
infeasibility increments the detector's failure numerator.

The detector counts every online rollout attempt, including failed constructions,
failed evaluations, and successful duplicates. It enters recovery on either:

* 64 consecutive construction failures; or
* at least 58 construction failures in **each** of two consecutive,
  non-overlapping 64-attempt windows.

Detection windows start at the first adaptive online attempt, and restart after
a completed recovery. A successful duplicate breaks the consecutive-failure
streak but does not erase a completed or partially filled detection window.
Predictor failures occupy attempt slots and break the construction-only streak;
they do not count as construction failures.

Feedback is applied before each fresh collection wave, including failure-only
waves. Waves cannot cross the next possible detection boundary or the recovery
deadline. Samples already collected retain their original
`exploration_target_used`; failed attempts also record that field in
`episode_timing.csv`. A predictor-health guard further limits wave size and stops
after 11 failed evaluations without an intervening evaluated success. Construction
failures do not consume that separate guard.

Recovery sets the entropy target to 1.0. The existing DQN entropy sampler then
assigns equal probability to each legal action; no epsilon mixture or reward
penalty is added. Recovery cancels any lower-target trial, its baseline, partial
ordinary feedback, cooldown, and adaptation counters. It retains the trained
networks, optimizer, replay, normalization, RNG stream, and discovered identities.
Further failures during recovery do not restart its clock.

## Bounded exit and cost

The next 128 attempts use target 1.0 with ordinary target adaptation disabled.
These are fresh attempts: the triggering attempt is excluded. At the deadline,
the profile reuses `min_success_rate = 0.5`, requiring at least 64 completed and
evaluated candidates. Scientific gate failures still count as completed
evaluations for this construction-recovery exit rule.

Diagnostics separately report:

* `recovery_attempts` and `recovery_successes`;
* `recovery_successful_duplicates`;
* `recovery_new_feasible` and `recovery_new_feasible_yield` (new, scientifically
  feasible canonical candidates divided by recovery attempts).

Duplicates can satisfy the initial exit rule without demonstrating discovery
recovery. After a successful exit, the controller stays at target 1.0 and starts
fresh ordinary feedback and detection windows. It can later adapt the target or
enter a new bounded recovery if a new collapse occurs.

An unsuccessful exit raises `ConstructionRecoveryFailed`. With the runner's
checkpoint path available, training writes the synchronized latest `checkpoint.pt`
even when periodic checkpoint frequency is zero, plus
`construction_recovery_failure.json`. The scaler is saved before online training.
HPO records terminal `INFEASIBLE_CONSTRUCTION_RECOVERY`, score -1, and keeps all
paid attempts and candidate evidence. Restart finalizes or reuses that result
without launching a replacement worker.

Existing HPO attempt limits and duplicate guards take priority if reached first.
Recovery does not increase the unique-candidate training budget or bypass a paid
attempt limit. Successfully evaluated duplicates retain the existing learning
updates and unique-budget treatment. Construction failures perform no predictor
evaluation and no gradient update but still consume rollout/HPO attempts. There
is no new per-scenario recovery configuration.

## Scope and checkpoint compatibility

| Path | Construction recovery |
|---|---|
| Adaptive online DQN-MC / DQN-bootstrap | Enabled |
| Random warmup / calibration | Disabled; existing bounded handling |
| A2C / REINFORCE training | Disabled |
| Frozen candidate generation | Disabled |
| `exploration_adaptive: false` legacy paths | Disabled |

Changing the PG target changes future entropy learning pressure, not the current
policy distribution during failed rollouts. This implementation does not claim
to recover PG construction failures.

Checkpoints persist detector streaks and window counts, recovery entry/progress
and outcome, the actual current target, ordinary controller history, and the
candidate archive. Mid-recovery continuation is exact when the existing source,
runtime, scientific contract, files and budget checks pass. A terminal failed
controller remains terminal on reload; resuming does not grant another 128
attempts. HPO additionally refuses continuation of terminal jobs.

Older `adaptive_entropy_v1` checkpoints lack the detector history and are
explicitly rejected for exact continuation by v2. The existing source/contract
checks may reject them earlier. Do not synthesize history or edit contracts to
label an old run as an exact resume. Use its original code to continue the old
protocol, or start a separately identified new v2 experiment. Existing legacy
mode checkpoints continue to use their separate validation rules.

## Archived evidence

The supplied `step1_step2_step3_bootstrap.tar.bz2` has SHA256
`679250cc04951c3c9b902f891af3eee1eeafeaa20a9c10a60669f9cdf556a8f5`.
Its run 007 is the oxide sinter/calcine scenario, with bootstrap DQN, 27 random
warmup evaluations, target-network frequency 7, and initial target
0.5193423118644113. The archived patch raises the ordinary retry constant from 10
to 100,000.

The [audit and controller replay evidence](validation/step3_construction_recovery_20261130.json)
records archive/member hashes and both scalar and bounded-block replay results.
The archive is an incomplete running snapshot, not a finished 20-seed campaign.

Run 007 contains 16,593 online timing rows: 10,082 construction failures and
6,511 completed evaluations. Its last 1,000 online attempts contain 999
construction failures and one successful duplicate. The recorded target remains
approximately 0.319 during the late collapse.

Applied to the recorded online attempt sequence, the fixed non-overlapping
window detector first triggers at attempt **576** (about 786.67 seconds): windows
449–512 and 513–576 contain 58 and 62 construction failures. The consecutive
detector first reaches 64 at attempt **10,180** (about 7,475.12 seconds). The other
nine runs' archived prefixes trigger neither predicate. The earlier window trigger shows
that the initial recipe detects severe infeasibility before the late collapse;
it is not evidence that every trigger represents irreversible stagnation.

Archive replay validates detection timing only. Outcomes after a hypothetical
target change were generated by the original policy and cannot validate recovery
success, cost, exit time, discovery yield, or final scientific performance.

## Validation before freezing the shared profile

1. Fix the recipe, initial shared hyperparameters, scientific settings and total
   paid-attempt limits in a versioned protocol. Use separate development and
   held-out seeds; keep the old, Step1, Step1+2, and Step1+2+3 evidence immutable.
2. Run paired seeds with recovery enabled and the prior Step3 code on GlassNet
   coarse and this oxide scenario. Start with at least 10 development seeds and
   20 held-out seeds per scenario when evaluation cost permits. Record scalar and
   production batch settings explicitly; do not mix them as identical protocols.
3. Report trigger frequency/timing, time spent at target 1, 128-attempt exit
   success, terminal recovery failures, earlier global-budget stops, predictor
   failures, duplicate rate, new feasible yield, objective quality, predictor
   calls and wall time. Count unsuccessful runs in every comparison.
4. Use paired differences and uncertainty intervals across seeds, plus
   per-scenario results and worst-case failure rates. A completed-evaluation
   recovery with zero new feasible candidates is a separate outcome, not a
   discovery success. Check whether early triggers such as archived attempt 576
   cause avoidable uniform exploration or improve robustness.
5. If thresholds need revision, choose one shared revision using development
   scenarios/seeds, version the profile, and rerun held-out validation. Do not
   tune thresholds independently for each downstream scenario.
6. Freeze the shared profile only after held-out construction-failure rates,
   feasible-discovery yield, quality and cost meet predeclared scientific
   tolerances. Then demonstrate transfer on additional, untouched scenarios
   spanning different action branching, construction constraints and feasible
   region sizes, using the frozen settings without per-scenario HPO.

The focused tests exercise exact detector boundaries, intermittent duplicates,
all-failure feedback, trial/cooldown interruption, recovery outcomes and state
round-trips; training integration tests cover MC/bootstrap, scalar/batched
collection, real updates, bounded predictor failures and checkpoint continuation.
HPO tests cover paid limits, terminal classification, retained evidence and restart
without resampling. These tests establish implementation behavior, not scientific
effectiveness of the provisional thresholds.

The [2026-11-30 validation record](validation/step3_construction_recovery_tests_20261130.json)
documents 361 current cases passing across the focused and regression runs,
including the corrected diagnostic test fixture and the final 29-case integration
rerun. Ruff and `git diff --check` also pass. No live scientific campaign was run.
