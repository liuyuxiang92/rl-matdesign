# Property-only normalization

Set `value_normalization: property_only` in YAML, or pass
`--value-normalization property_only`, to use the frozen property/reward
calibration from the evaluation-only 100-candidate pilot without PopArt.
The pilot is outside the training budget. This provides the property-only
Step1 comparison for A2C, DQN MC, and DQN bootstrap.

The calibrated rewards match `popart`; value and Q networks retain ordinary
outputs, with no target normalization or PopArt output-layer rescaling.
`none` keeps raw rewards, while `popart` enables both calibration and PopArt.

The execution contract records calibration accounting for this mode.
Choose the mode before starting a fresh experiment; changing normalization
is not a compatible continuation of an existing checkpoint.

Ported from the remote `experiment_revision_20261203/code` implementation.
