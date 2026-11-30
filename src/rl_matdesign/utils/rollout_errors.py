"""A rejected construction prefix is not a failed property prediction."""


class EvaluationProtocolError(ValueError):
    """The oracle contract is invalid; retrying another candidate cannot fix it."""


class ConstructionRecoveryFailed(RuntimeError):
    """Adaptive DQN exhausted its bounded uniform-construction recovery."""

    def __init__(self, diagnostics):
        self.diagnostics = dict(diagnostics)
        super().__init__(
            "Construction recovery failed after "
            f"{diagnostics['recovery_attempts']} attempts with "
            f"{diagnostics['recovery_successes']} successful evaluations; "
            f"at least {diagnostics['recovery_min_successes']} successful evaluations "
            f"are required in {diagnostics['recovery_attempt_limit']} recovery attempts."
        )


class InfeasibleEpisode(Exception):
    """No legal continuation exists; discard this prefix without oracle work.

    Configuration errors, malformed actions and plugin contract violations must
    not be wrapped in this exception. Training retries only genuine empty legal
    action sets, with a bounded consecutive rejection limit.
    """
