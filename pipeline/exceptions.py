"""
ENERGY PREDICTION PIPELINE — Custom exceptions
"""


class PipelineError(RuntimeError):
    """Base class for all pipeline errors."""


class StepInputError(PipelineError):
    """Required input file or parameter is missing."""


class StepExecutionError(PipelineError):
    """A step failed during execution."""


class ExternalToolError(PipelineError):
    """An external executable (Vina, P2Rank, OpenBabel…) returned an error."""


class EnvError(PipelineError):
    """A required conda environment or Python package is unavailable."""
