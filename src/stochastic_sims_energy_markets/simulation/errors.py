"""Errors of the simulation package."""


class SimulationError(Exception):
    """Base class for all the errors of the simulation package."""


class InvalidParameterError(SimulationError, ValueError):
    """An input value is not valid."""


class ExactSolutionNotAvailableError(SimulationError):
    """The exact scheme is requested for a process that has no exact solution."""
