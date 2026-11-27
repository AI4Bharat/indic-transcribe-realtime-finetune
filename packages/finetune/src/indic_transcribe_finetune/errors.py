class ItfError(Exception):
    """Base class; every raised error is actionable and names the offending key."""


class ConfigError(ItfError):
    pass


class UntestedRuntimeError(ItfError):
    pass


class CapabilityError(ItfError):
    pass


class ModelValidationError(ItfError):
    pass


class GateError(ItfError):
    pass


class PreflightError(ItfError):
    pass
