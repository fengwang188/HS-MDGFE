"""Clear domain-specific errors for beginners."""


class HSMDGFEError(ValueError):
    """Base error raised when an experimental precondition is violated."""


class LabelDefinitionError(HSMDGFEError):
    """Raised when positive and negative class definitions are missing."""


class InsufficientMinorityError(HSMDGFEError):
    """Raised when SMOTE cannot be fitted safely."""
