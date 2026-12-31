"""Stable engine-level exceptions for callers and API layers."""


class InferenceEngineError(Exception):
    """Base class for errors callers may handle from the engine."""


class UnknownModelError(InferenceEngineError):
    """Raised when a request names a model absent from the registry."""


class ProviderError(InferenceEngineError):
    """Raised when a provider fails to complete a request."""


class InferenceTimeoutError(ProviderError):
    """Raised when a provider call exceeds the configured timeout."""



class EngineBusyError(InferenceEngineError):
    """All active and waiting slots are occupied. No provider call was made."""


class AdmissionRejected(InferenceEngineError):
    """Transient refusal before scheduler enqueue and KV allocation."""

    def __init__(self, reason, retry_after):
        super().__init__("request exceeds the current admission budget")
        self.reason = reason
        self.retry_after = retry_after


class PromptLimitError(ValueError):
    """Tokenized input and requested output exceed the serving budget."""


class ChoiceError(ValueError):
    """The local tokenizer cannot satisfy the requested output choices."""


class InvalidSchemaError(ValueError):
    """The requested JSON Schema cannot be used for constrained decoding."""
