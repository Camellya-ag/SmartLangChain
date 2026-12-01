"""Optional generation parameters for compatible chat models."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ChatGenerationOptions:
    """Omitted parameters are left to the service's defaults."""
    temperature: float | None = None
    top_p: float | None = None
    max_completion_tokens: int | None = None
    max_tokens: int | None = None

    def __post_init__(self):
        for name, maximum in (("temperature", 2), ("top_p", 1)):
            value = getattr(self, name)
            if value is not None:
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not 0 <= value <= maximum or not math.isfinite(value)):
                    raise ValueError(f"{name} must be a finite number between 0 and {maximum}")
                object.__setattr__(self, name, float(value))
        for name in ("max_completion_tokens", "max_tokens"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        if self.max_completion_tokens is not None and self.max_tokens is not None:
            raise ValueError("max_completion_tokens and max_tokens cannot both be set")

    def to_payload(self) -> dict[str, float | int]:
        return {name: value for name in ("temperature", "top_p", "max_completion_tokens", "max_tokens")
                if (value := getattr(self, name)) is not None}
