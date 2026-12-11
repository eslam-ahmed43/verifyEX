from __future__ import annotations
import inspect
import time
from abc import ABC, abstractmethod
from typing import Any
from .types import VerifyResult


def accepts_expected(verifier: Any) -> bool:
    target = getattr(verifier, "verify", verifier)
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return False
    return "expected" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


class BaseVerifier(ABC):
    id: str = "base"
    version: str = "0.1.0"
    threshold: float = 0.5

    def __call__(self, prompt: str, completion: str, expected: Any = None) -> VerifyResult:
        start = time.perf_counter()
        if expected is None:
            result = self.verify(prompt, completion)
        elif accepts_expected(self):
            result = self.verify(prompt, completion, expected=expected)
        else:
            raise TypeError(
                f"{self.__class__.__name__}.verify() does not accept 'expected'; "
                "add an 'expected=None' parameter to use a reference answer"
            )
        result.latency_ms = (time.perf_counter() - start) * 1000
        result.verifier_id = self.id
        result.passed = result.score >= self.threshold
        return result

    @abstractmethod
    def verify(self, prompt: str, completion: str, expected: Any = None) -> VerifyResult:
        ...

    def batch_verify(self, items: list[tuple]) -> list[VerifyResult]:
        return [self(*item) for item in items]

    def meta(self) -> dict:
        return {
            "id": self.id,
            "version": self.version,
            "threshold": self.threshold,
            "class": self.__class__.__name__,
        }
