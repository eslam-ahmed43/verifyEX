from __future__ import annotations
import time
from abc import ABC, abstractmethod
from .types import VerifyResult


class BaseVerifier(ABC):
    id: str = "base"
    version: str = "0.1.0"
    threshold: float = 0.5

    def __call__(self, prompt: str, completion: str) -> VerifyResult:
        start = time.perf_counter()
        result = self.verify(prompt, completion)
        result.latency_ms = (time.perf_counter() - start) * 1000
        result.verifier_id = self.id
        result.passed = result.score >= self.threshold
        return result

    @abstractmethod
    def verify(self, prompt: str, completion: str) -> VerifyResult:
        ...

    def batch_verify(self, pairs: list[tuple[str, str]]) -> list[VerifyResult]:
        return [self(prompt, completion) for prompt, completion in pairs]

    def meta(self) -> dict:
        return {
            "id": self.id,
            "version": self.version,
            "threshold": self.threshold,
            "class": self.__class__.__name__,
        }
