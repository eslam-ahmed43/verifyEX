from __future__ import annotations
import asyncio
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


async def gather_limited(coroutines, concurrency: int = 8) -> list:
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    semaphore = asyncio.Semaphore(concurrency)

    async def run(coroutine):
        async with semaphore:
            return await coroutine

    return list(await asyncio.gather(*(run(c) for c in coroutines)))


async def acall_any(verifier: Any, prompt: str, completion: str, expected: Any = None) -> VerifyResult:
    if hasattr(verifier, "acall"):
        return await verifier.acall(prompt, completion, expected)
    if expected is not None and accepts_expected(verifier):
        return await asyncio.to_thread(verifier, prompt, completion, expected=expected)
    return await asyncio.to_thread(verifier, prompt, completion)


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

    async def averify(self, prompt: str, completion: str, expected: Any = None) -> VerifyResult:
        if expected is None:
            return await asyncio.to_thread(self.verify, prompt, completion)
        if accepts_expected(self):
            return await asyncio.to_thread(self.verify, prompt, completion, expected=expected)
        raise TypeError(
            f"{self.__class__.__name__}.verify() does not accept 'expected'; "
            "add an 'expected=None' parameter to use a reference answer"
        )

    async def acall(self, prompt: str, completion: str, expected: Any = None) -> VerifyResult:
        start = time.perf_counter()
        result = await self.averify(prompt, completion, expected)
        result.latency_ms = (time.perf_counter() - start) * 1000
        result.verifier_id = self.id
        result.passed = result.score >= self.threshold
        return result

    async def abatch_verify(self, items: list[tuple], concurrency: int = 8) -> list[VerifyResult]:
        return await gather_limited([self.acall(*item) for item in items], concurrency)

    def batch_verify(self, items: list[tuple]) -> list[VerifyResult]:
        return [self(*item) for item in items]

    def meta(self) -> dict:
        return {
            "id": self.id,
            "version": self.version,
            "threshold": self.threshold,
            "class": self.__class__.__name__,
        }
