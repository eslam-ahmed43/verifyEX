from __future__ import annotations

from typing import Any, Callable, Sequence

from .core.base import accepts_expected, acall_any, gather_limited


def _text(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return str(item.get("content", ""))
    if isinstance(item, Sequence):
        return "\n".join(_text(part) for part in item)
    return str(item)


def reward_function(
    verifier: Callable[..., Any],
    expected_column: str | None = "answer",
    name: str | None = None,
) -> Callable[..., list[float]]:
    def fn(prompts: Sequence[Any], completions: Sequence[Any], **kwargs: Any) -> list[float]:
        if len(prompts) != len(completions):
            raise ValueError(
                f"got {len(prompts)} prompts for {len(completions)} completions"
            )
        references = kwargs.get(expected_column) if expected_column else None
        if references is not None and len(references) != len(completions):
            raise ValueError(
                f"column '{expected_column}' has {len(references)} values "
                f"for {len(completions)} completions"
            )
        use_reference = references is not None and accepts_expected(verifier)
        rewards: list[float] = []
        for i, completion in enumerate(completions):
            prompt = _text(prompts[i])
            if use_reference:
                result = verifier(prompt, _text(completion), expected=references[i])
            else:
                result = verifier(prompt, _text(completion))
            rewards.append(float(result.score))
        return rewards

    fn.__name__ = name or f"{getattr(verifier, 'id', 'verifyEX')}_reward"
    return fn


def async_reward_function(
    verifier: Callable[..., Any],
    expected_column: str | None = "answer",
    name: str | None = None,
    concurrency: int = 8,
) -> Callable[..., Any]:
    async def fn(prompts: Sequence[Any], completions: Sequence[Any], **kwargs: Any) -> list[float]:
        if len(prompts) != len(completions):
            raise ValueError(
                f"got {len(prompts)} prompts for {len(completions)} completions"
            )
        references = kwargs.get(expected_column) if expected_column else None
        if references is not None and len(references) != len(completions):
            raise ValueError(
                f"column '{expected_column}' has {len(references)} values "
                f"for {len(completions)} completions"
            )
        use_reference = references is not None and accepts_expected(verifier)
        jobs = [
            acall_any(
                verifier,
                _text(prompts[i]),
                _text(completion),
                references[i] if use_reference else None,
            )
            for i, completion in enumerate(completions)
        ]
        results = await gather_limited(jobs, concurrency)
        return [float(r.score) for r in results]

    fn.__name__ = name or f"{getattr(verifier, 'id', 'verifyEX')}_async_reward"
    return fn
