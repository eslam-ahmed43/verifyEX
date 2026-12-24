from __future__ import annotations

import json
import re
from typing import Any

from ..core.base import BaseVerifier
from ..core.version import PACKAGE_VERSION
from ..core.types import Diagnosis, VerifyResult


def _result(score: float, summary: str, mismatch: str, expected: Any = None,
            got: Any = None, evidence: list[str] | None = None) -> VerifyResult:
    return VerifyResult(
        score=round(score, 4),
        passed=score >= 1.0,
        diagnosis=Diagnosis(
            summary=summary,
            expected=expected,
            got=got,
            mismatch_type=mismatch,
            evidence=evidence if evidence is not None else [summary],
        ),
    )


class RegexVerifier(BaseVerifier):
    id = "regex"
    version = PACKAGE_VERSION
    uses_expected = False
    threshold = 1.0

    def __init__(
        self,
        pattern: str,
        flags: int = 0,
        mode: str = "search",
        must_match: bool = True,
        name: str | None = None,
    ) -> None:
        if mode not in ("search", "fullmatch"):
            raise ValueError("mode must be 'search' or 'fullmatch'")
        self.pattern = pattern
        self._compiled = re.compile(pattern, flags)
        self.mode = mode
        self.must_match = must_match
        if name is not None:
            self.id = name

    def verify(self, prompt: str, completion: str, expected=None) -> VerifyResult:
        matcher = self._compiled.fullmatch if self.mode == "fullmatch" else self._compiled.search
        found = matcher(completion) is not None
        if found == self.must_match:
            verb = "matches" if self.must_match else "does not contain"
            return VerifyResult.ok(1.0, f"completion {verb} /{self.pattern}/")
        if self.must_match:
            return _result(0.0, f"completion does not match /{self.pattern}/", "no_match",
                           expected=self.pattern, got=completion[:80])
        return _result(0.0, f"completion contains forbidden /{self.pattern}/", "forbidden_match",
                       expected=f"no match for {self.pattern}", got=completion[:80])


class JSONVerifier(BaseVerifier):
    id = "json_format"
    version = PACKAGE_VERSION
    uses_expected = False
    threshold = 1.0

    def __init__(
        self,
        required: dict[str, type | tuple[type, ...]] | list[str] | None = None,
        extract: bool = True,
        name: str | None = None,
    ) -> None:
        if required is None:
            required = {}
        if isinstance(required, (list, tuple)):
            required = {key: object for key in required}
        self.required = dict(required)
        self.extract = extract
        if name is not None:
            self.id = name

    def _load(self, completion: str) -> Any:
        text = completion.strip()
        try:
            return json.loads(text)
        except ValueError:
            pass
        if not self.extract:
            raise ValueError("completion is not valid JSON")
        fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
        candidates = [fenced.group(1)] if fenced else []
        start = min((i for i in (text.find("{"), text.find("[")) if i != -1), default=-1)
        if start != -1:
            closer = "}" if text[start] == "{" else "]"
            end = text.rfind(closer)
            if end > start:
                candidates.append(text[start:end + 1])
        for candidate in candidates:
            try:
                return json.loads(candidate.strip())
            except ValueError:
                continue
        raise ValueError("no valid JSON found in completion")

    def verify(self, prompt: str, completion: str, expected=None) -> VerifyResult:
        try:
            data = self._load(completion)
        except ValueError as exc:
            return _result(0.0, str(exc), "invalid_json", got=completion[:80])

        if not self.required:
            return VerifyResult.ok(1.0, "valid JSON")

        if not isinstance(data, dict):
            return _result(0.0, "JSON is not an object", "wrong_type",
                           expected="object", got=type(data).__name__)

        problems: list[str] = []
        satisfied = 0
        mismatch = "none"
        for key, expected_type in self.required.items():
            if key not in data:
                problems.append(f"missing key '{key}'")
                if mismatch == "none":
                    mismatch = "missing_key"
                continue
            value = data[key]
            allowed = expected_type if isinstance(expected_type, tuple) else (expected_type,)
            wrong = object not in allowed and not isinstance(value, allowed)
            if isinstance(value, bool) and object not in allowed and bool not in allowed:
                wrong = True
            if wrong:
                problems.append(f"key '{key}' has type {type(value).__name__}")
                if mismatch == "none":
                    mismatch = "wrong_type"
                continue
            satisfied += 1
        score = satisfied / len(self.required)
        if not problems:
            return VerifyResult.ok(1.0, "valid JSON with all required keys")
        return _result(score, "; ".join(problems), mismatch,
                       expected=sorted(self.required), got=sorted(data), evidence=problems)


class TagFormatVerifier(BaseVerifier):
    id = "tag_format"
    version = PACKAGE_VERSION
    uses_expected = False
    threshold = 1.0

    def __init__(
        self,
        tags: tuple[str, ...] | list[str] = ("think", "answer"),
        ordered: bool = True,
        strict: bool = False,
        name: str | None = None,
    ) -> None:
        if not tags:
            raise ValueError("tags must not be empty")
        self.tags = tuple(tags)
        self.ordered = ordered
        self.strict = strict
        if name is not None:
            self.id = name

    def verify(self, prompt: str, completion: str, expected=None) -> VerifyResult:
        problems: list[str] = []
        mismatch = "none"
        spans: list[tuple[int, int]] = []
        good = 0

        for tag in self.tags:
            opens = len(re.findall(rf"<{re.escape(tag)}>", completion))
            closes = len(re.findall(rf"</{re.escape(tag)}>", completion))
            match = re.search(rf"<{re.escape(tag)}>(.*?)</{re.escape(tag)}>", completion, re.DOTALL)
            if opens == 0 or closes == 0 or match is None:
                problems.append(f"missing <{tag}> block")
                mismatch = mismatch if mismatch != "none" else "missing_tag"
            elif opens != 1 or closes != 1:
                problems.append(f"<{tag}> must appear exactly once")
                mismatch = mismatch if mismatch != "none" else "repeated_tag"
            elif not match.group(1).strip():
                problems.append(f"<{tag}> block is empty")
                mismatch = mismatch if mismatch != "none" else "empty_tag"
            else:
                good += 1
                spans.append(match.span())

        score = good / len(self.tags)

        if good == len(self.tags):
            if self.ordered and spans != sorted(spans):
                problems.append("tags are not in the required order: " + ", ".join(self.tags))
                mismatch = "wrong_order"
                score = min(score, 0.5)
            elif self.strict:
                leftover = completion
                for start, end in sorted(spans, reverse=True):
                    leftover = leftover[:start] + leftover[end:]
                if leftover.strip():
                    problems.append("text found outside the tags")
                    mismatch = "extra_text"
                    score = min(score, 0.5)

        if not problems:
            return VerifyResult.ok(1.0, "format is correct: " + ", ".join(self.tags))
        return _result(score, "; ".join(problems), mismatch,
                       expected=list(self.tags), got=completion[:80], evidence=problems)
