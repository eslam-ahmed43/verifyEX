import asyncio
import time

import pytest

from verifyEX import (
    AuditEngine,
    MathVerifier,
    RegexVerifier,
    VerifierPipeline,
    WeightedVerifier,
    async_reward_function,
    reward_function,
)
from verifyEX.audit import FUZZ_CATEGORIES, fuzz_math_cases
from verifyEX.verifiers import LLMJudgeVerifier


def run(coro):
    return asyncio.run(coro)


def test_acall_matches_call():
    verifier = MathVerifier(reference_from_prompt=True)
    sync = verifier("q", r"\boxed{42}", expected="42")
    got = run(verifier.acall("q", r"\boxed{42}", expected="42"))
    assert (got.score, got.passed, got.verifier_id) == (sync.score, sync.passed, sync.verifier_id)


def test_acall_rejects_expected_when_not_supported():
    class NoRef(RegexVerifier):
        def verify(self, prompt, completion):
            return super().verify(prompt, completion)

    with pytest.raises(TypeError):
        run(NoRef(r"x").acall("q", "x", expected="1"))


def test_abatch_verify_keeps_order():
    verifier = MathVerifier(reference_from_prompt=True)
    items = [("q", f"The answer is {i}", str(i)) for i in range(20)]
    results = run(verifier.abatch_verify(items, concurrency=4))
    assert all(r.passed for r in results) and len(results) == 20


def test_pipeline_async_equals_sync_including_gate():
    pipeline = VerifierPipeline(
        [
            WeightedVerifier(RegexVerifier(r"\\boxed\{"), gate=True),
            WeightedVerifier(MathVerifier(reference_from_prompt=True), weight=3.0),
            WeightedVerifier(RegexVerifier(r"step"), weight=1.0),
        ]
    )
    for completion in (r"step \boxed{42}", r"\boxed{41}", "42"):
        sync = pipeline("q", completion, expected="42")
        got = run(pipeline.acall("q", completion, expected="42"))
        assert (got.score, got.passed, got.diagnosis.mismatch_type) == (
            sync.score,
            sync.passed,
            sync.diagnosis.mismatch_type,
        )
        assert got.diagnosis.evidence == sync.diagnosis.evidence


def test_async_judge_runs_concurrently():
    async def judge(prompt):
        await asyncio.sleep(0.1)
        return '{"score": 9, "reasoning": "fine"}'

    verifier = LLMJudgeVerifier(judge=judge)
    items = [("q", f"answer {i}") for i in range(16)]
    start = time.perf_counter()
    results = run(verifier.abatch_verify(items, concurrency=16))
    elapsed = time.perf_counter() - start
    assert all(r.passed for r in results)
    assert elapsed < 0.8


def test_async_judge_in_sync_call_and_inside_loop():
    async def judge(prompt):
        return '{"score": 10}'

    verifier = LLMJudgeVerifier(judge=judge)
    assert verifier("q", "a").passed

    async def inside():
        verifier("q", "a")

    with pytest.raises(RuntimeError, match="acall"):
        run(inside())


def test_sync_judge_in_async_call():
    verifier = LLMJudgeVerifier(judge=lambda prompt: '{"score": 2}')
    assert not run(verifier.acall("q", "a")).passed


def test_async_reward_function_matches_sync():
    verifier = MathVerifier(reference_from_prompt=True)
    prompts = ["q"] * 4
    completions = [r"\boxed{1}", r"\boxed{2}", "no number", r"\boxed{4}"]
    answers = ["1", "3", "3", "4"]
    sync = reward_function(verifier)(prompts, completions, answer=answers)
    got = run(async_reward_function(verifier, concurrency=2)(prompts, completions, answer=answers))
    assert got == sync == [1.0, 0.0, 0.0, 1.0]
    with pytest.raises(ValueError):
        run(async_reward_function(verifier)(prompts, completions[:2], answer=answers))


def test_audit_arun_equals_run():
    cases = fuzz_math_cases(["42", "7"], seed=3)
    sync = AuditEngine().run(MathVerifier(reference_from_prompt=True), cases)
    got = run(AuditEngine().arun(MathVerifier(reference_from_prompt=True), cases, concurrency=4))
    assert (got.total, got.false_negatives, got.false_positives) == (
        sync.total,
        sync.false_negatives,
        sync.false_positives,
    )


def test_fuzz_cases_are_deterministic_and_cover_all_categories():
    a = fuzz_math_cases(["42", "3.5"], seed=5)
    b = fuzz_math_cases(["42", "3.5"], seed=5)
    assert a == b
    assert {c["category"] for c in a} == set(FUZZ_CATEGORIES)
    with pytest.raises(ValueError):
        fuzz_math_cases(["abc"])


def test_math_verifier_survives_fuzzing():
    report = AuditEngine().run(MathVerifier(reference_from_prompt=True), fuzz_math_cases(["42", "7", "1500", "3.5", "-12", "100"], seed=1))
    assert report.false_negatives == 0 and report.false_positives == 0
    assert set(report.by_category) == set(FUZZ_CATEGORIES)
    assert "By category" in report.summary()


@pytest.mark.parametrize(
    "completion",
    [
        "The answer is not 42.",
        "The answer is 42 or 43.",
        "It is either 41 or 42.",
        "Answer: 42 43 44 45",
        "My guesses: 10, 17, 6, 42",
        "The answer is 42. Hmm, no: the answer is 41.",
        "Is the answer 42? I don't know.",
    ],
)
def test_hedged_and_negated_answers_do_not_pass(completion):
    assert not MathVerifier(reference_from_prompt=True)("q", completion, expected="42").passed


def test_cli_math_fuzz_cases_roundtrip(tmp_path):
    import json

    from verifyEX.cli import main

    out = tmp_path / "fuzz.jsonl"
    assert main(["cases", "math-fuzz", "--answers", "42", "7", "--seed", "2", "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert {r["category"] for r in rows} == set(FUZZ_CATEGORIES)
    assert main(["audit", "math", "--cases", str(out), "--min-reliability", "0.99"]) == 0
