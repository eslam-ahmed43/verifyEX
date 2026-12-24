import pytest

from verifyEX import (
    AuditEngine, BaseVerifier, CodeVerifier, JSONVerifier, LLMJudgeVerifier,
    MathVerifier, RegexVerifier, VerifierPipeline, VerifyResult, WeightedVerifier,
    reward_function,
)
from verifyEX.cli import load_cases


def test_math_expected_argument():
    v = MathVerifier(reference_from_prompt=True)
    assert v("What is 6*7?", "The answer is 42", expected="42").passed
    assert v("What is 6*7?", "The answer is 41", expected=42).passed is False
    assert v("What is 6*7?", "42", expected="#### 42").passed
    assert v("q", "1,000", expected="1000").passed


def test_math_expected_wins_over_prompt():
    v = MathVerifier(reference_from_prompt=True)
    assert v("Compute. #### 7", "42", expected="42").passed


def test_math_without_expected_still_reads_prompt():
    assert MathVerifier(reference_from_prompt=True)("Compute. #### 42", "42").passed


def test_math_bad_expected():
    r = MathVerifier(reference_from_prompt=True)("q", "42", expected="abc")
    assert not r.passed and r.diagnosis.mismatch_type == "parse_error"


def test_code_expected_overrides_cases():
    v = CodeVerifier(test_cases=[("f(1)", "99")])
    code = "```python\ndef f(x):\n    return x + 1\n```"
    assert v("q", code, expected=[("f(1)", "2")]).passed
    assert not v("q", code).passed


def test_judge_expected_placeholder():
    seen = []

    def judge(text):
        seen.append(text)
        return '{"score": 10}'

    v = LLMJudgeVerifier(judge=judge)
    v("q", "a", expected="REFERENCE-XYZ")
    assert "REFERENCE-XYZ" in seen[0]
    v("q", "a")
    assert "REFERENCE-XYZ" not in seen[1]


def test_format_verifiers_ignore_expected():
    assert RegexVerifier(r"\d+")("q", "42", expected="whatever").passed
    assert JSONVerifier()("q", '{"a": 1}', expected="whatever").passed


class Plain(BaseVerifier):
    id = "plain"

    def verify(self, prompt, completion):
        return VerifyResult.ok()


def test_plain_verifier_rejects_expected_clearly():
    with pytest.raises(TypeError, match="expected"):
        Plain()("p", "c", expected="x")


def test_pipeline_passes_expected_only_to_supporting_members():
    pipe = VerifierPipeline([
        WeightedVerifier(MathVerifier(reference_from_prompt=True), weight=0.8),
        WeightedVerifier(Plain(), weight=0.2),
    ])
    assert pipe("q", "42", expected="42").score == 1.0
    assert pipe("q", "41", expected="42").score == 0.2


def test_audit_with_expected_in_cases():
    cases = [
        ("q", "42", True, "42"),
        ("q", "41", False, "42"),
        {"prompt": "q", "completion": "7", "should_pass": True, "expected": "8"},
    ]
    r = AuditEngine().run(MathVerifier(reference_from_prompt=True), cases)
    assert r.total == 3 and r.false_negatives == 1 and r.findings[0].expected == "8"


def test_reward_function_with_column():
    fn = reward_function(MathVerifier(reference_from_prompt=True), expected_column="answer")
    out = fn(["q1", "q2"], ["42", "5"], answer=["42", "6"])
    assert out == [1.0, 0.0]
    assert fn.__name__ == "math_verifier_reward"


def test_reward_function_chat_format():
    fn = reward_function(MathVerifier(reference_from_prompt=True))
    comps = [[{"role": "assistant", "content": "The answer is 42"}]]
    prompts = [[{"role": "user", "content": "6*7?"}]]
    assert fn(prompts, comps, answer=["42"]) == [1.0]


def test_reward_function_without_column_reads_prompt_only_when_asked_to():
    fn = reward_function(MathVerifier(reference_from_prompt=True), expected_column=None)
    assert fn(["Compute. #### 42"], ["42"]) == [1.0]
    assert reward_function(MathVerifier(), expected_column=None)(["Compute. #### 42"], ["42"]) == [0.0]


def test_reward_function_fails_loudly_when_the_column_is_missing():
    fn = reward_function(MathVerifier())
    with pytest.raises(ValueError, match="did not pass a column named 'answer'"):
        fn(["q"], ["42"], solution=["42"])


def test_reward_function_length_mismatch():
    fn = reward_function(MathVerifier(reference_from_prompt=True))
    with pytest.raises(ValueError):
        fn(["q"], ["42"], answer=["1", "2"])


def test_reward_function_with_pipeline():
    pipe = VerifierPipeline([WeightedVerifier(MathVerifier(reference_from_prompt=True), weight=1.0)])
    fn = reward_function(pipe, name="r")
    assert fn(["q"], ["42"], answer=["42"]) == [1.0] and fn.__name__ == "r"


def test_load_cases_keeps_expected(tmp_path):
    f = tmp_path / "c.jsonl"
    f.write_text('{"prompt":"q","completion":"42","expected":"42"}\n{"prompt":"q","completion":"1"}\n', encoding="utf-8")
    cases = load_cases(str(f))
    assert cases[0]["expected"] == "42" and cases[1]["expected"] is None
