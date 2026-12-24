import json

import pytest

from verifyEX import (
    AuditEngine,
    LLMJudgeVerifier,
    VerifierPipeline,
    WeightedVerifier,
    MathVerifier,
)


def judge_returning(*replies):
    calls = {"n": 0, "prompts": []}

    def judge(prompt):
        calls["prompts"].append(prompt)
        reply = replies[min(calls["n"], len(replies) - 1)]
        calls["n"] += 1
        if isinstance(reply, Exception):
            raise reply
        return reply

    judge.calls = calls
    return judge


def js(score, reasoning="fine", confidence=None):
    data = {"score": score, "reasoning": reasoning}
    if confidence is not None:
        data["confidence"] = confidence
    return json.dumps(data)


def test_high_score_passes():
    v = LLMJudgeVerifier(judge=judge_returning(js(9, "great")))
    r = v("task", "answer")
    assert r.passed
    assert r.score == pytest.approx(0.9)
    assert "great" in r.diagnosis.summary
    assert r.diagnosis.mismatch_type == "none"
    assert r.verifier_id == "llm_judge"


def test_low_score_fails():
    v = LLMJudgeVerifier(judge=judge_returning(js(3, "weak")))
    r = v("task", "answer")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "judge_low_score"


def test_custom_threshold():
    v = LLMJudgeVerifier(judge=judge_returning(js(6)), threshold=0.5)
    assert v("t", "c").passed


def test_custom_scale():
    v = LLMJudgeVerifier(judge=judge_returning(js(4)), min_score=1, max_score=5)
    assert v("t", "c").score == pytest.approx(0.75)


def test_json_inside_code_fence():
    reply = "Here you go:\n```json\n" + js(8) + "\n```"
    v = LLMJudgeVerifier(judge=judge_returning(reply))
    assert v("t", "c").score == pytest.approx(0.8)


def test_plain_text_score_fallback():
    v = LLMJudgeVerifier(judge=judge_returning("Score: 7 because it is decent"))
    assert v("t", "c").score == pytest.approx(0.7)


def test_unparseable_reply():
    v = LLMJudgeVerifier(judge=judge_returning("I cannot decide"))
    r = v("t", "c")
    assert not r.passed
    assert r.score == 0.0
    assert r.diagnosis.mismatch_type == "judge_parse_error"
    assert r.diagnosis.confidence == 0.0


def test_judge_exception():
    v = LLMJudgeVerifier(judge=judge_returning(RuntimeError("boom")))
    r = v("t", "c")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "judge_error"
    assert "boom" in r.diagnosis.summary


def test_score_out_of_range_is_clipped():
    v = LLMJudgeVerifier(judge=judge_returning(js(15)))
    r = v("t", "c")
    assert r.score == 1.0
    assert any("clipped" in e for e in r.diagnosis.evidence)


def test_reported_confidence_is_used():
    v = LLMJudgeVerifier(judge=judge_returning(js(9, confidence=0.6)))
    assert v("t", "c").diagnosis.confidence == pytest.approx(0.6)


def test_multiple_samples_agreement():
    stable = LLMJudgeVerifier(judge=judge_returning(js(8), js(8), js(8)), samples=3)
    noisy = LLMJudgeVerifier(judge=judge_returning(js(1), js(9), js(5)), samples=3)
    assert stable("t", "c").diagnosis.confidence == pytest.approx(1.0)
    assert noisy("t", "c").diagnosis.confidence < 0.5


def test_partial_sample_failure_lowers_confidence():
    v = LLMJudgeVerifier(judge=judge_returning(js(8), "garbage"), samples=2)
    r = v("t", "c")
    assert r.score == pytest.approx(0.8)
    assert r.diagnosis.confidence == pytest.approx(0.5)


def test_prompt_contains_rubric_and_data():
    judge = judge_returning(js(9))
    LLMJudgeVerifier(judge=judge, rubric="Be concise.")("my task", "my answer")
    sent = judge.calls["prompts"][0]
    assert "Be concise." in sent
    assert "my task" in sent
    assert "my answer" in sent
    assert "0 to 10" in sent


def test_placeholders_in_user_text_are_not_expanded():
    judge = judge_returning(js(9))
    LLMJudgeVerifier(judge=judge, rubric="R")("{rubric}", "{completion}")
    sent = judge.calls["prompts"][0]
    assert "<task>\n{rubric}\n</task>" in sent
    assert "<response>\n{completion}\n</response>" in sent


def test_custom_template_with_braces():
    judge = judge_returning(js(9))
    template = 'Q: {prompt}\nA: {completion}\nJSON like {"score": 1}'
    LLMJudgeVerifier(judge=judge, template=template)("q", "a")
    assert judge.calls["prompts"][0] == 'Q: q\nA: a\nJSON like {"score": 1}'


def test_missing_judge_raises():
    with pytest.raises(RuntimeError):
        LLMJudgeVerifier()("t", "c")


def test_invalid_arguments():
    with pytest.raises(ValueError):
        LLMJudgeVerifier(min_score=5, max_score=5)
    with pytest.raises(ValueError):
        LLMJudgeVerifier(samples=0)


def test_custom_name():
    v = LLMJudgeVerifier(judge=judge_returning(js(9)), name="tone_judge")
    assert v("t", "c").verifier_id == "tone_judge"


def test_works_in_pipeline():
    pipeline = VerifierPipeline([
        WeightedVerifier(MathVerifier(reference_from_prompt=True), weight=0.5),
        WeightedVerifier(LLMJudgeVerifier(judge=judge_returning(js(10))), weight=0.5),
    ])
    r = pipeline("What is 2+2? #### 4", "#### 4")
    assert r.score == pytest.approx(1.0)


def test_works_in_audit():
    v = LLMJudgeVerifier(judge=judge_returning(js(9), js(2)))
    report = AuditEngine().run(v, [("t", "good"), ("t", "bad")])
    assert report.total == 2
    assert report.passed == 1
    assert report.mismatch_distribution["judge_low_score"] == 1
