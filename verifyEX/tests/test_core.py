import pytest
from verifyEX.core.types import VerifyResult, Diagnosis
from verifyEX.core.base import BaseVerifier


class DummyVerifier(BaseVerifier):
    id = "dummy"

    def verify(self, prompt: str, completion: str) -> VerifyResult:
        if "correct" in completion:
            return VerifyResult.ok()
        return VerifyResult.fail("wrong", expected="correct", got=completion)


def test_verify_result_ok():
    r = VerifyResult.ok()
    assert r.score == 1.0
    assert r.passed is True


def test_verify_result_fail():
    r = VerifyResult.fail("bad", expected="x", got="y")
    assert r.score == 0.0
    assert r.passed is False
    assert r.diagnosis.expected == "x"


def test_score_out_of_range():
    with pytest.raises(ValueError):
        VerifyResult(score=1.5, passed=True, diagnosis=Diagnosis(summary="x"))


def test_confidence_out_of_range():
    with pytest.raises(ValueError):
        Diagnosis(summary="x", confidence=1.5)


def test_dummy_verifier_pass():
    v = DummyVerifier()
    r = v("prompt", "this is correct")
    assert r.passed is True
    assert r.verifier_id == "dummy"
    assert r.latency_ms >= 0


def test_dummy_verifier_fail():
    v = DummyVerifier()
    r = v("prompt", "this is wrong")
    assert r.passed is False
