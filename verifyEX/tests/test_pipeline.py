import pytest
from verifyEX.verifiers import MathVerifier, CodeVerifier
from verifyEX.compose import VerifierPipeline, WeightedVerifier
from verifyEX.core.base import BaseVerifier
from verifyEX.core.types import VerifyResult


class AlwaysPass(BaseVerifier):
    id = "always_pass"
    def verify(self, p, c): return VerifyResult.ok()


class AlwaysFail(BaseVerifier):
    id = "always_fail"
    def verify(self, p, c): return VerifyResult.fail("forced fail")


def test_weighted_sum():
    pipeline = VerifierPipeline([
        WeightedVerifier(AlwaysPass(), weight=0.8),
        WeightedVerifier(AlwaysFail(), weight=0.2),
    ])
    r = pipeline("", "")
    assert abs(r.score - 0.8) < 1e-6


def test_gate_stops_on_fail():
    pipeline = VerifierPipeline([
        WeightedVerifier(AlwaysFail(), gate=True),
        WeightedVerifier(AlwaysPass(), weight=1.0),
    ])
    r = pipeline("", "")
    assert not r.passed
    assert r.score == 0.0
    assert r.diagnosis.mismatch_type == "gate_failure"


def test_gate_passes_through():
    pipeline = VerifierPipeline([
        WeightedVerifier(AlwaysPass(), gate=True),
        WeightedVerifier(AlwaysPass(), weight=1.0),
    ])
    r = pipeline("", "")
    assert r.passed and r.score == 1.0


def test_empty_non_gate_raises():
    with pytest.raises(ValueError):
        VerifierPipeline([WeightedVerifier(AlwaysPass(), gate=True)])
