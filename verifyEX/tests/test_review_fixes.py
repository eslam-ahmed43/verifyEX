import os
import sys
import time

import pytest

from verifyEX import (
    CodeVerifier, LLMJudgeVerifier, MathVerifier, VerifierPipeline, VerifierRegistry,
    WeightedVerifier, reward_function,
)
from verifyEX.audit import AuditEngine


def test_math_takes_last_answer():
    v = MathVerifier(reference_from_prompt=True)
    assert v("q", "First attempt: 40\nAfter checking, the final answer is 42.", expected="42").passed
    assert v("q", "Step 1: 3+4 = 7\nStep 2: 7*6 = 42\nSo it is 42", expected="42").passed
    assert v("q", "#### 40\nWait, redo.\n#### 42", expected="42").passed
    assert not v("q", "#### 42\nWait, redo.\n#### 40", expected="42").passed


def test_no_test_cases_scores_zero_by_default():
    r = CodeVerifier()("q", "def f(): return 1")
    assert not r.passed and r.diagnosis.mismatch_type == "no_test_cases"
    assert CodeVerifier(run_only=True)("q", "def f(): return 1").passed


def test_negative_weight_rejected():
    with pytest.raises(ValueError):
        VerifierPipeline([WeightedVerifier(MathVerifier(reference_from_prompt=True), weight=-1), WeightedVerifier(MathVerifier(reference_from_prompt=True), weight=2)])


def test_reward_function_prompt_length_mismatch():
    with pytest.raises(ValueError):
        reward_function(MathVerifier(reference_from_prompt=True))(["a"], ["1", "2"], answer=["1", "2"])


def test_judge_picks_json_with_score_among_many():
    j = LLMJudgeVerifier(judge=lambda t: 'ctx {"note": "x"} verdict {"score": 9, "confidence": 0.5} {"other": 1}')
    r = j("q", "a")
    assert r.score == pytest.approx(0.9) and r.diagnosis.confidence == pytest.approx(0.5)


def test_judge_rejects_non_finite_score():
    j = LLMJudgeVerifier(judge=lambda t: '{"score": NaN} Score: 7')
    assert j("q", "a").score == pytest.approx(0.7)


@pytest.mark.parametrize("bad", ["../outside", "a/b", "..", ".hidden", "", "a\\b", "x" * 0 + "-x"])
def test_registry_rejects_bad_names(tmp_path, bad):
    reg = VerifierRegistry(registry_dir=tmp_path / "reg")
    with pytest.raises(ValueError):
        reg.publish(MathVerifier(reference_from_prompt=True), name=bad)
    assert not (tmp_path / "outside").exists()


def test_registry_good_name_roundtrip(tmp_path):
    reg = VerifierRegistry(registry_dir=tmp_path / "reg")
    reg.publish(MathVerifier(reference_from_prompt=True), name="my-math_1.0")
    assert reg.pull("my-math_1.0").id == "math_verifier"
    reg.remove("my-math_1.0")


@pytest.mark.skipif(os.name == "nt", reason="process-group check is POSIX only")
def test_timeout_kills_child_processes(tmp_path):
    marker = tmp_path / "alive.txt"
    child = f"import time; time.sleep(2); open({str(marker)!r}, 'w').write('x')"
    code = f"import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', {child!r}])\nwhile True: pass"
    r = CodeVerifier(timeout=0.5)("q", code)
    assert r.diagnosis.mismatch_type == "timeout"
    time.sleep(3)
    assert not marker.exists()


def test_balanced_accuracy():
    cases = [("q", "42", True, "42"), ("q", "41", False, "42"), ("q", "41", True, "42")]
    r = AuditEngine().run(MathVerifier(reference_from_prompt=True), cases)
    assert r.balanced_accuracy == pytest.approx(0.75)
