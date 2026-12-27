import pytest

from verifyEX import MathVerifier, VerifierPipeline, WeightedVerifier, AuditEngine
from verifyEX.audit import fuzz_math_cases, math_cases


def passed(completion, expected="42", **kwargs):
    return MathVerifier(**kwargs)("q", completion, expected=expected).passed


@pytest.mark.parametrize(
    "completion",
    [
        "\\boxed{42} No, that is wrong. The answer is 43.",
        "#### 42\nthe final answer is 43",
        "<answer>42</answer> Actually the answer is 43",
        "\\boxed{42}\nAfter checking, the final answer is 43.",
        "I don't know. 42",
        "41 42",
        "probably 41, maybe 42",
        "The answer is 42 is incorrect",
        "The answer is 42 million",
        "The answer is 42 thousand",
        "The answer is -42",
        "The answer is \u221242",
    ],
)
def test_review_cases_are_rejected(completion):
    assert not passed(completion)


@pytest.mark.parametrize(
    "completion",
    [
        "\\boxed{42}\nThe answer is 42.",
        "the answer is: $\\boxed{42}$",
        "<answer>#### 42</answer>",
        "First 3 + 4 = 7. The answer is 42.",
    ],
)
def test_consistent_answers_still_pass(completion):
    assert passed(completion)


def test_unicode_minus_and_scale_words_have_the_right_value():
    assert passed("The answer is \u22125", "-5")
    assert passed("The answer is 5 million", "5000000")
    assert not passed("The answer is 5 million", "5")
    assert passed("about 2.5 billion in total. The answer is 2.5 billion", "2500000000")


def test_integers_are_compared_exactly_at_any_scale():
    assert not passed("1000000001", "1000000000")
    assert not passed("1000000000500", "1000000000000")
    assert passed("1000000000", "1000000000")


def test_decimals_use_relative_tolerance():
    assert passed("3.5000001", "3.5")
    assert not passed("3.6", "3.5")
    assert not MathVerifier()("q", "0.3333", expected="0.3333333333").passed
    assert MathVerifier(rel_tol=1e-3)("q", "0.3333", expected="0.3333333333").passed


def test_no_reference_is_a_failure_not_a_guess():
    result = MathVerifier()("Tom has 3 apples and buys 4 more. He started on day 5.", "5")
    assert not result.passed
    assert result.diagnosis.mismatch_type == "no_reference"
    assert MathVerifier(reference_from_prompt=True)("Compute it. #### 5", "5").passed


def test_units_and_currency_symbols_are_ignored_by_design():
    assert passed("5 EUR", "$5", rel_tol=0)


def test_pipeline_result_has_latency_and_id():
    pipeline = VerifierPipeline([WeightedVerifier(MathVerifier(), weight=1.0)])
    result = pipeline("q", "42", expected="42")
    assert result.verifier_id == "pipeline" and result.latency_ms > 0
    report = AuditEngine().run(pipeline, [("q", "42", True, "42")])
    assert report.avg_latency_ms > 0


def test_generated_cases_carry_their_reference():
    assert all(len(c) == 4 for c in math_cases(["42"]))
    assert all("expected" in c for c in fuzz_math_cases(["42"], seed=0))


def test_registry_round_trips_configuration(tmp_path):
    from verifyEX import CodeVerifier, VerifierRegistry

    registry = VerifierRegistry(tmp_path / "reg")
    registry.publish(MathVerifier(rel_tol=0.5), name="loose")
    registry.publish(CodeVerifier(test_cases=[("f(1)", "2")], timeout=3.0), name="code")
    assert float(registry.pull("loose").rel_tol) == 0.5
    pulled = registry.pull("code")
    assert pulled.timeout == 3.0
    assert pulled.test_cases[0][0] == "f(1)"
    assert registry.info("loose").config == {"rel_tol": 0.5}


def test_registry_warns_when_configuration_is_not_storable(tmp_path):
    from verifyEX import LLMJudgeVerifier, VerifierRegistry

    registry = VerifierRegistry(tmp_path / "reg")
    with pytest.warns(UserWarning, match="cannot be stored"):
        registry.publish(LLMJudgeVerifier(judge=lambda prompt: '{"score": 1}'), name="judge")


def test_registry_publish_from_a_script_can_be_pulled_elsewhere(tmp_path):
    import subprocess
    import sys
    import textwrap

    script = tmp_path / "my_verifier.py"
    script.write_text(
        textwrap.dedent(
            """
            import sys
            from verifyEX import BaseVerifier, VerifyResult, VerifierRegistry

            class Always(BaseVerifier):
                id = "always"
                threshold = 1.0
                def verify(self, prompt, completion):
                    return VerifyResult.ok(1.0, "ok")

            if __name__ == "__main__":
                VerifierRegistry(sys.argv[1]).publish(Always(), name="always")
            """
        ),
        encoding="utf-8",
    )
    registry_dir = tmp_path / "reg"
    import os
    from pathlib import Path

    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    subprocess.run([sys.executable, str(script), str(registry_dir)], check=True, cwd=tmp_path, env=env)
    from verifyEX import VerifierRegistry

    assert VerifierRegistry(registry_dir).pull("always")("p", "c").passed


def test_async_reward_fails_loudly_when_the_column_is_missing():
    import asyncio

    from verifyEX import async_reward_function

    fn = async_reward_function(MathVerifier())
    with pytest.raises(ValueError, match="did not pass a column"):
        asyncio.run(fn(["q"], ["42"], solution=["42"]))


def test_format_verifiers_do_not_need_the_column():
    from verifyEX import TagFormatVerifier, reward_function

    fn = reward_function(TagFormatVerifier())
    assert fn(["q"], ["<think>a</think><answer>1</answer>"]) == [1.0]


def test_judge_uses_the_last_score_not_the_first():
    from verifyEX.verifiers.llm_judge import _parse_reply

    assert _parse_reply('the rubric example was {"score": 10} but my verdict is {"score": 0}')[0] == 0.0
    assert _parse_reply("score: 10 ... final score: 2")[0] == 2.0


def test_verifier_versions_follow_the_package_version():
    import verifyEX

    assert MathVerifier.version == verifyEX.__version__


def test_audit_rejects_string_labels():
    with pytest.raises(ValueError, match="should_pass must be True or False"):
        AuditEngine().run(MathVerifier(), [{"prompt": "q", "completion": "1", "should_pass": "false", "expected": "1"}])


def test_audit_survives_a_verifier_that_raises():
    from verifyEX import BaseVerifier, VerifyResult

    class Broken(BaseVerifier):
        id = "broken"
        threshold = 1.0

        def verify(self, prompt, completion):
            raise RuntimeError("boom")

    report = AuditEngine().run(Broken(), [("p", "c", True), ("p", "c", False)])
    assert report.total == 2
    assert report.false_negatives == 1 and report.false_positives == 0
    assert report.mismatch_distribution == {"verifier_error": 2}


def test_audit_warns_when_a_side_is_missing():
    from verifyEX import BaseVerifier, VerifyResult

    class Always(BaseVerifier):
        id = "always"
        threshold = 1.0

        def verify(self, prompt, completion):
            return VerifyResult.ok(1.0, "yes")

    report = AuditEngine().run(Always(), [("p", "c"), ("p", "d")])
    assert report.reliability_score == 1.0
    assert "no should-fail cases" in report.summary()


def test_cli_audit_keeps_categories(tmp_path, capsys):
    import json

    from verifyEX.cli import main

    cases = tmp_path / "c.jsonl"
    cases.write_text(
        json.dumps({"prompt": "q", "completion": "42", "should_pass": True, "expected": "42", "category": "plain"})
        + "\n",
        encoding="utf-8",
    )
    main(["audit", "math", "--cases", str(cases)])
    assert "plain" in capsys.readouterr().out


import pytest as _pytest


@_pytest.mark.parametrize("completion", [
    "\\boxed{42}\nCorrection: 43",
    "The answer is 42.\nActually, after recalculating, 43.",
    "The answer might plausibly be 42.",
    "\\boxed{42}\nOops, my mistake. It is 43.",
])
def test_unmarked_corrections_and_new_hedges_do_not_pass_the_first_answer(completion):
    from verifyEX import MathVerifier
    assert not MathVerifier()("q", completion, "42").passed


@_pytest.mark.parametrize("completion", [
    "\\boxed{42}\nWait, let me verify: 6 * 7 = 42.",
    "The answer is 42.\nActually, 6 * 7 = 42, so that is right.",
])
def test_a_check_that_confirms_the_answer_still_passes(completion):
    from verifyEX import MathVerifier
    assert MathVerifier()("q", completion, "42").passed


def test_scientific_notation_fails_closed():
    from verifyEX import MathVerifier
    assert not MathVerifier()("q", "\\boxed{1e3}", "1000").passed
