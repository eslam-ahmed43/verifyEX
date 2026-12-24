import json

import pytest

from verifyEX.cli import main, split_target

GOOD = [
    {"prompt": "What is 2+2?", "completion": "#### 4", "expected": "4"},
    {"prompt": "What is 10*5?", "completion": "#### 50", "expected": "50"},
]
MIXED = GOOD + [{"prompt": "What is 100/4?", "completion": "The answer is 30", "expected": "25"}]

CUSTOM = '''
from verifyEX import BaseVerifier, VerifyResult


class PrefixVerifier(BaseVerifier):
    id = "prefix"
    threshold = 1.0

    def verify(self, prompt, completion):
        if completion.startswith("Answer:"):
            return VerifyResult.ok(1.0, "ok")
        return VerifyResult.fail("missing prefix", expected="Answer:", got=completion[:20])
'''


def write_cases(tmp_path, rows, name="cases.jsonl"):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return str(p)


def test_audit_builtin(tmp_path, capsys):
    code = main(["audit", "math", "--cases", write_cases(tmp_path, GOOD)])
    out = capsys.readouterr().out
    assert code == 0
    assert "Reliability" in out


def test_audit_json_output(tmp_path, capsys):
    main(["audit", "math", "--cases", write_cases(tmp_path, MIXED), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["total"] == 3
    assert data["passed"] == 2


def test_audit_min_reliability_fails(tmp_path):
    code = main(["audit", "math", "--cases", write_cases(tmp_path, MIXED), "--min-reliability", "0.9"])
    assert code == 1


def test_audit_min_reliability_passes(tmp_path):
    code = main(["audit", "math", "--cases", write_cases(tmp_path, GOOD), "--min-reliability", "0.9"])
    assert code == 0


def test_audit_json_array_cases(tmp_path):
    p = tmp_path / "cases.json"
    p.write_text(json.dumps(GOOD), encoding="utf-8")
    assert main(["audit", "math", "--cases", str(p)]) == 0


def test_audit_custom_file(tmp_path, capsys):
    f = tmp_path / "my_verifier.py"
    f.write_text(CUSTOM, encoding="utf-8")
    cases = write_cases(tmp_path, [
        {"prompt": "p", "completion": "Answer: 1"},
        {"prompt": "p", "completion": "nope"},
    ])
    code = main(["audit", f"{f}:PrefixVerifier", "--cases", cases, "--json"])
    data = json.loads(capsys.readouterr().out)
    assert code == 0
    assert data["verifier"] == "prefix"
    assert data["passed"] == 1


def test_audit_custom_file_autodetect(tmp_path, capsys):
    f = tmp_path / "my_verifier.py"
    f.write_text(CUSTOM, encoding="utf-8")
    cases = write_cases(tmp_path, [{"prompt": "p", "completion": "Answer: 1"}])
    assert main(["audit", str(f), "--cases", cases]) == 0


def test_unknown_target_exits(tmp_path):
    with pytest.raises(SystemExit):
        main(["audit", "does-not-exist", "--cases", write_cases(tmp_path, GOOD),
              "--registry-dir", str(tmp_path / "reg")])


def test_bad_cases_exits(tmp_path):
    bad = write_cases(tmp_path, [{"prompt": "only prompt"}])
    with pytest.raises(SystemExit):
        main(["audit", "math", "--cases", bad])


def test_verify_pass_and_fail(capsys):
    assert main(["verify", "math", "--prompt", "What is 2+2?", "--completion", "#### 4", "--expected", "4"]) == 0
    assert main(["verify", "math", "--prompt", "What is 2+2?", "--completion", "#### 5", "--expected", "4"]) == 1
    assert main(["verify", "math", "--prompt", "What is 2+2? #### 4", "--completion", "#### 4"]) == 1


def test_list_empty_registry(tmp_path, capsys):
    assert main(["list", "--registry-dir", str(tmp_path / "reg")]) == 0
    assert "empty" in capsys.readouterr().out


def test_list_after_publish(tmp_path, capsys):
    from verifyEX import MathVerifier, VerifierRegistry

    reg = VerifierRegistry(tmp_path / "reg")
    reg.publish(MathVerifier(reference_from_prompt=True), name="gsm8k", author="me", tags=["math"])
    main(["list", "--registry-dir", str(tmp_path / "reg")])
    assert "gsm8k" in capsys.readouterr().out


def test_registry_target(tmp_path):
    from verifyEX import MathVerifier, VerifierRegistry

    reg = VerifierRegistry(tmp_path / "reg")
    reg.publish(MathVerifier(reference_from_prompt=True), name="gsm8k")
    code = main(["audit", "gsm8k", "--cases", write_cases(tmp_path, GOOD),
                 "--registry-dir", str(tmp_path / "reg")])
    assert code == 0


def test_split_target_windows_paths():
    assert split_target("C:\\Users\\me\\v.py:Foo") == ("C:\\Users\\me\\v.py", "Foo")
    assert split_target("C:\\Users\\me\\v.py") == ("C:\\Users\\me\\v.py", "")
    assert split_target("C:/Users/me/v.py:Foo") == ("C:/Users/me/v.py", "Foo")
    assert split_target("v.py:Foo") == ("v.py", "Foo")
    assert split_target("v.py") == ("v.py", "")
    assert split_target("gsm8k") == ("gsm8k", "")


def test_cases_command_writes_labeled_file(tmp_path, capsys):
    out = tmp_path / "gen.jsonl"
    assert main(["cases", "math", "--answers", "42", "-7", "1000", "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert any(r["should_pass"] for r in rows)
    assert any(not r["should_pass"] for r in rows)
    assert all(set(r) == {"prompt", "completion", "should_pass", "expected"} for r in rows)


def test_cases_command_rejects_non_numbers():
    with pytest.raises(SystemExit):
        main(["cases", "math", "--answers", "abc"])


def test_generated_cases_audit_cleanly(tmp_path, capsys):
    out = tmp_path / "gen.jsonl"
    main(["cases", "math", "--answers", "42", "3.5", "1000", "12345", "--out", str(out)])
    capsys.readouterr()
    code = main(["audit", "math", "--cases", str(out), "--json", "--min-reliability", "1.0"])
    data = json.loads(capsys.readouterr().out)
    assert code == 0
    assert data["false_negatives"] == 0
    assert data["false_positives"] == 0
    assert data["misjudged"] == []


def test_audit_labels_catch_a_lenient_verifier(tmp_path, capsys):
    f = tmp_path / "lenient.py"
    f.write_text(
        "from verifyEX import BaseVerifier, VerifyResult\n"
        "class Lenient(BaseVerifier):\n"
        "    id = 'lenient'\n"
        "    threshold = 1.0\n"
        "    def verify(self, prompt, completion):\n"
        "        return VerifyResult.ok(1.0, 'always yes')\n",
        encoding="utf-8",
    )
    cases = write_cases(tmp_path, [
        {"prompt": "p", "completion": "right", "should_pass": True},
        {"prompt": "p", "completion": "wrong", "should_pass": False},
    ])
    code = main(["audit", str(f), "--cases", cases, "--json", "--min-reliability", "0.9"])
    data = json.loads(capsys.readouterr().out)
    assert code == 1
    assert data["false_positives"] == 1
    assert data["misjudged"][0]["completion"] == "wrong"


def test_invalid_should_pass_exits(tmp_path):
    bad = write_cases(tmp_path, [{"prompt": "p", "completion": "c", "should_pass": "yes"}])
    with pytest.raises(SystemExit):
        main(["audit", "math", "--cases", bad])
