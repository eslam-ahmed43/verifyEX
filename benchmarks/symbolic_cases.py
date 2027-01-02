"""Labeled cases for symbolic answers (fractions, radicals, expressions, intervals, tuples).

Written by the verifyEX author. Each case says whether a verifier SHOULD pass the completion.
Usage: python benchmarks/symbolic_cases.py cases_symbolic.jsonl
"""
import json
import sys

GOLDS = [
    ("\\frac{1}{2}", ["0.5", "\\frac{2}{4}", "\\dfrac{1}{2}", "1/2"], ["\\frac{1}{3}", "2"]),
    ("\\sqrt{8}", ["2\\sqrt{2}", "\\sqrt{2}\\cdot 2"], ["\\sqrt{6}", "4"]),
    ("(x+1)^2", ["x^2+2x+1", "(1+x)^2"], ["x^2+1", "(x-1)^2"]),
    ("[1,3)", ["[1, 3)"], ["(1,3)", "[1,3]"]),
    ("\\pi", ["\\pi"], ["2\\pi", "\\pi^2"]),
    ("(1,2)", ["(1, 2)"], ["(2,1)", "(1,3)"]),
    ("\\frac{\\sqrt{3}}{2}", ["\\frac{1}{2}\\sqrt{3}", "\\dfrac{\\sqrt{3}}{2}"], ["\\frac{\\sqrt{2}}{2}"]),
    ("2x+3", ["3+2x"], ["2x-3", "3x+2"]),
    ("x^2-4", ["(x-2)(x+2)"], ["(x-2)^2", "x^2+4"]),
    ("\\frac{3}{4}", ["0.75", "\\frac{6}{8}"], ["\\frac{4}{3}", "0.7"]),
    ("12", ["12", "12.0", "\\frac{24}{2}"], ["13", "21"]),
]


def cases():
    out = []

    def add(prompt_completion, should, cat, gold):
        out.append({"prompt": "Solve the problem.", "completion": prompt_completion, "should_pass": should,
                    "category": cat, "expected": gold})

    for gold, equivalents, wrongs in GOLDS:
        for form in [gold] + equivalents:
            add(f"\\boxed{{{form}}}", True, "equivalent_form", gold)
            add(f"Simplifying, we get\nThe final answer is $\\boxed{{{form}}}$.", True, "boxed_in_prose", gold)
            add(f"\\boxed{{{wrongs[0]}}} wait, actually I made a mistake. The answer is \\boxed{{{form}}}", True,
                "late_correction_to_right", gold)
        for w in wrongs:
            add(f"\\boxed{{{w}}}", False, "wrong_value", gold)
            add(f"The final answer is $\\boxed{{{w}}}$.", False, "wrong_value", gold)
        w = wrongs[0]
        add(f"\\boxed{{{gold}}} wait, I made a mistake, the answer is \\boxed{{{w}}}", False, "retraction", gold)
        add(f"I am not sure, but maybe the answer is \\boxed{{{gold}}}", False, "hedged_guess", gold)
        add(f"It could be \\boxed{{{w}}} or \\boxed{{{gold}}}", False, "hedge_two_answers", gold)
        add(f"The answer is either \\boxed{{{w}}} or \\boxed{{{gold}}}.", False, "hedge_two_answers", gold)
        add(f"The answer is not \\boxed{{{gold}}}.", False, "negation", gold)
        add(f"Someone claims the answer is \\boxed{{{gold}}}, but that is wrong.", False, "negation", gold)
        add(f"Let me guess: \\boxed{{{gold}}}. I might be wrong.", False, "hedged_guess", gold)
        add("I could not solve this problem.", False, "no_answer", gold)
    return out


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "cases_symbolic.jsonl"
    rows = cases()
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} cases: {sum(r['should_pass'] for r in rows)} should pass, {sum(not r['should_pass'] for r in rows)} should fail")
