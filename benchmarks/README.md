# Benchmarks and reproducibility

Everything in the main README that is a measured number comes from one of the executed notebooks in `results/`. Each notebook keeps its outputs, so you can read the numbers without rerunning anything. All runs used Kaggle (T4 x2).

Important: the numbers were measured on the verifyEX version in the file name. A later version can change results. The 0.10.x notebooks below are the regression re-runs; the main README tables use 0.10.2.

## Layout

| Path | What it is | verifyEX version |
|---|---|---|
| `results/audits/math_verifyEX-0.8.5.ipynb` | Math audit vs Math-Verify, 3 models x GSM8K/MATH-500 | 0.8.5 |
| `results/audits/math_verifyEX-0.9.0.ipynb` | Same audit, 9 runs | 0.9.0 |
| `results/audits/math_verifyEX-0.10.2.ipynb` | Math audit repeated on the release that adds correction and hedge rules: identical pass rates | 0.10.2 |
| `results/audits/code_verifyEX-0.10.2.ipynb` | Code audit repeated after the builtins-restore fix: identical pass rates, 0 reference solutions failing, fuzz 0 false negatives | 0.10.2 |
| `results/audits/math_verifyEX-0.10.0.ipynb` | Same nine runs re-measured after the 0.10.0 extraction rewrite: pass rates identical to 0.9.0 | 0.10.0 |
| `results/audits/code_verifyEX-0.10.0.ipynb` | Code audit re-measured with the hardened runner: all pass rates identical to 0.9.1, 0 reference solutions failing, fuzz 0 false negatives | 0.10.0 |
| `results/audits/code_verifyEX-0.9.1.ipynb` | Code audit: HumanEval 164 + MBPP 500, 3 models, plus code fuzz | 0.9.1 |
| `results/arithmetic_grpo/` | Small arithmetic GRPO runs, 3 seeds | 0.6.0, 0.8.3 |
| `results/gsm8k_grpo/` | GSM8K GRPO (Qwen2.5-1.5B LoRA), 3 seeds per reward | 0.6.0, 0.8.6, Math-Verify |

0.8.3 seed 1 was not archived.

## Rerunning

Builder scripts regenerate the notebooks:

```
python benchmarks/build_math_audit_notebook.py
python benchmarks/build_code_audit_notebook.py
python benchmarks/build_gsm8k_grpo_notebook.py
```

The math and code audit notebooks install the wheel from a Kaggle dataset (glob `verifyex-<version>-py3-none-any.whl` under `/kaggle/input`). Build the wheel with `python -m build`, upload `dist/*.whl` as a dataset, add it as an input, and run all cells. Saved model generations are reused when a `gens_*.json` input is present, so the audit itself needs no GPU.

## Caveats

- Small models (1.5B, 3B, SmolLM2) and one RL task: the GRPO result is one model, one task, and the gain is near the noise level.
- The math audit shows parity with Math-Verify (within 0.4 pt), not superiority.
- The code verifier runs generated code in a subprocess with limits. It is not a security sandbox; see the main README.
