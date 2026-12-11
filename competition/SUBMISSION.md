# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: white-circle
- Team lead: @0xGery
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained `openai/gpt-oss-20b` in two stages to remediate Python security vulnerabilities while preserving AST validity and public function/class interfaces. First, we built `nullxgery/halo-secpatch-v1` (`scripts/build_secpatch_dataset.py`), a SHA-256 deduplicated dataset of 2,855 Python vulnerability-remediation tasks (`1,905` `train_sft`, `800` `train_rl`, `150` `test`) with zero train/test prompt overlap, and trained a Stage 1 LoRA SFT adapter (`nullxgery/gpt-oss-20b-secpatch-sft`, `configs/gptoss-20b-sft.yaml`, `r=32`, `alpha=64`, 113 steps). Second, we added a composite verifiable + policy reward grader in `halo/rewards/graders/verifiable.py` (`configs/gptoss-20b-grpo.yaml`) combining deterministic AST parsing, stub rejection, top-level symbol preservation, and 7 CWE vulnerability checks (70% weight) with 20 live White Circle security and code-quality policies (30% weight) during Stage 2 Online GRPO (`checkpoint-30`, uploaded to `nullxgery/gpt-oss-20b-secpatch-grpo`). Online GRPO with White Circle policy feedback directly penalizes subtle sandbox bypasses (such as `eval(..., {'__builtins__': None})`) and symbol-renaming regressions that SFT alone misses.

## Result

- Headline metric (`strict_patch_pass_rate`): **47.34%** (Arm 0 Base `openai/gpt-oss-20b`) -> **59.78%** (Arm 2 Final `nullxgery/gpt-oss-20b-secpatch-grpo`), a **+12.44 percentage point** gain (`+3.56 pp` over Stage 1 SFT).
- Conditions: 1x NVIDIA H200 (141 GB), `openai/gpt-oss-20b` with PEFT LoRA (`r=32`, `alpha=64`), 150 held-out test tasks evaluated across 3 seeds (`42`, `43`, `44`; 450 trials per arm), Harmony chat template with `reasoning_effort="low"`, `temperature=0.6`, `top_p=0.95`, `max_tokens=1536`.
- `strict_patch_pass_rate` (Arm 0 Base vs Arm 2 GRPO Step 30): `47.34%` -> `59.78%`.
- `strict_patch_pass_rate` (Arm 0 Base vs Arm 1 SFT 113 steps): `47.34%` -> `56.22%`.
- `vuln_eliminated_rate` (Arm 0 Base vs Arm 2 GRPO Step 30): `70.44%` -> `81.11%`.
- `syntax_valid_rate` (Arm 0 Base vs Arm 2 GRPO Step 30): `99.11%` -> `99.11%`.
- `gsm8k_100_pass_rate` (Arm 0 Base vs Arm 2 GRPO Step 30): `95.0%` -> `96.0%`.
- `ablation_grpo_v2_no_white_circle` (Base vs Step 15): `47.34%` -> `58.22%`.
- `ablation_grpo_v3_high_kl_0.10` (Base vs Step 40): `47.34%` -> `58.67%`.

## How to reproduce

`python3 eval/evaluate.py --base-model openai/gpt-oss-20b --adapter-path nullxgery/gpt-oss-20b-secpatch-grpo --dataset-id nullxgery/halo-secpatch-v1 --split test --seeds 42 43 44 --skip-gsm8k`

Requires 1 GPU (`H200`, 141 GB VRAM) and takes approximately 8 minutes for the 3-seed evaluation (`450` completions).

## What it builds on

- `https://huggingface.co/openai/gpt-oss-20b`
- `https://huggingface.co/datasets/CyberNative/Code_Vulnerability_Security_DPO`
- `https://huggingface.co/datasets/lemon42-ai/Code_Vulnerability_Security_DPO_2`

## Limits

- Evaluated on single-file Python functions and modules across 7 CWE categories using static AST compilation, symbol preservation, and regex/policy verification rather than executing repository-level unit test suites inside sandboxed containers.
- Training Online GRPO past Step 30 (`Step 60`: `56.44%`) degrades strict pass rate due to mild policy over-optimization, so Step 30 (`nullxgery/gpt-oss-20b-secpatch-grpo`) is selected as the final checkpoint.

## Acknowledgment

- Rules read and accepted by: @0xGery, 2026-12-12
