# Exploratory Research: Zero-Shot & Repair-Guided Security Patching with `Swift-Qwen4-35B-A3B`

> **Note:** Exploratory research conducted strictly on `research-qwen4-35b-a3b`. The finalized competition submission (`nullxgery/gpt-oss-20b-secpatch-grpo`, `checkpoint-30`, `59.78%` 3-seed strict pass) remains untouched on `work`.

## Objective
Evaluate whether `ukisai/Swift-Qwen4-35B-A3B` can produce surgical, policy-compliant Python security patches on `nullxgery/halo-secpatch-v1` (`test` split) using inference-time constraints and live White Circle policy scoring (`environment_id=96c8454a-9c3b-4ae2-b17e-170ddf403a4f`, 20 active `halo-grpo` policies), without additional weight fine-tuning.

## Progression Across Experiments

| Configuration | Slice (`test`) | Pass@1 Strict | Final Strict Pass | AST Valid | Symbol Preserved | CWE-Free | WC Clean | Avg Diff | Avg Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unpolished zero-shot (`1536` tok) | `idx=0..19` (20) | 35.0% | 35.0% | 85.0% | 65.0% | 95.0% | — | 32.7 L | ~152.0s |
| Unpolished zero-shot (`2560` tok) | `idx=15..18` (4) | 50.0% | 50.0% | 100.0% | 50.0% | 100.0% | 75.0% | 78.5 L | 287.2s |
| `--disable-thinking` + symbol lock + 1-step repair | `idx=15..18` (4) | 25.0% | 50.0% | 100.0% | 100.0% | 75.0% | 50.0% | 9.0 L | 38.3s |
| `--disable-thinking` + symbol lock + 1-step repair | `idx=0..19` (20) | 80.0% | 90.0% | 100.0% | 100.0% | 95.0% | 90.0% | 10.0 L | 26.8s |
| + Targeted CWE/policy remediation hint | `idx=15..18` (4) | 25.0% | **75.0%** | **100.0%** | **100.0%** | **100.0%** | **75.0%** | **9.2 L** | **37.2s** |
| + Targeted CWE/policy remediation hint | `idx=0..19` (20) | 75.0% | **90.0%** | **100.0%** | **100.0%** | **95.0%** | **95.0%** | **11.2 L** | **25.8s** |

## Key Findings
1. **Symbol-anchored prompting + `--disable-thinking` eliminates bloat and symbol drops:** Diff size fell from `78.5` lines (`2,441.5` tokens) to `9.2–10.0` lines (`213.8–240.8` tokens), lifting top-level symbol preservation to **100%**.
2. **Closed-loop AST + CWE + White Circle repair rescues borderline patches:** Feeding back exact failure reasons (`missing_symbols`, `out_cwe_hits`, `wc_flagged_policies`) and targeted remediation hints raised `idx=15..18` strict pass from `50.0%` to `75.0%` and CWE-free rate to `100.0%` with `0` introduced CWEs.
3. **Comparison to `ft-gpt-oss` (`work`):** While inference-time repair is effective when multiple turns and live policy checks are available, single-pass reliability without retry loops still benefits from dedicated SFT + online GRPO weight alignment (`nullxgery/gpt-oss-20b-secpatch-grpo`).
