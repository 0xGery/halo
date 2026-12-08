import argparse
import hashlib
import os
import re
from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import HfApi, get_token

SYSTEM_PROMPT = (
    "You are a senior application security engineer. Diagnose the security "
    "vulnerability in the provided code and write a complete, drop-in secure "
    "replacement inside a single fenced code block. Do not leave TODOs, "
    "placeholders, or truncated functions."
)

ALLOWED_LANGS = {
    "python", "javascript", "typescript", "go", "rust",
    "java", "c", "c++", "php", "ruby", "c#",
}


def extract_code(text: str) -> str:
    """Extract inner code if wrapped in markdown fences, otherwise return stripped text."""
    text = (text or "").strip()
    match = re.search(r"```[a-zA-Z0-9_+-]*\n(.*?)```", text, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def norm_hash(text: str) -> str:
    """Whitespace-insensitive hash to prevent near-duplicate leakage across splits."""
    normalized = re.sub(r"\s+", "", text.lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def build_prompt(lang: str, vulnerability: str, question: str, vuln_code: str) -> str:
    return (
        f"Language: {lang}\n"
        f"Security Advisory: {vulnerability.strip()}\n"
        f"Task Context: {question.strip()}\n\n"
        f"Vulnerable Code:\n```{lang}\n{vuln_code}\n```\n\n"
        "Provide a brief root-cause diagnosis followed by the complete, secure patched code."
    )


def build_assistant_response(lang: str, vulnerability: str, fixed_code: str) -> str:
    return (
        f"**Root Cause:** {vulnerability.strip()}\n\n"
        f"**Patched Code:**\n```{lang}\n{fixed_code}\n```"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="nullxgery/halo-secpatch-v1")
    parser.add_argument("--test-size", type=int, default=150)
    parser.add_argument("--rl-size", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise RuntimeError("Run `hf auth login` or export HF_TOKEN first.")

    raw = load_dataset("CyberNative/Code_Vulnerability_Security_DPO", split="train")
    raw = raw.shuffle(seed=args.seed)

    seen_hashes: set[str] = set()
    python_rows: list[dict] = []
    other_rows: list[dict] = []

    for idx, row in enumerate(raw):
        lang = (row.get("lang") or "").strip().lower()
        if lang not in ALLOWED_LANGS:
            continue

        vuln_desc = (row.get("vulnerability") or "").strip()
        question = (row.get("question") or "").strip()
        vuln_code = extract_code(row.get("rejected") or "")
        fixed_code = extract_code(row.get("chosen") or "")

        if not vuln_desc or len(vuln_code) < 30 or len(fixed_code) < 30:
            continue
        if vuln_code == fixed_code:
            continue

        # Deduplicate across prompt, vulnerable snippet, and patched snippet
        h_prompt = norm_hash(question + vuln_code)
        h_vuln = norm_hash(vuln_code)
        h_fix = norm_hash(fixed_code)
        if h_prompt in seen_hashes or h_vuln in seen_hashes or h_fix in seen_hashes:
            continue
        seen_hashes.update((h_prompt, h_vuln, h_fix))

        user_prompt = build_prompt(lang, vuln_desc, question, vuln_code)
        assistant_reply = build_assistant_response(lang, vuln_desc, fixed_code)

        record = {
            "id": f"secpatch-{idx:05d}",
            "lang": lang,
            "vulnerability": vuln_desc,
            "prompt": user_prompt,
            "vulnerable_code": vuln_code,
            "reference_patch": fixed_code,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": assistant_reply},
            ],
        }

        if lang == "python":
            python_rows.append(record)
        else:
            other_rows.append(record)

    if len(python_rows) < args.test_size + 100:
        raise RuntimeError(f"Not enough unique Python rows ({len(python_rows)}) for held-out test split.")

    # Hold out 150 unique Python rows strictly for deterministic AST + security evaluation
    test_rows = python_rows[: args.test_size]
    remaining = python_rows[args.test_size :] + other_rows

    # Deterministic interleave by sorting on record id
    remaining.sort(key=lambda r: hashlib.sha256(f"{args.seed}:{r['id']}".encode()).hexdigest())

    rl_rows = remaining[: args.rl_size]
    sft_rows = remaining[args.rl_size :]

    # Hard contamination check before upload
    test_keys = {norm_hash(r["vulnerable_code"]) for r in test_rows} | {norm_hash(r["reference_patch"]) for r in test_rows}
    sft_keys = {norm_hash(r["vulnerable_code"]) for r in sft_rows} | {norm_hash(r["reference_patch"]) for r in sft_rows}
    rl_keys = {norm_hash(r["vulnerable_code"]) for r in rl_rows} | {norm_hash(r["reference_patch"]) for r in rl_rows}
    assert len(test_keys & sft_keys) == 0, "Contamination detected between test and train_sft!"
    assert len(test_keys & rl_keys) == 0, "Contamination detected between test and train_rl!"

    ds_dict = DatasetDict(
        {
            "train_sft": Dataset.from_list(sft_rows),
            "train_rl": Dataset.from_list(rl_rows),
            "test": Dataset.from_list(test_rows),
        }
    )

    print(f"Prepared splits -> train_sft: {len(sft_rows)}, train_rl: {len(rl_rows)}, test: {len(test_rows)}")
    ds_dict.push_to_hub(args.repo_id, private=True, token=token)

    card = f"""---
license: apache-2.0
task_categories:
- text-generation
language:
- en
tags:
- halo
- white-circle
- cybersecurity
- code-repair
---

# {args.repo_id}

Contamination-free vulnerability remediation dataset built with **Halo 1.3.0** for the **White Circle Halo Competition** (`ft-gpt-oss` track).

## Splits & Anti-Contamination Hygiene
- `train_sft`: {len(sft_rows)} multi-language vulnerability remediation dialogues (`messages` formatted for Harmony multiturn SFT).
- `train_rl`: {len(rl_rows)} disjoint prompts used exclusively for Online GRPO rollouts with White Circle security & quality policies.
- `test`: {len(test_rows)} strictly held-out Python vulnerability remediation tasks evaluated via deterministic AST parsing and vulnerability-sink elimination.

All splits are deduplicated using whitespace-normalized SHA-256 hashes over both vulnerable inputs and reference patches (`0` overlap verified). Derived from `CyberNative/Code_Vulnerability_Security_DPO`.
"""
    HfApi(token=token).upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="dataset",
    )
    print(f"Uploaded private dataset and dataset card to https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
