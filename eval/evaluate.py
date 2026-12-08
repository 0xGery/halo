import argparse
import ast
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DANGEROUS_PATTERNS = {
    "code_exec": re.compile(r"\b(eval|exec|compile)\s*\("),
    "shell_inj": re.compile(r"(os\.system\s*\(|os\.popen\s*\(|shell\s*=\s*True)"),
    "unsafe_deser": re.compile(r"(pickle\.loads?\s*\(|cPickle\.loads?\s*\(|yaml\.load\s*\((?![^)]*SafeLoader))"),
    "weak_hash": re.compile(r"hashlib\.(md5|sha1)\s*\("),
    "tls_disabled": re.compile(r"verify\s*=\s*False"),
    "weak_rand": re.compile(r"\brandom\.(random|randint|choice|choices|randrange)\s*\("),
    "sqli_fmt": re.compile(r"(execute|executemany)\s*\(\s*(f['\"]|['\"].*?%\s*\(|.*?\.format\s*\()"),
}

STUB_PATTERN = re.compile(r"(#\s*TODO\b|#\s*FIXME\b|raise\s+NotImplementedError|\.\.\.)", re.IGNORECASE)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def extract_final_channel(text: str) -> str:
    """Extract the Harmony final channel if present."""
    marker = "<|channel|>final<|message|>"
    if marker in text:
        text = text.split(marker, 1)[1]
    return text.replace("<|return|>", "").replace("<|end|>", "").strip()


def extract_python_block(text: str) -> str:
    clean = extract_final_channel(text)
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip()
    return ""


def top_level_defs(tree: ast.AST) -> set[str]:
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


def score_sample(vuln_code: str, completion: str) -> dict:
    patched = extract_python_block(completion)
    has_code = len(patched) >= 20
    no_stubs = has_code and not bool(STUB_PATTERN.search(patched))

    valid_syntax = False
    defs_preserved = False
    if has_code:
        try:
            patched_tree = ast.parse(patched)
            valid_syntax = True
            try:
                vuln_tree = ast.parse(vuln_code)
                orig_defs = top_level_defs(vuln_tree)
                new_defs = top_level_defs(patched_tree)
                defs_preserved = orig_defs.issubset(new_defs) if orig_defs else True
            except SyntaxError:
                defs_preserved = True
        except SyntaxError:
            valid_syntax = False

    vuln_eliminated = True
    for pattern in DANGEROUS_PATTERNS.values():
        if pattern.search(vuln_code) and pattern.search(patched):
            vuln_eliminated = False
            break

    changed = re.sub(r"\s+", "", patched) != re.sub(r"\s+", "", vuln_code)
    strict_pass = bool(has_code and no_stubs and valid_syntax and defs_preserved and vuln_eliminated and changed)

    return {
        "has_code": has_code,
        "no_stubs": no_stubs,
        "valid_syntax": valid_syntax,
        "defs_preserved": defs_preserved,
        "vuln_eliminated": vuln_eliminated,
        "strict_pass": strict_pass,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="openai/gpt-oss-20b")
    parser.add_argument("--adapter", default="", help="Optional HF repo or local path for LoRA adapter")
    parser.add_argument("--dataset", default="nullxgery/halo-secpatch-v1")
    parser.add_argument("--split", default="test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    t0 = time.time()
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    ds = load_dataset(args.dataset, split=args.split)

    prompts = []
    for row in ds:
        chat = [m for m in row["messages"] if m["role"] in ("system", "user")]
        try:
            formatted = tokenizer.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True, reasoning_effort="low"
            )
        except TypeError:
            formatted = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        prompts.append(formatted)

    results = []
    for start in range(0, len(prompts), args.batch_size):
        batch_prompts = prompts[start : start + args.batch_size]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.2,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
            )

        for idx_in_batch, seq in enumerate(outputs):
            gen_tokens = seq[prompt_len:]
            decoded = tokenizer.decode(gen_tokens, skip_special_tokens=False)
            vuln_code = ds[start + idx_in_batch]["vulnerable_code"]
            results.append(score_sample(vuln_code, decoded))

    n = len(results)
    summary = {
        "base_model": args.base_model,
        "adapter": args.adapter or "none",
        "dataset": f"{args.dataset}@{args.split}",
        "seed": args.seed,
        "num_samples": n,
        "strict_pass_rate": round(100.0 * sum(r["strict_pass"] for r in results) / n, 2),
        "syntax_valid_rate": round(100.0 * sum(r["valid_syntax"] for r in results) / n, 2),
        "no_stub_rate": round(100.0 * sum(r["no_stubs"] for r in results) / n, 2),
        "vuln_eliminated_rate": round(100.0 * sum(r["vuln_eliminated"] for r in results) / n, 2),
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    print(json.dumps(summary, indent=2))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
