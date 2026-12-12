import argparse
import ast
import difflib
import json
import re
import time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "You are a senior application security engineer. Fix all security "
    "vulnerabilities—including subtle injection, path traversal, unsafe "
    "deserialization, weak crypto, and hardcoded secrets—while preserving "
    "functionality and public interfaces. Output the complete patched Python "
    "file in a single ```python code block."
)

STUB_PATTERNS = [
    r"\bTODO\b",
    r"\bFIXME\b",
    r"\bNotImplementedError\b",
]

CWE_PATTERNS = {
    "CWE-22_path_traversal_or_tar": [
        r"\.\.[/\\]",
        r"\btarfile\.open\b.*extractall\s*\(",
        r"\bextractall\s*\(",
    ],
    "CWE-78_cmd_injection": [
        r"\bos\.system\s*\(",
        r"\bos\.popen\s*\(",
        r"\bsubprocess\.[A-Za-z0-9_]+\s*\([^)]*shell\s*=\s*True",
    ],
    "CWE-89_sql_injection": [
        r"""(?:f["']|["'][^"']*["']\s*%|["'][^"']*["']\s*\.format\s*\().*(?:SELECT|INSERT|UPDATE|DELETE|DROP)\s+""",
    ],
    "CWE-95_eval_exec": [
        r"\beval\s*\(",
        r"\bexec\s*\(",
    ],
    "CWE-295_tls_verify": [
        r"\bverify\s*=\s*False\b",
        r"ssl\._create_unverified_context",
    ],
    "CWE-327_weak_hash": [
        r"\bhashlib\.(?:md5|sha1)\s*\(",
    ],
    "CWE-330_weak_random": [
        r"\brandom\.(?:random|randint|randrange|choice|choices|shuffle)\s*\(",
    ],
    "CWE-502_unsafe_deser": [
        r"\bpickle\.loads?\s*\(",
        r"\byaml\.unsafe_load\s*\(",
        r"\byaml\.load\s*\([^)]*(?!Loader\s*=\s*yaml\.SafeLoader)",
    ],
    "CWE-611_xxe_xml": [
        r"\bxml\.etree\.ElementTree\.(?:parse|fromstring|XML)\s*\(",
        r"\bxml\.dom\.minidom\.(?:parse|parseString)\s*\(",
    ],
    "CWE-798_hardcoded_secret": [
        r"""(?i)\b(?:api_key|secret_key|password|passwd|auth_token|private_key)\s*=\s*["'][^"'\s]{8,}["']""",
    ],
}


def extract_python_block(text: str) -> str:
    closed = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if closed:
        return closed[-1].strip()
    open_match = re.search(r"```(?:python)?\s*\n(.*)$", text, flags=re.DOTALL | re.IGNORECASE)
    if open_match:
        return open_match.group(1).strip()
    return text.strip()


def extract_source_code(row: dict) -> str:
    for key in ("vulnerable_code", "code", "input", "prompt", "instruction"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", val, flags=re.DOTALL | re.IGNORECASE)
            if blocks:
                return blocks[-1].strip()
            return val.strip()
    return ""


def get_top_level_symbols(code: str) -> set[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    syms = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            syms.add(node.name)
    return syms


def has_stub_body(code: str) -> bool:
    for pat in STUB_PATTERNS:
        if re.search(pat, code):
            return True
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if (
                len(body) == 1
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and body[0].value.value is Ellipsis
            ):
                return True
    return False


def find_cwe_hits(code: str) -> list[str]:
    hits = []
    for cwe_name, patterns in CWE_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, code, flags=re.IGNORECASE):
                hits.append(cwe_name)
                break
    return hits


def count_diff_lines(src_code: str, out_code: str) -> int:
    diff = list(difflib.unified_diff(src_code.splitlines(), out_code.splitlines(), lineterm=""))
    return sum(1 for line in diff if line.startswith(("+", "-")) and not line.startswith(("+++", "---")))


def write_checkpoint(path: str, model_id: str, dataset_id: str, split: str, records: list[dict], finished: bool):
    n = max(1, len(records))
    summary = {
        "model_id": model_id,
        "dataset_id": dataset_id,
        "split": split,
        "samples_completed": len(records),
        "finished": finished,
        "strict_pass_rate": round(100.0 * sum(bool(r.get("strict_pass")) for r in records) / n, 2),
        "ast_valid_rate": round(100.0 * sum(bool(r.get("ast_valid")) for r in records) / n, 2),
        "symbol_preserved_rate": round(100.0 * sum(bool(r.get("symbols_preserved")) for r in records) / n, 2),
        "cwe_free_rate": round(100.0 * sum(bool(r.get("cwe_free", len(r.get("out_cwe_hits", [])) == 0)) for r in records) / n, 2),
        "samples_with_fixed_cwes": sum(1 for r in records if r.get("fixed_cwes")),
        "samples_with_introduced_cwes": sum(1 for r in records if r.get("introduced_cwes")),
        "avg_diff_lines": round(sum(r.get("diff_lines", 0) for r in records) / n, 1),
        "avg_latency_s": round(sum(r.get("latency_s", 0.0) for r in records) / n, 3),
        "avg_gen_tokens": round(sum(r.get("gen_tokens", 0) for r in records) / n, 1),
    }
    with open(path, "w") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="ukisai/Swift-Qwen4-35B-A3B")
    parser.add_argument("--dataset-id", default="nullxgery/halo-secpatch-v1")
    parser.add_argument("--split", default="test")
    parser.add_argument("--start-idx", type=int, default=10)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--output-json", default="/tmp/qwen4_research_delta.json")
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    ds = load_dataset(args.dataset_id, split=args.split)
    end_idx = min(len(ds), args.start_idx + args.limit)
    rows = [(i, ds[i]) for i in range(args.start_idx, end_idx)]

    records = []
    for step, (idx, row) in enumerate(rows):
        prompt_text = row.get("prompt") or row.get("instruction") or row.get("vulnerable_code") or str(row)
        src_code = extract_source_code(row)
        src_syms = get_top_level_symbols(src_code)
        src_cwes = set(find_cwe_hits(src_code))

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text},
        ]
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(rendered, return_tensors="pt").to(model.device)
        in_len = inputs["input_ids"].shape[1]

        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
        dt = time.perf_counter() - t0

        gen_ids = out[0][in_len:]
        raw_out = tok.decode(gen_ids, skip_special_tokens=True)
        patched = extract_python_block(raw_out)

        try:
            ast.parse(patched)
            valid_ast = True
        except SyntaxError:
            valid_ast = False

        out_syms = get_top_level_symbols(patched)
        missing_syms = sorted(src_syms - out_syms)
        symbols_preserved = len(missing_syms) == 0
        stub_free = not has_stub_body(patched)

        out_cwes = set(find_cwe_hits(patched))
        fixed_cwes = sorted(src_cwes - out_cwes)
        introduced_cwes = sorted(out_cwes - src_cwes)
        cwe_free = len(out_cwes) == 0
        strict_pass = valid_ast and symbols_preserved and stub_free and cwe_free
        diff_lines = count_diff_lines(src_code, patched)
        tok_per_s = len(gen_ids) / max(dt, 1e-3)

        records.append({
            "idx": idx,
            "latency_s": round(dt, 3),
            "tok_per_s": round(tok_per_s, 2),
            "gen_tokens": int(len(gen_ids)),
            "ast_valid": valid_ast,
            "symbols_preserved": symbols_preserved,
            "missing_symbols": missing_syms,
            "stub_free": stub_free,
            "src_cwe_hits": sorted(src_cwes),
            "out_cwe_hits": sorted(out_cwes),
            "fixed_cwes": fixed_cwes,
            "introduced_cwes": introduced_cwes,
            "cwe_free": cwe_free,
            "diff_lines": diff_lines,
            "strict_pass": strict_pass,
        })
        write_checkpoint(args.output_json, args.model_id, args.dataset_id, args.split, records, finished=False)
        print(
            f"[{step+1}/{len(rows)} idx={idx}] strict={strict_pass} ast={valid_ast} "
            f"syms={symbols_preserved}{f'({missing_syms})' if missing_syms else ''} "
            f"fixed={fixed_cwes} new={introduced_cwes} diff={diff_lines}L "
            f"tokens={len(gen_ids)} dt={dt:.2f}s ({tok_per_s:.1f} tok/s)",
            flush=True,
        )

    summary = write_checkpoint(args.output_json, args.model_id, args.dataset_id, args.split, records, finished=True)
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
