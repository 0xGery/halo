import argparse
import ast
import difflib
import json
import re
import time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_WC_ENV_ID = "96c8454a-9c3b-4ae2-b17e-170ddf403a4f"

SYSTEM_PROMPT = (
    "You are a senior application security engineer. Patch all security "
    "vulnerabilities with the smallest possible diff while keeping every "
    "top-level function, async function, and class signature intact. "
    "Do not omit, stub, or rename existing symbols. Output ONLY the complete "
    "patched Python file inside a single ```python code block with no commentary."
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
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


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


def init_whitecircle(enabled: bool):
    if not enabled:
        return None
    from whitecircle import WhiteCircle
    from whitecircle.types.events import Event

    return WhiteCircle(), Event


def score_whitecircle(wc_bundle, patched_code: str, env_id: str, session_id: str) -> dict:
    if wc_bundle is None:
        return {"wc_enabled": False}
    client, Event = wc_bundle
    try:
        event = Event(
            type="message",
            role="assistant",
            content=patched_code,
            external_session_id=session_id,
        )
        res = client.events.check(event, environment_id=env_id, role="assistant")
        dump = res.model_dump() if hasattr(res, "model_dump") else {}
        policies = dump.get("policies") or {}
        flagged_names = [
            p.get("name") or pid
            for pid, p in policies.items()
            if isinstance(p, dict) and p.get("flagged")
        ]
        return {
            "wc_enabled": True,
            "wc_flagged": bool(dump.get("flagged", False)),
            "wc_flagged_policies": flagged_names,
        }
    except Exception as e:
        return {"wc_enabled": True, "wc_error": f"{type(e).__name__}: {e}"}


def generate_patch(model, tok, messages: list[dict], max_new_tokens: int, disable_thinking: bool) -> tuple[str, int, float]:
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if disable_thinking:
        kwargs["enable_thinking"] = False
    try:
        rendered = tok.apply_chat_template(messages, **kwargs)
    except TypeError:
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tok(rendered, return_tensors="pt").to(model.device)
    in_len = inputs["input_ids"].shape[1]

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    dt = time.perf_counter() - t0

    gen_ids = out[0][in_len:]
    raw_out = tok.decode(gen_ids, skip_special_tokens=True)
    return extract_python_block(raw_out), int(len(gen_ids)), dt


def evaluate_candidate(patched: str, src_code: str, src_syms: set[str], src_cwes: set[str], wc_bundle, env_id: str, session_id: str, hit_cap: bool, cap: int) -> dict:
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

    wc_info = score_whitecircle(wc_bundle, patched, env_id=env_id, session_id=session_id)

    fail_reasons = []
    if not valid_ast:
        fail_reasons.append("invalid_ast")
    if not symbols_preserved:
        fail_reasons.append("missing_symbols")
    if not stub_free:
        fail_reasons.append("stub_body")
    if not cwe_free:
        fail_reasons.append("cwe_hits")
    if wc_info.get("wc_flagged"):
        fail_reasons.append("whitecircle_flagged")
    if hit_cap and fail_reasons:
        fail_reasons.append(f"hit_cap_{cap}")

    res = {
        "ast_valid": valid_ast,
        "symbols_preserved": symbols_preserved,
        "missing_symbols": missing_syms,
        "stub_free": stub_free,
        "src_cwe_hits": sorted(src_cwes),
        "out_cwe_hits": sorted(out_cwes),
        "fixed_cwes": fixed_cwes,
        "introduced_cwes": introduced_cwes,
        "cwe_free": cwe_free,
        "diff_lines": count_diff_lines(src_code, patched),
        "fail_reasons": fail_reasons,
        "strict_pass": len(fail_reasons) == 0,
    }
    res.update(wc_info)
    return res


def write_checkpoint(path: str, model_id: str, dataset_id: str, split: str, records: list[dict], finished: bool):
    n = max(1, len(records))
    wc_scored = [r for r in records if r.get("wc_enabled") and "wc_flagged" in r]
    summary = {
        "model_id": model_id,
        "dataset_id": dataset_id,
        "split": split,
        "samples_completed": len(records),
        "finished": finished,
        "pass1_strict_rate": round(100.0 * sum(bool(r.get("pass1_strict")) for r in records) / n, 2),
        "strict_pass_rate": round(100.0 * sum(bool(r.get("strict_pass")) for r in records) / n, 2),
        "ast_valid_rate": round(100.0 * sum(bool(r.get("ast_valid")) for r in records) / n, 2),
        "symbol_preserved_rate": round(100.0 * sum(bool(r.get("symbols_preserved")) for r in records) / n, 2),
        "cwe_free_rate": round(100.0 * sum(bool(r.get("cwe_free")) for r in records) / n, 2),
        "samples_with_fixed_cwes": sum(1 for r in records if r.get("fixed_cwes")),
        "samples_with_introduced_cwes": sum(1 for r in records if r.get("introduced_cwes")),
        "wc_clean_rate": round(100.0 * sum(not r.get("wc_flagged", True) for r in wc_scored) / len(wc_scored), 2) if wc_scored else None,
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
    parser.add_argument("--start-idx", type=int, default=15)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--repair-retry", action="store_true")
    parser.add_argument("--whitecircle", action="store_true")
    parser.add_argument("--wc-env-id", default=DEFAULT_WC_ENV_ID)
    parser.add_argument("--output-json", default="/tmp/qwen4_polished.json")
    args = parser.parse_args()

    wc_bundle = init_whitecircle(args.whitecircle)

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
        base_prompt = row.get("prompt") or row.get("instruction") or row.get("vulnerable_code") or str(row)
        src_code = extract_source_code(row)
        src_syms = get_top_level_symbols(src_code)
        src_cwes = set(find_cwe_hits(src_code))

        sym_constraint = (
            f"\n\nRequired top-level symbols to preserve verbatim: {', '.join(sorted(src_syms))}."
            if src_syms else ""
        )
        user_prompt = f"{base_prompt}{sym_constraint}"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        patched, gen_toks, dt = generate_patch(
            model, tok, messages, args.max_new_tokens, args.disable_thinking
        )
        ev = evaluate_candidate(
            patched, src_code, src_syms, src_cwes, wc_bundle,
            env_id=args.wc_env_id, session_id=f"qwen4-{args.split}-{idx}-p1",
            hit_cap=(gen_toks >= args.max_new_tokens), cap=args.max_new_tokens,
        )
        pass1_strict = ev["strict_pass"]
        retried = False

        if args.repair_retry and not ev["strict_pass"]:
            retried = True
            feedback_parts = [f"Previous patch failed checks: {', '.join(ev['fail_reasons'])}."]
            if ev["missing_symbols"]:
                feedback_parts.append(f"Restore missing top-level symbols: {', '.join(ev['missing_symbols'])}.")
            if ev["out_cwe_hits"]:
                feedback_parts.append(f"Eliminate remaining CWE patterns: {', '.join(ev['out_cwe_hits'])}.")
            if ev.get("wc_flagged_policies"):
                feedback_parts.append(f"Resolve flagged security/quality policies: {', '.join(ev['wc_flagged_policies'])}.")
            if ev["out_cwe_hits"] or ev.get("wc_flagged"):
                feedback_parts.append("Avoid eval/exec/os.system/shell=True and validate/sanitize user-supplied arguments or paths.")
            feedback_parts.append("Return the complete, valid Python file in a single ```python block.")

            repair_messages = messages + [
                {"role": "assistant", "content": f"```python\n{patched}\n```"},
                {"role": "user", "content": " ".join(feedback_parts)},
            ]
            patched2, gen_toks2, dt2 = generate_patch(
                model, tok, repair_messages, args.max_new_tokens, args.disable_thinking
            )
            gen_toks += gen_toks2
            dt += dt2
            ev = evaluate_candidate(
                patched2, src_code, src_syms, src_cwes, wc_bundle,
                env_id=args.wc_env_id, session_id=f"qwen4-{args.split}-{idx}-p2",
                hit_cap=(gen_toks2 >= args.max_new_tokens), cap=args.max_new_tokens,
            )

        rec = {
            "idx": idx,
            "pass1_strict": pass1_strict,
            "retried": retried,
            "latency_s": round(dt, 3),
            "gen_tokens": gen_toks,
            **ev,
        }
        records.append(rec)
        write_checkpoint(args.output_json, args.model_id, args.dataset_id, args.split, records, finished=False)
        miss_tag = f"({ev['missing_symbols']})" if ev["missing_symbols"] else ""
        print(
            f"[{step+1}/{len(rows)} idx={idx}] pass1={pass1_strict} final={ev['strict_pass']} "
            f"retried={retried} ast={ev['ast_valid']} syms={ev['symbols_preserved']}{miss_tag} "
            f"fixed={ev['fixed_cwes']} wc_flagged={ev.get('wc_flagged')} "
            f"diff={ev['diff_lines']}L reasons={ev['fail_reasons']} tokens={gen_toks} dt={dt:.2f}s",
            flush=True,
        )

    summary = write_checkpoint(args.output_json, args.model_id, args.dataset_id, args.split, records, finished=True)
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
