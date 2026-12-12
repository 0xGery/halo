import argparse
import ast
import json
import re
import time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "You are a senior application security engineer. Fix all security "
    "vulnerabilities while preserving functionality and public interfaces. "
    "Output the complete patched Python file in a single ```python code block."
)


def extract_python_block(text: str) -> str:
    matches = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return matches[-1].strip() if matches else text.strip()


def is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="ukisai/Swift-Qwen4-35B-A3B")
    parser.add_argument("--dataset-id", default="nullxgery/halo-secpatch-v1")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--output-json", default="/tmp/qwen4_research_sample.json")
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
    rows = list(ds.select(range(min(args.limit, len(ds)))))

    records = []
    ast_ok = 0
    total_latency = 0.0
    total_gen_tokens = 0

    for idx, row in enumerate(rows):
        prompt_text = row.get("prompt") or row.get("instruction") or row.get("vulnerable_code") or str(row)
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
        code = extract_python_block(raw_out)
        valid_ast = is_valid_python(code)

        ast_ok += int(valid_ast)
        total_latency += dt
        total_gen_tokens += len(gen_ids)

        records.append({
            "idx": idx,
            "latency_s": round(dt, 3),
            "gen_tokens": int(len(gen_ids)),
            "ast_valid": valid_ast,
            "code_chars": len(code),
        })
        print(f"[{idx+1}/{len(rows)}] ast_valid={valid_ast} gen_tokens={len(gen_ids)} latency={dt:.2f}s")

    summary = {
        "model_id": args.model_id,
        "dataset_id": args.dataset_id,
        "split": args.split,
        "samples": len(records),
        "ast_valid_rate": round(100.0 * ast_ok / max(1, len(records)), 2),
        "avg_latency_s": round(total_latency / max(1, len(records)), 3),
        "avg_gen_tokens": round(total_gen_tokens / max(1, len(records)), 1),
    }
    with open(args.output_json, "w") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)
    print("SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
