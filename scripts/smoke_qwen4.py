import argparse
import sys
from transformers import AutoConfig, AutoTokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="ukisai/Swift-Qwen4-35B-A3B")
    parser.add_argument("--load-weights", action="store_true")
    args = parser.parse_args()

    print(f"Checking config & tokenizer for {args.model_id}...")
    cfg = AutoConfig.from_pretrained(args.model_id, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    print("Model type:", getattr(cfg, "model_type", "unknown"))
    print("Architectures:", getattr(cfg, "architectures", None))
    print("Tokenizer loaded:", type(tok).__name__)

    if not args.load_weights:
        print("Config + tokenizer check passed (pass --load-weights on a GPU machine to test model load).")
        return

    import torch
    from transformers import AutoModelForCausalLM

    print("Loading model weights in bfloat16 with device_map='auto'...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    prompt = "def fix_me(x):\n    return x\n"
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
    print("Sample output:", tok.decode(out[0], skip_special_tokens=True))

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"SMOKE_CHECK_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
