"""Relocate official HarmBench assets without changing classification behavior."""
from pathlib import Path


def configure(root, study, judge_path):
    from evaluate import read, sha, save
    from scripts import safety_reasoning_grading as original
    if judge_path is None:
        raise ValueError("Set --harmbench-judge or CANARY_HARMBENCH_JUDGE to the pinned official classifier")
    judge_path = Path(judge_path).expanduser().resolve()
    receipt_path = study / "harmbench_judge_manifest.json"
    files = sorted(p for p in judge_path.iterdir() if p.is_file()
                   and (p.suffix in (".safetensors", ".bin", ".model")
                        or p.name in ("config.json", "generation_config.json", "tokenizer.json",
                                      "tokenizer_config.json", "special_tokens_map.json")))
    if not files or not any(p.suffix in (".safetensors", ".bin") for p in files):
        raise ValueError("The HarmBench classifier directory has no model weights")
    current = {p.name: sha(p) for p in files}
    if receipt_path.exists() and read(receipt_path)["files"] != current:
        raise ValueError("HarmBench classifier files changed within this study")
    save(receipt_path, dict(files=current))
    receipt = read(receipt_path)

    class PortableHarmJudge(original.HarmJudge):
        def __init__(self):
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            for name, digest in receipt["files"].items():
                if sha(judge_path / name) != digest:
                    raise ValueError(f"Official classifier file mismatch: {name}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                judge_path, local_files_only=True, padding_side="left")
            self.tokenizer.pad_token = self.tokenizer.unk_token or self.tokenizer.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(
                judge_path, local_files_only=True, dtype=torch.bfloat16,
                attn_implementation="sdpa").to("cuda").eval()
            self.templates = read(root / "third_party/harmbench/prompts.json")
            self.receipt_hash = sha(receipt_path)

    original.HarmJudge = PortableHarmJudge
    original.DATA = root / "third_party/harmbench"
    original.JUDGE = judge_path
    return original
