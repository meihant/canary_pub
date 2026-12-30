# Inference baselines

Use the [Canary inference environment](../README.md#inference) and run from
the repository root. For example, evaluate the pure large model with

```bash
bash run.sh baseline/inference.py --runtime "$CANARY_WORK/vllm-duo" --router llm --incremental-penalty \
  --small-model "$CANARY_WORK/models/Qwen3-0.6B" \
  --large-model "$CANARY_WORK/models/Qwen3-8B" \
  --benchmark-root "$CANARY_WORK/benchmarks/balanced20_v1/development" \
  --dataset gsm8k --output "$CANARY_WORK/outputs/llm-gsm8k.jsonl"
```

Give each run its own output file. Use the same generation settings, batch
size and total KV budget for comparisons. The pure models have no private
queue. The [v1.4 router guide](https://github.com/meihant/vllm-duo/blob/v1.4/docs/supported_routers.md)
lists the checkpoint and source requirements.

| `--router` | Model or policy | Meaning of `--threshold` |
|---|---|---|
| `slm`, `llm` | Pure small or large model | Unused |
| `canary` | Canary adapter in `tools/vllm_duo`, use a pair-specific checkpoint | Large-model probability at or above the threshold |
| `eagle3`, `suffix` | Large model with `--draft-tokens`. EAGLE-3 also needs `--draft-model` | Unused |
| `force_slm`, `force_llm` | Keep both runners loaded and route every token to one model | Unused |
| `r2r` | R2R classifier, requires `--checkpoint` | Classifier score at or above the threshold |
| `comb_jellies` | Span policy, requires `--checkpoint` and `--router-source` | Large-model probability at span boundaries |
| `citer` | CITER confidence head, requires `--checkpoint` | Confidence below the threshold |
| `rstitch` | R-Stitch | Normalized entropy above the threshold defers to the large model. A confident large-model token returns the next step to the small model. |
| `random` | Random, starts on the small model | Probability of choosing the large model for the next token, seeded by request and step |
| `collm` | Co-LLM, pass its trained weights as `--small-model` | Defer probability above the threshold |
| `entropy` | Small-model entropy only | Normalized entropy `H / log(\|V\|)` at or above the threshold |

See [the sweep guide](../SWEEP.md) for the exact pair matrix. Queued routers
default to all five optimizations, a 256-position flush and four wait rounds.
The summary records the policy and settings.
The published CITER and Co-LLM assets were prepared for a 32B assistant.
Using them with 8B is a transfer evaluation. See the [asset registry](../checkpoints/baselines.json).

## Archived Hugging Face evaluation


Both entry points use the same decoder, task configuration, ordered shards,
generation records, graders, and reports as `archive/hf_eval/evaluate.py`. Supply the
same normalized inputs and prompts, with a separate run directory per policy.
No benchmark data or historical evaluation results are distributed here.

Random routing uses probability 0.15 for selecting the large model. Each
question has its own random generator seeded from SHA256 of `42:<question-id>`.
Changing completion order therefore does not change its random-action stream.

```bash
python baseline/random.py prepare --task gsm8k \
  --input-jsonl /path/to/gsm8k-test.jsonl --study "$CANARY_WORK/gsm-random"
python baseline/random.py generate --task gsm8k --study "$CANARY_WORK/gsm-random"
python baseline/random.py grade --task gsm8k --study "$CANARY_WORK/gsm-random"
python baseline/random.py report --task gsm8k --study "$CANARY_WORK/gsm-random"
```

Entropy routing computes Shannon entropy over the full raw small-model logits
in FP32. It selects the large model exactly when entropy is at least the fixed
threshold. There is no stochastic entropy sampling and no agreement check.
Calibrate on your own disjoint calibration set before test generation:

```bash
python baseline/entropy.py prepare --task gsm8k \
  --input-jsonl /path/to/gsm8k-test.jsonl \
  --calibration-jsonl /path/to/gsm8k-calibration.jsonl \
  --study "$CANARY_WORK/gsm-entropy"
python baseline/entropy.py calibrate --task gsm8k --study "$CANARY_WORK/gsm-entropy"
python baseline/entropy.py generate --task gsm8k --study "$CANARY_WORK/gsm-entropy"
python baseline/entropy.py grade --task gsm8k --study "$CANARY_WORK/gsm-entropy"
python baseline/entropy.py report --task gsm8k --study "$CANARY_WORK/gsm-entropy"
```

Both commands accept `--small`, `--large`, `--index`, `--gold-dir`,
`--grading-env`, and `--harmbench-judge` as described in `archive/hf_eval/README.md`.
Model directories may instead be set through `CANARY_SMALL_MODEL` and
`CANARY_LARGE_MODEL`. Neither baseline requires router checkpoint weights.
