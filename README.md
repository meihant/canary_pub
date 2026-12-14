# Canary

Canary aims to **speed up LLM inference** while preserving answer quality.
A small model proposes each token. A lightweight router calls the large model
when it expects the large model to make a better choice.

The bundled [router](checkpoints/native_three_margin.pt) pairs Qwen3-0.6B
with Qwen3-8B on one NVIDIA GPU. Both language models stay frozen.

## Inference

Follow the [vLLM-Duo v1.4 setup](https://github.com/meihant/vllm-duo/tree/v1.4#conda-setup)
for Python 3.12, vLLM 0.11.2 and Transformers 4.57.6. Keep that environment
active. Run from the Canary repository root with `--runtime` pointing to the
local v1.4 checkout.

```bash
export DUO=/path/to/vllm-duo
export CANARY_WORK=/path/to/models-and-data
python inference.py --runtime "$DUO" --router canary \
  --small-model "$CANARY_WORK/models/Qwen3-0.6B" \
  --large-model "$CANARY_WORK/models/Qwen3-8B" \
  --benchmark-root "$CANARY_WORK/benchmarks/balanced20_v1/development" \
  --dataset gsm8k --output "$CANARY_WORK/outputs/canary-gsm8k.jsonl"
```

To measure speedup, rerun with `--router llm` and a different output file.
Compare elapsed time and accuracy on the same questions.

[Evaluation](INFERENCE.md) · [Training](train/train.py) · [Benchmarks](train/configs/benchmark_default.json) · [Attribution](NOTICE.md)
