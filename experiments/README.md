# Next-token disagreement

Pass the complete test JSONL files from [`baseline/inference.py --router llm`](../baseline/README.md) with their adjacent `.summary.json` files. Include every shard of each task.

```bash
bash run.sh -m experiments.disagreement "$CANARY_WORK"/outputs/llm-{gsm8k,humanevalplus,gpqa,bbh}.jsonl
```

Only Qwen3-0.6B runs on the GPU. At each step it sees the prompt and preceding Qwen3-8B or Qwen3-32B tokens. The CSV reports the percentage of response positions where its greedy prediction differs from the recorded LLM token, including thinking and emitted stop tokens. The main columns use the 1.15 repetition penalty on previous response tokens only. Pass one LLM per run. `raw_disagreement_pct` removes it from the small model only.
