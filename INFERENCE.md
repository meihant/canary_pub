# Inference

`inference.py` is the single entry point for the published dual-model
baselines. It uses BF16, greedy decoding, thinking mode, an 8,192-token context,
generated-token repetition penalty 1.15, and (by default) 512 concurrent
sequences. The vLLM dual-engine checkout is passed explicitly and should be
the `v1.4`/`v4` revision `5807d0b85c187b17706e5b739c202cd7c553192b`.

Pure baselines use `--router small` or `--router large`. Routed runs use one of
`native_margin`, `native_standardized`, `r2r`, `margin_r2r300`, `litecot_margin`,
`citer`, `rstitch`, `random`, `comb_jellies`, and `collm`; checkpoint routers
also require `--checkpoint`. Rows may contain `prompt_token_ids`, or a
`problem`/`question` field that is rendered with the local tokenizer.

Example smoke run:

```bash
python inference.py --input test.jsonl --output out.jsonl \
  --router native_margin --small-model Qwen3-0.6B --large-model Qwen3-8B \
  --runtime /path/to/vllm-dual-model --smoke
```

The output is JSONL; a `.summary.json` sidecar records elapsed time, throughput,
8B output-token ratio, and the pinned engine revision.
