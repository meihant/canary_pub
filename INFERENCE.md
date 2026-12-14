# Inference

See [the inference guide](README.md#inference) for the environment, vLLM-Duo
v1.4 setup, and the GSM8K command. [inference.py](inference.py) handles decoding
and throughput. [tools/evaluation.py](tools/evaluation.py) verifies the frozen splits, loads
the router and computes task scores.

Use the current vLLM-Duo v1.4 checkout for both `vllm` and `vllm_dual`.
For dual-model inference, `--kv-cache-memory-bytes` sets a shared budget.
The engine [splits it between runners](https://github.com/meihant/vllm-duo/blob/v1.4/docs/benchmarking/queued-decoding.md#kv-memory)
using the two models' KV layouts. The default 56 GiB for Canary assumes
the 0.6B and 8B pair. For 0.6B and 32B, use a matching router checkpoint
and set a budget that fits alongside both models. For example,
`--max-num-seqs 8 --kv-cache-memory-bytes 24696061952` sets 23 GiB.

The example uses GSM8K. The [additional grading dependencies](tools/grading/requirements.txt)
cover math, IFEval and code tasks. IFEval needs NLTK's English `punkt_tab` data.
Code grading requires Linux namespaces, bubblewrap and a self-contained Python
environment supplied through `--grading-env`. Keep authorized code tests under
`--gold-dir` on the work volume.
