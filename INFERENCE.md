# Inference

See [the inference guide](README.md#inference) for the environment, vLLM-Duo
v1.4 setup, and the GSM8K command. [inference.py](inference.py) handles decoding
and throughput. [tools/evaluation.py](tools/evaluation.py) verifies the frozen splits, loads
the router and computes task scores.

The example uses GSM8K. The [additional grading dependencies](tools/grading/requirements.txt)
cover math, IFEval and code tasks. IFEval needs NLTK's English `punkt_tab` data.
Code grading requires Linux namespaces, bubblewrap and a self-contained Python
environment supplied through `--grading-env`. Keep authorized code tests under
`--gold-dir` on the work volume.
