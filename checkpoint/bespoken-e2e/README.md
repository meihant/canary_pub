# bespoken-e2e checkpoint

The Bespoke router fine-tuned on all 60 end-to-end annotated questions and all
84,513 disagreement states. The SLM and parent normalization remain frozen.
The fixed epoch-5 checkpoint is published without test-based model selection.

```python
from router import load
head, metadata = load("head.pt", device="cpu")
# x: [batch, 2148], concatenated hidden(1024), raw top100 logits,
# and Qwen3-0.6B input embedding of the raw SLM candidate(1024).
logits = head(x)
use_llm = logits >= 0
```

This is the router head, including its configuration and normalization statistics;
the unchanged Qwen3-0.6B base model is loaded separately. Training data is under
`sft_data/bespoken-e2e-60`. No optimizer states or evaluation predictions are included.
