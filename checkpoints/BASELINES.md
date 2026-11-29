# Additional routing baselines

`baselines.json` is separate from `routers.json`: these policies do not share the
native three-feature checkpoint loader. Do not load them as Native-Margin.

The registry mirrors the original Comb-Jellies and CITER checkpoints and the full
trained Co-LLM model in this repository's Release assets. Verify SHA256 before
loading; download/extract models, data and caches into your work directory.

| Baseline | Required artifact | Threshold meaning |
|---|---|---|
| Comb-Jellies step150 | Router checkpoint and original matched policy source | Native model argmax at 0.5; other thresholds act on P(LLM) only at span boundaries |
| CITER | Confidence head, stock Qwen3-0.6B | Send to LLM when confidence is below threshold |
| Co-LLM | Full trained 0.6B model archive | Defer probability above threshold; constant schedule |
| R-Stitch | No checkpoint | Normalized entropy; SLM deferral and LLM return rules |
| Random | No checkpoint | Absolute next-model probability; not a score threshold |

CITER's checkpoint is trained for a 32B pair. The Co-LLM release is distributed
with a 32B assistant configuration. Pairing either with Qwen3-8B is a transfer
experiment. Co-LLM changes the SLM weights and requires a separate SLM-only
baseline; it is not a plug-in router for the stock SLM. Its additional `<|defer|>`
token (151669) is a control feature, excluded from sampled text in this V4 adapter.

Mirror provenance is not an evaluation result. V4 integration/quality checks are
tracked by the evaluation jobs; no new accuracy or speed claim is made here.
The existing V4 skill is unchanged and covers the five previously evaluated
native/R2R checkpoints, not these new adapters.
