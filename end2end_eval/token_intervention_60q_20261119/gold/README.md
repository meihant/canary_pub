# End-to-end token intervention gold: 60 questions

Twenty math, twenty code and twenty general-reasoning questions from the original
SLM-incorrect/LLM-correct Bespoke-Stratos pool. General reasoning is a curated
logic and constraint subset. It is not a representative benchmark of all domains.

Every raw top-1 disagreement on the original SLM trace is evaluated. Exactly one
token is replaced by Qwen3-8B; Qwen3-0.6B continues to EOS or 32,768 total tokens.
Decoding is greedy, thinking enabled, BF16, with repetition penalty 1.1 applied
only to generated tokens, including the saved generated prefix. The rollout
batch cap is 512, using vLLM, CUDA Graphs and prefix caching.

`questions-*.jsonl.gz` contains complete original responses and token IDs.
`outcomes-*.jsonl.gz` contains complete intervention responses, continuation token
IDs, token positions, top-five IDs and deterministic grades. The output token
sequence is original_slm.output_token_ids[:position] + [llm_token] +
continuation_token_ids. No top-k or semantic prefilter is used.

Useful gold = the full intervention response is correct under the same rule
grader, conditional on the verified original SLM error. Incorrect = not useful.
Outcomes are reported as correct, incorrect, or context_limit.
Only verified correct outcomes have binary useful_label=1; all other completed
outcomes have useful_label=0. Context exhaustion remains unknown rather than
incorrect; missing/unparseable code or answers count as incorrect.
Candidate execution failures and resource limits count as incorrect.
Code uses the original sandboxed tests; math/logic use established rule verifiers.
Passing supplied tests does not prove correctness on every possible input.

When the final response contains multiple boxed answers or Python code blocks,
select the last candidate in textual order before verification. No candidate is
selected because it passes tests or matches the reference. Reasoning before the
final closing think tag is excluded. Responses without extractable candidates
remain subject to the existing grader. Original grades are retained when the
selection changes; baseline SLM/LLM eligibility uses the same selection rule.
The user additionally designates scalar_parse_failed and
unclassified_nonzero_exit as incorrect. The original failure reason and prior
grade are retained. A boxed numeric arithmetic equality can be normalized to its
explicit numeric right-hand side and passed back to the original math verifier.
Original code and response content are never synthesized or corrected.

The comparison uses Qwen3.8-27B with question, previous three completed units and
the two current units. Code/equation lines serve as units when appropriate. It
does not receive future text, references or gold grades. Only Useful counts as
predicted positive; Not useful and Uncertain count as predicted negative.
Uncertain samples remain in the evaluation. The reporting policy overrides the
historical retention note in the unchanged generation prompt.
Top-k predicts positive when the SLM token is outside the LLM top-k.

This is a fixed-trace intervention experiment. Floating-point argmax can change
with batch/backend, so results are specific to the recorded inference protocol.
The reused scans retain their original batch/backend provenance.

Remaining rollouts were resumed through a shared queue of 32 adjacent positions per task. The maximum vLLM batch remains 512; request admission adapts to available KV capacity. Existing completed outputs are immutable and excluded from the queue. Scheduling provenance is recorded per resumed row and in dynamic_scheduling_manifest.json. Final validation checks complete coverage, unique request IDs, and unchanged original chunk hashes.
