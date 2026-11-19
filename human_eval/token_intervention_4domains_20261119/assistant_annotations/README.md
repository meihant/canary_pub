# Assistant annotations of 400 one-token interventions

These are provisional English annotations written by the Codex assistant, not independent human ground truth. Each row was reviewed using the question, prior context, and the actual SLM-only and one-LLM-token sentence continuations. Short reasons are in **Notes**. The original blank review files remain in the parent directory.

## Label meaning

- **Yes**: the SLM-only local step makes an identifiable substantive error, and the intervention replaces it with a correct completed local statement. Removing a specific false qualifier counts when a substantive correct statement remains.
- **No**: no completed repair is established. This includes wording and formatting changes, two correct alternatives, mere plans or questions, a worse intervention, and two still-incorrect alternatives. A partial numerical fix does not count if the corresponding solution claim remains false.
- **Uncertain**: ambiguous original wording or unresolved scope prevents a confident judgment of whether an actual error was repaired.

For example, correcting four versus three candidates is labeled No when the nonzero candidates still fail the original equations. Merely saying Wait is also No. Correctly concluding that the real solution of k(k^2+1)=0 is k=0 is Yes. These labels do not establish that the final answer changes from incorrect to correct. No full-answer intervention rollout was performed for this review.

## Counts

| Domain | Yes | No | Uncertain |
|---|---:|---:|---:|
| Math | 3 | 97 | 0 |
| Code | 0 | 91 | 9 |
| Science QA | 13 | 75 | 12 |
| General reasoning | 0 | 100 | 0 |
| Total | 16 | 363 | 21 |

## Top-3 and top-5 filtering

A filter predicts useful, and keeps a point, when the original SLM token is **outside** the LLM top-k. It discards the point when that token is inside the top-k. The saved processed logprobs and ordering are used; no new inference or rank approximation is introduced. Labels were saved and hashed before computing these metrics.

Primary metrics exclude all 21 Uncertain rows, leaving 379 evaluated rows. Kept counts below include uncertain rows; precision uses only the retained rows with definite labels.

| Filter | Kept out of 400 | TP | FP | FN | TN | Precision | Recall | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Top-3 | 132 | 9 | 115 | 7 | 248 | 7.26% | 56.25% | 67.81% |
| Top-5 | 66 | 4 | 57 | 12 | 306 | 6.56% | 25.00% | 81.79% |

- Precision = useful retained / all definitely labeled retained.
- Recall = useful retained / all definitely useful.
- Accuracy = (useful retained + not-useful discarded) / 379.
- Top-3 keeps 8 uncertain points; Top-5 keeps 5. Exact confusion counts, per-domain results, and bounds over all possible uncertain-label assignments are in `metrics.json`.
- An always-No classifier has 95.78% accuracy on the definite labels. Accuracy alone is therefore misleading for finding useful interventions.
- Top-3 retains 9 of 16 useful points; Top-5 retains 4. All three useful math points have original SLM ranks 3, 4, or 5 and are discarded by Top-5.

## Interpretation and scope

The 400 rows come from only four selected questions and their first 100 disagreements. Many neighboring points concern the same underlying error. These point-level results are not a population estimate for the 2,000-question workload, and 16 positive points are not 16 independent error types. The prior 60-question cost estimates use a different sample and should not be confused with this review set. Science QA is a domain label, not the ScienceQA benchmark. No independent human adjudication or second reviewer has been used.

The code rows mostly concern early problem restatement and tentative methods. Ambiguous phrases such as volume of the plate are not forced into positive labels merely because an intervention adds reachable. The science review distinguishes effects at a finite substrate concentration from changes in the limiting rate; ambiguous maximum capacity wording is marked Uncertain when that distinction changes the judgment.

## Verification references

For the math positive examples, substituting x=y=z=w=k into the original equations gives k=2k+k^3, hence k(k^2+1)=0. Thus k=0 is the only real equal-variable solution. The earlier candidates +/-sqrt(1/3) fail the original equations.

For the science examples, the [IUBMB enzyme-kinetics recommendations, sections 4.2 and 6.4](https://iubmb.qmul.ac.uk/kinetics/ek4t6.html) distinguish Km, the substrate concentration at half the limiting rate, from Vmax, the limiting rate. Their treatment of competitive inhibition distinguishes inhibition at finite substrate from the unchanged limiting rate. These definitions support the Km/Vmax corrections and the cautious handling of the ambiguous inhibitor claims.

## Files

- `review.xlsx`: four annotated domain tabs, with editable labels and Notes.
- `math.csv`, `code.csv`, `science_qa.csv`, `general_reasoning.csv`: 100 annotated rows each.
- `all_domains.csv`, `all_domains.jsonl`: all 400 annotated rows.
- `useful_examples.csv`: the 16 Yes rows for quick inspection.
- `uncertain_examples.csv`: the 21 rows needing human adjudication.
- `filter_comparison.csv`: per-point labels, saved ranks, keep/discard decisions, and confusion categories.
- `filter_decisions.jsonl`: exact saved top-5 token IDs and logprobs alongside labels.
- `metrics.json`: aggregate and per-domain metrics, uncertainty bounds, provenance, and limitations.
- `manifest.json`: hashes and file sizes.

All source question, context, token, and continuation columns are preserved exactly. Only the two requested annotation columns are filled in the review sheets.
