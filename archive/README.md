# Archived workflows

[Native Margin Three](../train/) is the active training recipe. Keep prepared
studies on the code revision recorded in their plan. Their input and source
hashes are checked on resume.

| Recipe | Location |
| --- | --- |
| Stratos binary disagreement, including the original optional entropy feature head | [stratos_binary](stratos_binary/) |
| Dolci and SmolTalk preparation, extraction and streaming disagreement training | [router_variants/scripts](router_variants/scripts/) |
| Hidden-state disagreement and entropy study | [entropy_disagreement_study.py](router_variants/scripts/entropy_disagreement_study.py) |

[SFT](sft/) preserves the original annotation and intervention workflows.
Relative commands beginning with `sft/` in those historical instructions assume
`archive/` as the working directory.

[Hugging Face evaluation](hf_eval/) contains the legacy decoder and frozen
scoring snapshots. Current vLLM inference uses [tools/evaluation.py](../tools/evaluation.py)
and [shared grading tools](../tools/grading/).

The two evaluation snapshots previously held identical copies of the archived
study scripts. To inspect a historical workflow, combine one evaluation snapshot
with the archived scripts in a separate work directory. Run from the repository
root with `CANARY_WORK` set.

```bash
snapshot=$(mktemp -d "$CANARY_WORK/router-archive.XXXXXX")
cp -R archive/hf_eval/code/all_states/. "$snapshot/"
cp archive/hf_eval/portable_paths.py "$snapshot/"
cp archive/router_variants/scripts/*.py "$snapshot/scripts/"
PYTHONPATH="$snapshot" python -m scripts.train_r2r_streaming --help
```

For the normalization snapshot use `archive/hf_eval/code/normalization` in the first
copy command. Historical studies also require their original data and plans.
The Stratos guide uses the original directory name `train/` for its own
[archived directory](stratos_binary/). The evaluator continues to load legacy
checkpoints from [the registry](../checkpoints/routers.json).
