# Random and deterministic entropy baselines

Both entry points use the same decoder, task configuration, ordered shards,
generation records, graders, and reports as `archive/hf_eval/evaluate.py`. Supply the
same normalized inputs and prompts, with a separate run directory per policy.
No benchmark data or historical evaluation results are distributed here.

Random routing uses probability 0.15 for selecting the large model. Each
question has its own random generator seeded from SHA256 of `42:<question-id>`.
Changing completion order therefore does not change its random-action stream.

```bash
python baseline/random.py prepare --task gsm8k \
  --input-jsonl /path/to/gsm8k-test.jsonl --study "$CANARY_WORK/gsm-random"
python baseline/random.py generate --task gsm8k --study "$CANARY_WORK/gsm-random"
python baseline/random.py grade --task gsm8k --study "$CANARY_WORK/gsm-random"
python baseline/random.py report --task gsm8k --study "$CANARY_WORK/gsm-random"
```

Entropy routing computes Shannon entropy over the full raw small-model logits
in FP32. It selects the large model exactly when entropy is at least the fixed
threshold. There is no stochastic entropy sampling and no agreement check.
Calibrate on your own disjoint calibration set before test generation:

```bash
python baseline/entropy.py prepare --task gsm8k \
  --input-jsonl /path/to/gsm8k-test.jsonl \
  --calibration-jsonl /path/to/gsm8k-calibration.jsonl \
  --study "$CANARY_WORK/gsm-entropy"
python baseline/entropy.py calibrate --task gsm8k --study "$CANARY_WORK/gsm-entropy"
python baseline/entropy.py generate --task gsm8k --study "$CANARY_WORK/gsm-entropy"
python baseline/entropy.py grade --task gsm8k --study "$CANARY_WORK/gsm-entropy"
python baseline/entropy.py report --task gsm8k --study "$CANARY_WORK/gsm-entropy"
```

Both commands accept `--small`, `--large`, `--index`, `--gold-dir`,
`--grading-env`, and `--harmbench-judge` as described in `archive/hf_eval/README.md`.
Model directories may instead be set through `CANARY_SMALL_MODEL` and
`CANARY_LARGE_MODEL`. Neither baseline requires router checkpoint weights.
