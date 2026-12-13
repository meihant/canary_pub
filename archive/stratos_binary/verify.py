"""Check runtime tensors and portable training primitives on CPU."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'code'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path,
                        default=HERE.parent / 'checkpoints/stratos_standardized.pt')
    parser.add_argument('--normalization', type=Path,
                        default=HERE.parent / 'checkpoints/normalization.pt')
    args = parser.parse_args()
    import torch
    from comb_jellies.r2r_disagreement_head import load
    from comb_jellies.dolci_sampling import sample_positions
    from comb_jellies.disagreement_budget_metrics import summarize
    from scripts import train_r2r_streaming as trainer
    from scripts.overlap import CandidateOverlap
    torch.set_num_threads(2)
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    assert set(payload) == {'format', 'feature_version', 'config', 'state_dict', 'metadata'}
    assert payload['metadata'] == {}
    norm = torch.load(args.normalization, map_location='cpu', weights_only=True)
    assert set(norm) == {'mean', 'std'}
    model, metadata = load(args.checkpoint)
    assert metadata == {}
    assert torch.equal(model.mean, norm['mean']) and torch.equal(model.std, norm['std'])
    assert len(model.mean) == 2148 and torch.all(model.std > 0)
    assert all(torch.isfinite(value).all() for value in model.state_dict().values())
    with torch.inference_mode():
        scores = model(torch.zeros(4, 2148))
    assert scores.shape == (4,) and torch.isfinite(scores).all()
    assert sample_positions(list(range(1, 2000)), 'synthetic', 512, 42) == sample_positions(list(range(1, 2000)), 'synthetic', 512, 42)
    assert sample_positions([1, 2, 3], 'synthetic', 512, 42) == [1, 2, 3]
    matcher = CandidateOverlap([dict(id='synthetic', raw_problem='A synthetic question')])
    assert matcher.matches(' A SYNTHETIC question ') == {'synthetic'}
    assert matcher.matches('Different prompt') == set()
    plan = dict(training_epochs=[1, 3], shuffle_buffer_states=16,
                optimization_batch=4, feature_dim=2, seed=42)
    assert trainer.checkpoint_schedule(plan, 25) == {7: 1, 21: 3}
    assert trainer.epoch_boundary_resume(plan, 25, 7, 25) == 1
    original = trainer.load_record
    def synthetic_loader(study, config, row):
        values = torch.arange(row['start'], row['stop'], dtype=torch.float16)
        return dict(features=torch.stack([values, values], -1),
                    disagree=torch.zeros(len(values), dtype=torch.bool))
    trainer.load_record = synthetic_loader
    iterator = trainer.batches(Path('.'), plan, [dict(start=0, stop=8), dict(start=8, stop=25)])
    try:
        seen = []
        for _ in range(7):
            x, y, epoch = next(iterator)
            assert epoch == 0 and len(x) == len(y)
            seen.extend(x[:, 0].int().tolist())
        assert sorted(seen) == list(range(25))
    finally:
        iterator.close()
        trainer.load_record = original
    metric = summarize([2., -2., 1., -1.], [True, False, True, False], .5)
    assert metric['at_budget']['macro_f1'] == 1.
    print(json.dumps(dict(status='passed', checks=['runtime_tensor_schema', 'embedded_normalization',
          'finite_cpu_forward', 'deterministic_sampling', 'question_overlap',
          'epoch_schedule', 'complete_state_coverage', 'budget_metrics'])))


if __name__ == '__main__':
    main()
