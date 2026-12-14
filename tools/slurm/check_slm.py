"""Four-GPU SLM-only gate; requires neither a teacher nor validation generation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from train import train
from tools.canary.release_io import atomic_json,object_sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--work',type=Path,required=True)
    a=p.parse_args();a.work.mkdir()
    config=json.loads(a.config.read_text())
    for key in ('benchmark_release_sha256','development_counts'):config.pop(key,None)
    config.update(extraction_shards=4,llm='/unavailable/teacher/must/not/be/read',slm_feature_cache=str(a.work.parent.parent/'slm_feature_cache'))
    atomic_json(a.work/'config.json',config)
    rows=[dict(id=str(i),group_id=object_sha(['slm-smoke',i]),domain='math',source_key=key,
               messages=[dict(role='user',content=f'Compute {i}+1.'),dict(role='assistant',content=('Let us add. '*256 if i==3 else '')+str(i+1))])
          for i,key in enumerate(('stratos','nvidia','mixture','stratos'))]
    corpus=a.work/'corpus.jsonl';corpus.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    manifest=a.work/'manifest.json';atomic_json(manifest,dict(train_sha256=train.sha256(corpus),source_keys=['stratos','nvidia','mixture'],sources=['synthetic SLM-only gate'],test_decontamination='synthetic fixtures'))
    study=a.work/'study'
    train.prepare(SimpleNamespace(study=study,config=a.work/'config.json',slm=None,llm=None,corpus=corpus,development=None,corpus_manifest=manifest,train_only=True))
    # The early train-only encoding must be byte-identical to normal pair preparation.
    reference_config=dict(config,llm=config['slm'],expected_development_records=1)
    atomic_json(a.work/'reference_config.json',reference_config)
    development=a.work/'development.jsonl';development.write_text(json.dumps(dict(rows[0],id='validation',group_id='validation'))+'\n')
    reference=a.work/'reference'
    train.prepare(SimpleNamespace(study=reference,config=a.work/'reference_config.json',slm=None,llm=None,corpus=corpus,development=development,corpus_manifest=manifest))
    for path in (study/'input').glob('extract-train-*.jsonl'):
        if train.sha256(path)!=train.sha256(reference/'input'/path.name):raise ValueError('Early SLM training prefixes differ')
    subprocess.run([sys.executable,'-P','-u',str(Path(__file__).parent/'feature_pool.py'),'--study',str(study),'--mode','slm','--workers','4'],check=True)
    plan=train.verify(study)
    if set(plan['model_pins'])!={'slm'}:raise ValueError('SLM-only gate loaded a teacher')
    atomic_json(a.work/'passed.json',dict(status='passed',commit=plan['code_commit'],workers=4,teacher_loaded=False,states=sum(json.loads(p.read_text())['states'] for p in (study/'slm_extraction').glob('*.json'))))


if __name__=='__main__':main()
