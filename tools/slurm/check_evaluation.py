"""Bounded preflight with a synthetic smoke-trained head; not full test results."""
import json,os,shutil,subprocess,sys,hashlib
from pathlib import Path
import argparse
p=argparse.ArgumentParser(description='Preflight public test preparation, GPU routing and isolated code grading')
p.add_argument('--root',type=Path,required=True);p.add_argument('--pair',required=True)
a=p.parse_args();root=a.root;pair=a.pair
runtime=json.loads((root/'runtime.json').read_text());source=Path(runtime['code']);work=root/pair
base=work/'eval_preflight';base.mkdir(exist_ok=True);code=base/'code';code.mkdir(exist_ok=True)
for rel in ['archive/hf_eval','tools/grading/third_party','train/configs']:
 if not (code/rel).exists():shutil.copytree(source/rel,code/rel)
(code/'checkpoints').mkdir(exist_ok=True)
config=json.loads((work/'model_config.json').read_text());done=json.loads((work/'gpu_smoke/search_study/final_training_complete.json').read_text())
checkpoint=Path(done['deployment_checkpoint']);sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
registry=json.loads((source/'checkpoints/routers.json').read_text());entry=dict(next(r for r in registry['routers'] if r['name']=='native_three_margin'));entry.update(name='diagnostic_margin',file='diagnostic.pt',sha256=sha);registry['routers'].append(entry)
(code/'checkpoints/routers.json').write_text(json.dumps(registry))
p=code/'archive/hf_eval/configs/router_thresholds.json';value=json.loads(p.read_text());value['reference_thresholds']['diagnostic_margin']={k:None for k in value['reference_thresholds']['native_three_margin']};p.write_text(json.dumps(value))
env=dict(os.environ,CANARY_WORK=str(base/'cache'))
for task in ['gsm8k','livecodebench','bbh','mmlu_pro']:
 study=base/task
 common=['--task',task,'--study',str(study),'--router','diagnostic_margin','--small',config['slm'],'--large',config['llm'],'--checkpoint',str(checkpoint),'--benchmark-root',runtime['benchmark_root']]
 subprocess.run([sys.executable,'-P','-u',str(code/'archive/hf_eval/evaluate.py'),'prepare',*common,'--threshold','0.2'],env=env,check=True)
 if task=='gsm8k':subprocess.run([sys.executable,'-P','-u',str(code/'archive/hf_eval/evaluate.py'),'smoke',*common],env=env,check=True)
# Test the same isolated environment/imports before scheduling any full code test.
grading=base/'grading_env'
subprocess.run([sys.executable,'-m','venv','--copies','--without-pip','--system-site-packages',str(grading)],check=True)
sandbox=['bwrap','--unshare-all','--die-with-parent','--new-session','--clearenv']
for path in ('/usr','/lib','/lib64'):
 if Path(path).exists():sandbox+=['--ro-bind',path,path]
sandbox+=['--symlink','usr/bin','/bin','--proc','/proc','--dev','/dev','--tmpfs','/tmp','--ro-bind',str(grading),'/env','--chdir','/tmp','/env/bin/python','-I','-B','-c','import numpy,psutil,tqdm,os,socket; assert not any(os.path.exists(p) for p in ("/cluster","/home","/root")); s=socket.socket(); s.settimeout(0.1); assert s.connect_ex(("1.1.1.1",443)) != 0; print("grading sandbox passed")']
subprocess.run(sandbox,check=True)
(base/'PASSED.json').write_text(json.dumps(dict(status='passed',commit=runtime['commit'],checkpoint_sha256=sha,test_threshold=0.2,tasks=['gsm8k','livecodebench','bbh','mmlu_pro'],gpu_smoke='gsm8k, five policies, 64-token cap',full_test_run=False,grading_sandbox=True),indent=2)+'\n')
