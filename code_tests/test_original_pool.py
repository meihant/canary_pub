"""Check staged Slurm submissions and publication using only a local Git remote."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools.slurm import original_pool as pool
from tools.slurm import cluster


class OriginalPoolTests(unittest.TestCase):
    def test_search_and_release_dependencies(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root/'run'
            pair = 'qwen3_06b_8b'
            work = root/pair
            study = work/'study'
            for folder in (run,study,work/'gpu_smoke'):
                folder.mkdir(parents=True)
            pool.write(run/'SOURCE_LOCK.json',dict(commit='new'))
            pool.write(root/'runtime.json',dict(active_pairs=[pair],commit='trainer'))
            pool.write(work/'scheduled.json',dict(teacher='1'))
            pool.write(work/'capacity_passed.json',dict(commit='trainer'))
            pool.write(work/'gpu_smoke/passed.json',dict(code_commit='trainer'))
            pool.write(study/'plan.json',dict(learning_rates=[1e-5,3e-5,1e-4]))
            with patch.object(pool,'verify_queue'),patch.object(pool.subprocess,'check_output',
                    side_effect=['10','11','12','13']):
                pool.schedule(root,pair,run)
            jobs = pool.read(run/pair/'chain.json')['jobs']
            self.assertEqual([job['gpus'] for job in jobs.values()],[4,1,1,0])
            self.assertEqual(list(jobs),['teacher','normalize','trial','publish'])
            self.assertIn('--hold',jobs['teacher']['command'])
            self.assertIn('--signal=B:USR1@300',jobs['teacher']['command'])
            self.assertIn('--time=30:00:00',jobs['teacher']['command'])
            self.assertIn('--array=0-2%3',jobs['trial']['command'])
            for stage,job in zip(list(jobs.values())[1:],range(10,13)):
                self.assertIn('--dependency=afterok:'+str(job),stage['command'])

    def test_reject_invalid_search(self):
        with tempfile.TemporaryDirectory() as temp:
            study = Path(temp)
            plan = dict(learning_rates=[3e-5],training_epochs=[1],contract={})
            (study/'training').mkdir()
            path = study/'artifacts/checkpoints/lr-3e-05/step-00010.pt'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'head')
            pool.write(study/'training/schedule-lr-3e-05.json',dict(checkpoints=[dict(epoch=1,step=10)]))
            row = dict(learning_rate=3e-5,epoch=1,step=10,contract={},checkpoint=str(path),
                       checkpoint_sha256=pool.digest(path),validation_states=20,
                       validation=dict(soft_bce=0.25),selection_score=-0.25)
            trial = study/'training/lr-3e-05.json'
            pool.write(trial,dict(status='complete',candidates=[row]))
            self.assertEqual(pool.checked_grid(study,plan),[row])
            for rows in ([],[row,row],[dict(row,selection_score=0.25)],
                         [dict(row,validation=dict(soft_bce=float('nan')))],
                         [dict(row,checkpoint_sha256='wrong')],[dict(row,epoch=5)]):
                pool.write(trial,dict(status='complete',candidates=rows))
                with self.assertRaises(ValueError):
                    pool.checked_grid(study,plan)

    def test_publish_both_names_with_remote_hashes(self):
        def git(*args):
            return subprocess.check_output(['git',*map(str,args)],stderr=subprocess.PIPE)
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ,GIT_ALLOW_PROTOCOL='file'):
            root = Path(temp)
            seed = root/'seed'
            upstream = root/'local.git'
            git('init','-b','main',seed)
            for rel in ('checkpoints/routers.json','archive/hf_eval/configs/tasks.json',
                        'archive/hf_eval/configs/router_thresholds.json','RELEASE_MANIFEST.json'):
                (seed/rel).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(cluster.REPO/rel,seed/rel)
            git('-C',seed,'add','.')
            git('-C',seed,'-c','user.name=test','-c','user.email=test@example.org','commit','-m','seed')
            git('clone','--bare',seed,upstream)
            pool.write(root/'runtime.json',dict(commit='trainer'))
            for suffix in ('8B','32B'):
                pair = 'qwen3_06b_'+suffix.lower()
                work = root/pair
                study = work/'study'
                study.mkdir(parents=True)
                (work/'gpu_smoke').mkdir()
                git('clone',upstream,work/'publication_checkout')
                pool.write(work/'gpu_smoke/passed.json',dict(code_commit='trainer'))
                pool.write(work/'model_config.json',dict(benchmark_release_sha256='test'))
                pool.write(study/'plan.json',dict(hidden_dim=1024,top_k=100,projection_dim=256,
                           widths=[1024,512],contract=dict(feature_version='test')))
                head = study/'test.pt'
                head.write_bytes(suffix.encode())
                selected = dict(checkpoint_sha256=pool.digest(head))
                pool.write(study/'hyperparameter_search.json',dict(status='complete',selected=selected,
                           plan_sha256=pool.digest(study/'plan.json')))
                pool.write(work/'publication_ready.json',dict(sha256=pool.digest(head),commit='trainer',
                           mode='search_best',search_sha256=pool.digest(study/'hyperparameter_search.json')))
                pool.write(study/'training_complete.json',dict(status='complete',selected=selected,
                    deployment_checkpoint=str(head),deployment_checkpoint_sha256=pool.digest(head)))
                cluster.publish(root,pair)
                expected = 'checkpoints/native_margin_three_0.6_'+suffix+'.pt'
                self.assertEqual(pool.read(work/'published.json')['checkpoint'],expected)
                self.assertEqual(git('-C',upstream,'show','main:'+expected),head.read_bytes())
                receipt = json.loads(git('-C',upstream,'show','main:'+expected[:-3]+'.json'))
                self.assertIs(receipt['refit'],False)
                self.assertEqual(receipt['search']['selected'],selected)
                head.write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    cluster.publish(root,pair)
            registry = json.loads(git('-C',upstream,'show','main:checkpoints/routers.json'))
            thresholds = json.loads(git('-C',upstream,'show','main:archive/hf_eval/configs/router_thresholds.json'))
            for suffix in ('8B','32B'):
                name = 'native_margin_three_0.6_'+suffix
                self.assertEqual(sum(r['name']==name for r in registry['routers']),1)
                self.assertIn(name,thresholds['reference_thresholds'])
