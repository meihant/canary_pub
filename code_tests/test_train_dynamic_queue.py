"""Regression guards for dynamic claims and the four-plus-two-plus-two GPU budget."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from tools.canary.dynamic_queue import claim,complete

REPO=Path(__file__).resolve().parents[1]
HERE=REPO/'tools/slurm'
spec=importlib.util.spec_from_file_location('nm_cluster',HERE/'cluster.py')
cluster=importlib.util.module_from_spec(spec);spec.loader.exec_module(cluster)


class QueueTests(unittest.TestCase):
    def test_safe_path_entrypoint_imports(self):
        for name in ('feature_pool.py','launch.py','evaluate.py','check_evaluation.py'):
            proc=subprocess.run([sys.executable,'-P',str(HERE/name),'--help'],capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)

    def test_live_claim_exclusion_and_failure_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            task=dict(shard=1,source_sha256='a')
            with claim(tmp,task) as first:
                self.assertIsNotNone(first)
                with claim(tmp,task) as second:self.assertIsNone(second)
            self.assertFalse(complete(tmp,[task]))
            with claim(tmp,task) as retry:retry()
            self.assertTrue(complete(tmp,[task]))
            with claim(tmp,task) as done:self.assertIsNone(done)
            self.assertFalse(complete(tmp,[dict(task,source_sha256='b')]))

    def test_dead_worker_releases_claim_without_lease_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            code="from tools.canary.dynamic_queue import claim;import os,sys\nwith claim(sys.argv[1],{'shard':1}) as f: os._exit(7)"
            import os
            env=dict(os.environ,PYTHONPATH=str(REPO))
            proc=subprocess.run([sys.executable,'-c',code,tmp],env=env)
            self.assertEqual(proc.returncode,7)
            with claim(tmp,dict(shard=1)) as retry:self.assertIsNotNone(retry)

    def test_evaluation_scope_and_fixed_threshold(self):
        source=(HERE/'evaluate.py').read_text()
        spec=importlib.util.spec_from_file_location('nm_evaluation',HERE/'evaluate.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.assertEqual(set(module.TASKS),{'gsm8k','livecodebench','bbh','mmlu_pro'})
        self.assertIn("call('prepare','--threshold','0.2')",source)
        self.assertNotIn("call('calibrate')",source)

    def test_stage_gpu_counts_and_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'runtime.json').write_text(json.dumps(dict(logs=tmp)))
            for stage,gpus in [('slm',4),('teacher',2),('fit',2),('evaluate',2),('development',1)]:
                with patch.object(cluster.subprocess,'check_output',return_value='42\n') as submit:
                    self.assertEqual(cluster.submit(root,'qwen3_06b_8b',stage,'12'),'42')
                    command=submit.call_args.args[0]
                    self.assertIn('--gpus-per-node='+str(gpus),command)
                    self.assertIn('--dependency=afterok:12',command)
                    self.assertIn('--time=7-00:00:00',command)


if __name__=='__main__':unittest.main()
