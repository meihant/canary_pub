import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('activation',Path(__file__).resolve().parents[1]/'tools/slurm/activate_teacher_speed.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class ActivationTests(unittest.TestCase):
    def setup_files(self,root,speed=1.3):
        code=root/'repository';study=root/'base/pair/study';study.mkdir(parents=True)
        source=code/'tools/canary/teacher_fast.py';source.parent.mkdir(parents=True);source.write_text('pinned source')
        m.write(study/'plan.json',{})
        m.write(root/'SOURCE_LOCK.json',dict(commit='public',files={'tools/canary/teacher_fast.py':m.digest(source)}))
        receipt=root/'gate.json';m.write(receipt,dict(status='passed',speedup=speed,plan_sha256=m.digest(study/'plan.json'),implementation_sha256=m.digest(source),results=[dict(exact=True,seconds=dict(original=[speed,speed],fast=[1,1]))]))
        m.write(study.parent/'scheduled.json',dict(teacher='100',fit_and_publish='101',evaluation='102'))
        plan=dict(pair='pair',code=str(code),base=str(root/'base'),study=str(study),frozen_code='original',receipt=str(receipt),old_teacher='100',fit='101')
        m.write(root/'plan.json',plan);return plan
    def run_main(self,root,command):
        with patch('sys.argv',['activation','--plan',str(root/'plan.json')]),patch.object(m,'command',side_effect=command):m.main()
    def test_switch_order_and_idempotence(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.setup_files(root);calls=[];dep=['100']
            def command(cmd):
                calls.append(cmd)
                if cmd[0]=='sbatch':return '200'
                if cmd[:2]==['scontrol','update']:dep[0]=cmd[-1].split(':')[-1];return ''
                if cmd[:3]==['scontrol','show','job']:
                    return 'JobState=RUNNING ' if cmd[3]=='100' else 'JobState=PENDING Dependency=afterok:'+dep[0]+' '
                return ''
            self.run_main(root,command)
            self.assertEqual(m.read(root/'pair_ACTIVATION.json')['status'],'switched')
            self.assertEqual(m.read(root/'base/pair/scheduled.json')['teacher'],'200')
            update=next(i for i,c in enumerate(calls) if c[:2]==['scontrol','update'])
            cancel=calls.index(['scancel','100']);self.assertLess(update,cancel)
            self.run_main(root,lambda cmd:self.fail('Idempotent run changed scheduler'))
    def test_small_gain_keeps_original(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.setup_files(root,1.01)
            self.run_main(root,lambda cmd:self.fail('Should not access scheduler'))
            self.assertEqual(m.read(root/'pair_ACTIVATION.json')['status'],'kept_original')
    def test_missing_pass_keeps_original(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.setup_files(root);(root/'gate.json').unlink()
            self.run_main(root,lambda cmd:self.fail('Should not access scheduler'))
            self.assertEqual(m.read(root/'pair_ACTIVATION.json')['status'],'kept_original')
    def test_mutated_source_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.setup_files(root);(root/'repository/tools/canary/teacher_fast.py').write_text('changed')
            with self.assertRaises(ValueError):self.run_main(root,lambda cmd:self.fail('Should not access scheduler'))
    def test_failed_update_restores_original(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.setup_files(root);calls=[]
            def command(cmd):
                calls.append(cmd)
                if cmd[0]=='sbatch':return '200'
                if cmd[:2]==['scontrol','update'] and cmd[-1]=='Dependency=afterok:200':raise RuntimeError('update failed')
                if cmd[:3]==['scontrol','show','job']:
                    return 'JobState=RUNNING ' if cmd[3]=='100' else 'JobState=PENDING Dependency=afterok:100 '
                return ''
            with self.assertRaises(RuntimeError):self.run_main(root,command)
            self.assertNotIn(['scancel','100'],calls)
            self.assertIn(['scancel','200'],calls)


if __name__=='__main__':unittest.main()
