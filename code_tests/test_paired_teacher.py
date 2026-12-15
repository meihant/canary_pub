import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.slurm.paired_teacher import summarize
from tools.slurm import scale_teacher as scale


class PairedTeacherTest(unittest.TestCase):
    def rows(self):
        return [dict(rank=i,states=100,ids=[i],exact=True,start=[0,20,40,60],
                     end=[10+i,28+i,48+i,70+i]) for i in range(2)]

    def test_wall_time_and_both_cards(self):
        rows = self.rows()
        stats = summarize(rows)
        self.assertEqual(stats['status'],'passed')
        self.assertAlmostEqual(stats['speedup'],11/9)
        self.assertAlmostEqual(stats['original_states_per_second'],200/11)
        with self.assertRaises(ValueError):
            summarize(rows[:1])
        rows[1]['ids'] = [0]
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_no_switch_on_noise_or_label_change(self):
        for mode in ('mismatch','uneven','marginal'):
            rows = self.rows()
            if mode=='mismatch':
                rows[0]['exact'] = False
            elif mode=='uneven':
                rows[0]['end'][2] = 51
            else:
                rows[1]['end'][1:3] = [30.9,50.9]
            self.assertEqual(summarize(rows)['status'],'kept_original')

    def test_handoff(self):
        for failed in (False,True):
            with tempfile.TemporaryDirectory() as d:
                work = Path(d)/'pair'
                scale.atomic_json(work/'scheduled.json',dict(teacher='1',fit_and_publish='2',evaluation='3'))
                deps = ['1']
                cancelled = []
                def call(*args):
                    if args[:2]==('scontrol','show'):
                        if args[3]=='1':
                            return 'JobName=nm3-pair-teacher JobState=RUNNING'
                        return f'JobState=PENDING Dependency=afterok:{deps[-1]}(unfulfilled)'
                    if args[:2]==('scontrol','update'):
                        deps.append(args[-1].split(':')[-1])
                    if args[0]=='squeue':
                        return '' if cancelled else '1 RUNNING'
                    if args[0]=='scancel':
                        self.assertEqual(deps[-1],'4')
                        if failed:
                            raise RuntimeError('scheduler unavailable')
                        cancelled.append(args[1])
                    return ''
                with patch.object(scale,'command',side_effect=call),patch.dict(os.environ,USER='tester'):
                    if failed:
                        with self.assertRaises(RuntimeError):
                            scale.handoff(work,'1','2','4',4)
                        self.assertEqual(deps[-1],'1')
                    else:
                        scale.handoff(work,'1','2','4',4)
                        self.assertEqual(cancelled,['1'])
                        self.assertEqual(scale.read(work/'scheduled.json')['teacher_workers'],4)
                    self.assertEqual(scale.read(work/'scheduled.json')['evaluation'],'3')
