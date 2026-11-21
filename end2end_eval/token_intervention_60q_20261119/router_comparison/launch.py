"""Keep the GPU workflow in one allocation; upload using the host environment."""
import json
import os
from pathlib import Path
import platform
import subprocess
import time

HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    start=time.time()
    image='/cluster/projects/nn9851k/containers/pytorch2.13_vllm_py3.12_%s_nlpl.sif'%('arm' if platform.machine()=='aarch64' else 'amd')
    result=subprocess.run(['apptainer','exec','--nv','--bind','/cluster:/cluster',image,'/usr/bin/python3.12','-u',str(HERE/'run.py'),'run'])
    receipt=dict(job_id=os.getenv('SLURM_JOB_ID'),started_unix=start,seconds=time.time()-start,
        allocated_gpu_hours=(time.time()-start)/3600,gpus=1,returncode=result.returncode)
    (HERE/'allocation_cost.json').write_text(json.dumps(receipt,indent=2)+'\n')
    raise SystemExit(result.returncode)
