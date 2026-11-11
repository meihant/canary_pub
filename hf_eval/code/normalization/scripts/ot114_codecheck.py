"""Run STDIN/STDOUT solutions without network or access to cluster files."""
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import tempfile

try:
    from .ot114_common import ROOT
except ImportError:  # Direct script execution used by the existing pipeline.
    from ot114_common import ROOT


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (5, 6))
    resource.setrlimit(resource.RLIMIT_AS, (1024 ** 3, 1024 ** 3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 ** 2, 1024 ** 2))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def sandbox_command(directory):
    if not shutil.which('bwrap'):
        raise RuntimeError('bubblewrap is required; there is no unsandboxed fallback')
    command = ['bwrap', '--unshare-all', '--die-with-parent', '--new-session',
               '--clearenv', '--setenv', 'PATH', '/usr/bin:/bin',
               '--setenv', 'LANG', 'C.UTF-8', '--setenv', 'PYTHONDONTWRITEBYTECODE', '1']
    for path in ('/usr', '/lib', '/lib64'):
        if Path(path).exists():
            command += ['--ro-bind', path, path]
    command += ['--symlink', 'usr/bin', '/bin', '--proc', '/proc', '--dev', '/dev',
                '--tmpfs', '/tmp', '--ro-bind', str(directory), '/solution',
                '--chdir', '/tmp', '/usr/bin/python3.11', '-I', '-B', '/solution/main.py']
    return command


def execute(code, inp):
    temp = ROOT / 'scratch/codecheck'
    temp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temp) as directory:
        directory = Path(directory)
        (directory / 'main.py').write_text(code)
        with (directory / 'stdout').open('w+b') as out, (directory / 'stderr').open('w+b') as err:
            try:
                result = subprocess.run(sandbox_command(directory), input=inp.encode(), stdout=out,
                                        stderr=err, timeout=10, preexec_fn=limits)
            except subprocess.TimeoutExpired:
                return None, 'execution_timeout'
            err.seek(0)
            error = err.read(4096).decode(errors='replace')
            if 'bwrap:' in error:
                raise RuntimeError('Code sandbox failed: ' + error)
            if result.returncode != 0:
                return None, 'runtime_error_or_resource_limit'
            out.seek(0)
            try:
                return out.read().decode('utf-8'), None
            except UnicodeDecodeError:
                return None, 'non_utf8_output'


def preflight():
    out, error = execute('print(input())', 'sandbox-ok\n')
    if error or out != 'sandbox-ok\n':
        raise RuntimeError('Sandbox preflight failed: ' + str((out, error)))
    code = '''import os, socket
assert not os.path.exists('/workspace')
assert not os.path.exists('/home')
assert not os.path.exists('/root')
s = socket.socket()
s.settimeout(0.1)
try:
    s.connect(('1.1.1.1', 443))
except OSError:
    print('isolated')
else:
    raise RuntimeError('Network unexpectedly available')
'''
    out, error = execute(code, '')
    if error or out != 'isolated\n':
        raise RuntimeError('Sandbox isolation preflight failed')


def grade_code(final, tests):
    blocks = re.findall(r'```(?:python(?:3)?|py)?[ \t]*\n(.*?)```', final, re.S | re.I)
    if len(blocks) != 1:
        return {'status': 'unknown', 'reason': 'no_single_python_code_block'}
    for index, case in enumerate(tests):
        actual, error = execute(blocks[0], case['input'])
        if error:
            return {'status': 'unknown', 'reason': error, 'test_index': index, 'tests_passed': index}
        if actual.split() != case['output'].split():
            return {'status': 'incorrect', 'reason': 'test_output_mismatch', 'test_index': index,
                    'tests_passed': index, 'tests_total': len(tests),
                    'actual_prefix': actual[:1000], 'expected_prefix': case['output'][:1000]}
    return {'status': 'correct', 'reason': 'all_supplied_tests_passed', 'tests_passed': len(tests)}


if __name__ == '__main__':
    preflight()
    tests = [{'input': '1 2\n', 'output': '3\n'}, {'input': '4 -1\n', 'output': '3\n'}]
    assert grade_code('```python\nprint(sum(map(int, input().split())))\n```', tests)['status'] == 'correct'
    assert grade_code('```python\nprint(0)\n```', tests)['status'] == 'incorrect'
    assert grade_code('```python\nraise RuntimeError()\n```', tests)['status'] == 'unknown'
    print('CODE_SANDBOX_PREFLIGHT_PASSED', flush=True)
