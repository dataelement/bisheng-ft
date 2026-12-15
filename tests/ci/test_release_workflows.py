"""Exercise the actual release shell against a recording Docker client."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def docker(tmp_path):
    client = tmp_path / 'docker'
    client.write_text(f'#!{sys.executable}\n' + '''import json,os,sys
args=sys.argv[1:]
with open(os.environ['DOCKER_CALLS'],'a') as f:f.write(json.dumps(args)+'\\n')
if args[:3]==['buildx','imagetools','inspect'] and args[-1].endswith('-arm64') and os.getenv('MISSING_ARM'):sys.exit(1)
''')
    client.chmod(0o755)
    calls = tmp_path / 'calls.jsonl'
    return {**os.environ, 'PATH': str(tmp_path) + os.pathsep + os.environ['PATH'],
            'DOCKER_CALLS': str(calls), 'VERSION': 'v1.0.0'}, calls


def script(job):
    workflow = yaml.load((ROOT / '.github/workflows/release.yml').read_text(), Loader=yaml.BaseLoader)
    return next(step['run'] for step in workflow['jobs'][job]['steps'] if 'run' in step)


@pytest.mark.parametrize('missing', [False, True])
def test_release_requires_both_images_before_publishing(docker, missing):
    env, calls = docker
    if missing:
        env['MISSING_ARM'] = '1'
    result = subprocess.run(['bash', '-eo', 'pipefail', '-c', script('combine')], env=env)
    recorded = [json.loads(row) for row in calls.read_text().splitlines()]
    creates = [args for args in recorded if args[:3] == ['buildx', 'imagetools', 'create']]
    if missing:
        assert result.returncode != 0 and not creates
    else:
        assert result.returncode == 0
        assert creates == [['buildx', 'imagetools', 'create', '--tag', 'dataelement/bisheng-ft:v1.0.0',
                            'dataelement/bisheng-ft:v1.0.0-amd64', 'dataelement/bisheng-ft:v1.0.0-arm64']]


@pytest.mark.parametrize('arch,suffix', [('amd64', ''), ('arm64', '-arm64')])
def test_cr_uses_default_amd64_tag_and_suffixed_arm64_tag(docker, arch, suffix):
    env, calls = docker
    workflow = yaml.load((ROOT / '.github/workflows/release.yml').read_text(), Loader=yaml.BaseLoader)
    matrix = workflow['jobs']['sync_cr']['strategy']['matrix']['include']
    assert next(row for row in matrix if row['arch'] == arch)['suffix'] == suffix
    result = subprocess.run(['bash', '-eo', 'pipefail', '-c', script('sync_cr')], env={**env, 'ARCH': arch, 'SUFFIX': suffix})
    assert result.returncode == 0
    assert [json.loads(row) for row in calls.read_text().splitlines()] == [
        ['pull', '--platform', f'linux/{arch}', f'dataelement/bisheng-ft:v1.0.0-{arch}'],
        ['tag', f'dataelement/bisheng-ft:v1.0.0-{arch}', f'cr.dataelem.com/dataelement/bisheng-ft:v1.0.0{suffix}'],
        ['push', f'cr.dataelem.com/dataelement/bisheng-ft:v1.0.0{suffix}'],
    ]
