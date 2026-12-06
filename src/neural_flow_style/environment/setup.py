"""Plan or create a Torch-only Linux TNST environment and official feature model."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import source_file, BUNDLED_REFERENCE, RESOURCE_ROOT, worker_environment

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
import urllib.request

from neural_flow_style.features.export import ARCHIVE_SHA256, digest
from neural_flow_style.recipes.catalog import CATALOG, ROOT, REVISION, audit_reference

MODEL_URL = 'https://storage.googleapis.com/download.tensorflow.org/models/inception5h.zip'
DEFAULT_STEP_TIMEOUT = 1200
TORCH_PROJECT = RESOURCE_ROOT / 'environments/torch'


def setup_plan(output: Path, uv_executable: str = 'uv', step_timeout: int = DEFAULT_STEP_TIMEOUT) -> list[dict]:
    if type(step_timeout) is not int or step_timeout <= 0:
        raise ValueError('Setup step timeout must be a positive integer number of seconds')
    output = output.absolute()
    torch_python = output / 'torch/bin/python'
    plan = [
        {'name': 'torch-venv', 'command': [uv_executable, 'venv', '--python', '3.11.16', str(output / 'torch')]},
        {'name': 'torch-dependencies', 'command': [uv_executable, 'sync', '--locked', '--no-dev', '--project', str(TORCH_PROJECT)]},
        {'name': 'reference-audit', 'action': 'Verify bundled licensed source and all 18 resolved recipes'},
        {'name': 'model-archive', 'url': MODEL_URL, 'sha256': ARCHIVE_SHA256,
         'destination': str(output / 'inception5h.zip')},
        {'name': 'model-export', 'command': [str(torch_python), '-m', module_name(source_file('export_tnst_inception.py')),
                                            '--archive', str(output / 'inception5h.zip'), '--output', str(output / 'model')]},
        {'name': 'torch-validation', 'command': [str(torch_python), '-m', module_name(source_file('check_tnst_torch.py')),
                                               '--model', str(output / 'model'), '--output', str(output / 'validation'),
                                               '--require-torch-only']},
    ]
    for step in plan:
        if 'command' in step:
            step['timeout_seconds'] = step_timeout
    return plan


def source_identity() -> dict:
    names = ('setup_tnst_reproduction.py', 'export_tnst_inception.py', 'tnst_graphdef.py', 'tnst_inception.py', 'check_tnst_torch.py', 'tnst_example_specs.py')
    return {**{name: digest(source_file(name)) for name in names}, 'catalog': digest(CATALOG),
            'project': digest(TORCH_PROJECT / 'pyproject.toml'), 'lock': digest(TORCH_PROJECT / 'uv.lock')}


def fetch_archive(destination: Path, archive: Path | None) -> None:
    temporary = destination.with_suffix('.part')
    if archive is None:
        with urllib.request.urlopen(MODEL_URL, timeout=120) as response, temporary.open('xb') as target:
            shutil.copyfileobj(response, target, length=1024 * 1024)
    else:
        shutil.copyfile(archive, temporary)
    if digest(temporary) != ARCHIVE_SHA256:
        raise ValueError('Official model archive hash mismatch; partial file preserved')
    temporary.rename(destination)


def execute(output: Path, archive: Path | None = None, uv_executable: str = 'uv',
            step_timeout: int = DEFAULT_STEP_TIMEOUT) -> dict:
    plan = setup_plan(output, uv_executable, step_timeout)
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise RuntimeError('This environment profile requires Linux x86_64')
    for command in (uv_executable,):
        if shutil.which(command) is None:
            raise RuntimeError(f'{command} must already be installed')
    output = output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    identity = source_identity()
    started = time.perf_counter()
    report = {'complete': False, 'source_sha256': identity, 'steps': [],
              'framework': 'torch', 'step_timeout_seconds': step_timeout,
              'scope': 'Torch-only environment, model preparation and image checks; no stylization qualification'}
    environment = dict(worker_environment(), CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8',
                       UV_PROJECT_ENVIRONMENT=str(output / 'torch'))
    try:
        for step in plan:
            print('Preparing ' + step['name'], flush=True)
            if 'command' in step:
                with (output / (step['name'] + '.log')).open('x') as log:
                    subprocess.run(step['command'], cwd=ROOT, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, check=True, timeout=step['timeout_seconds'])
            elif step['name'] == 'reference-audit':
                audit = audit_reference(BUNDLED_REFERENCE)
                (output / 'reference-audit.json').write_text(json.dumps(audit, indent=2))
                if not audit['passed']:
                    raise RuntimeError('Pinned public recipe audit failed')
            elif step['name'] == 'model-archive':
                fetch_archive(output / 'inception5h.zip', archive)
            report['steps'].append(step['name'])
        if identity != source_identity():
            raise RuntimeError('Setup sources changed while preparing environment')
        frozen = subprocess.check_output([uv_executable, 'pip', 'freeze', '--python', str(output / 'torch/bin/python')],
                                         text=True, timeout=60)
        (output / 'torch-installed.txt').write_text(frozen)
        report.update(complete=True, seconds=time.perf_counter() - started,
                      model_manifest_sha256=digest(output / 'model/model.json'))
    except Exception as error:
        report.update(error=repr(error), seconds=time.perf_counter() - started)
        raise
    finally:
        (output / 'setup-report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'work/setup')
    parser.add_argument('--archive', type=Path, help='Reuse a hash-verified local official model archive')
    parser.add_argument('--uv', default='uv', help='uv executable; use the standalone binary under restricted process owners')
    parser.add_argument('--step-timeout', type=int, default=DEFAULT_STEP_TIMEOUT,
                        help='Seconds per setup subprocess, including package downloads (default:1200); '
                             'does not change numerical test or optimizer limits')
    parser.add_argument('--execute', action='store_true', help='Create a new local environment; otherwise print the plan only')
    arguments = parser.parse_args()
    if arguments.step_timeout <= 0:
        parser.error('--step-timeout must be positive')
    if arguments.execute:
        print(json.dumps(execute(arguments.output, arguments.archive, arguments.uv, arguments.step_timeout), indent=2))
    else:
        print(json.dumps({'execute': False, 'steps': setup_plan(arguments.output, arguments.uv, arguments.step_timeout)}, indent=2))


if __name__ == '__main__':
    main()
