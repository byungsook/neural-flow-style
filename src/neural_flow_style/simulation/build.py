"""Build the pinned public TNST data simulator separately from the Torch runtime."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import BUNDLED_REFERENCE, RESOURCE_ROOT

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from neural_flow_style.features.export import digest
from neural_flow_style.recipes.catalog import ROOT, audit_reference

MANTA_REVISION = '15eaf4aa72da62e174df6c01f85ccd66fde20acc'
MANTA_URL = 'https://bitbucket.org/mantaflow/manta.git'
PYTHON_VERSION = '3.10.19'
SIMULATION_PROJECT = RESOURCE_ROOT / 'environments/simulation'
REQUIREMENTS = SIMULATION_PROJECT / 'uv.lock'
BINDING_PATCH_SHA256 = '5c31ebd404266779666d0e1640bf821af89e875c8c6f98ce1550b2eb6f83bad2'


def verify_source(source: Path, reference: Path = BUNDLED_REFERENCE) -> dict:
    def git(*arguments: str) -> str:
        return subprocess.check_output(['git', '-C', str(source), *arguments], text=True, timeout=30).strip()

    if git('rev-parse', 'HEAD') != MANTA_REVISION:
        raise ValueError('The exact public Mantaflow revision is required')
    status = git('status', '--porcelain')
    compatibility = 'none'
    patch_sha256 = None
    if status:
        if status != 'M source/pwrapper/numpyWrap.cpp':
            raise ValueError('Unapproved simulator source modification')
        difference = subprocess.check_output(['git', '-C', str(source), 'diff', '--binary', 'HEAD'], timeout=30)
        patch_sha256 = hashlib.sha256(difference).hexdigest()
        if patch_sha256 != BINDING_PATCH_SHA256:
            raise ValueError('Only the exact NumPy initialization return-value fix is approved')
        compatibility = 'numpy-initialization-return-v1'
    audit = audit_reference(reference)
    if not audit['passed']:
        raise ValueError('Public TNST reference audit failed')
    from neural_flow_style.resources import audit_bundle
    if not audit_bundle()['passed']:
        raise ValueError('Bundled generator audit failed')
    return {'revision': MANTA_REVISION, 'tree': git('rev-parse', 'HEAD^{tree}'),
            'compatibility': compatibility, 'patch_sha256': patch_sha256,
            'license_sha256': digest(source / 'LICENSE'), 'cmake_sha256': digest(source / 'CMakeLists.txt'),
            'generator_sha256': digest(reference / 'scene/smoke_gun.py'), 'reference_audit': audit,
            'dependency_project_sha256': digest(SIMULATION_PROJECT / 'pyproject.toml'),
            'redistribution': 'The licensed generator is bundled; Mantaflow sources and binaries remain ignored'}


def prepare_binding_source(source: Path, output: Path) -> Path:
    destination = output / 'source'
    subprocess.run(['git', 'clone', '--shared', str(source.resolve()), str(destination)], check=True, timeout=120)
    target = destination / 'source/pwrapper/numpyWrap.cpp'
    text = target.read_text()
    replacements = [('PyMODINIT_FUNC initNumpy() { import_array(); }', 'int initNumpy() { return _import_array(); }'),
                    ('\t\tinitNumpy();', '\t\tif (initNumpy() < 0) throw Error("NumPy C API initialization failed");')]
    for original, replacement in replacements:
        if text.count(original) != 1:
            raise ValueError('Unexpected original NumPy binding; refusing to patch')
        text = text.replace(original, replacement)
    target.write_text(text)
    return destination


def build_plan(output: Path, source: Path, uv_executable: str, jobs: int) -> list[dict]:
    environment = output / 'environment'
    cmake = str(environment / 'bin/cmake')
    return [
        {'name': 'python', 'command': [uv_executable, 'venv', '--python', PYTHON_VERSION, str(environment)]},
        {'name': 'dependencies', 'command': [uv_executable, 'sync', '--locked', '--no-dev', '--project', str(SIMULATION_PROJECT)]},
        {'name': 'configure', 'command': [cmake, '-S', str(source), '-B', str(output / 'build'),
                                         '-DCMAKE_BUILD_TYPE=Release', '-DGUI=OFF', '-DOPENMP=ON', '-DTBB=OFF',
                                         '-DNUMPY=ON', '-DDOUBLEPRECISION=OFF', '-DOPENVDB=OFF', '-DPYTHON_VERSION=3.10']},
        {'name': 'compile', 'command': [cmake, '--build', str(output / 'build'), '--parallel', str(jobs)]},
    ]


def execute(arguments: argparse.Namespace) -> dict:
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    sources = {'setup': digest(Path(__file__)), 'requirements': digest(REQUIREMENTS), 'project': digest(SIMULATION_PROJECT / 'pyproject.toml')}
    report = {'complete': False, 'source_sha256': sources, 'steps': [],
              'scope': 'Optional original-source data simulator build; not an additional supported ML/autograd backend'}
    try:
        source = arguments.source
        if source is None:
            source = output / 'checkout'
            subprocess.run(['git', 'clone', '--no-checkout', MANTA_URL, str(source)], check=True, timeout=300)
            subprocess.run(['git', '-C', str(source), 'checkout', '--detach', MANTA_REVISION], check=True, timeout=120)
        reference = verify_source(source, arguments.reference)
        if arguments.binding_fix:
            if reference['compatibility'] != 'none':
                raise ValueError('Prepare the binding fix from a pristine source checkout')
            source = prepare_binding_source(source, output)
        report['reference'] = verify_source(source, arguments.reference)
        report['source'] = str(source.resolve())
        environment = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(output / 'environment'), OMP_NUM_THREADS=str(arguments.jobs), OPENBLAS_NUM_THREADS='1',
                           CUDA_VISIBLE_DEVICES='', GIT_TERMINAL_PROMPT='0')
        environment['PATH'] = str(output / 'environment/bin') + os.pathsep + environment.get('PATH', '')
        for step in build_plan(output, source.resolve(), arguments.uv, arguments.jobs):
            print('Building source simulator: ' + step['name'], flush=True)
            with (output / (step['name'] + '.log')).open('x') as log:
                subprocess.run(step['command'], cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                               timeout=arguments.timeout, check=True)
            report['steps'].append(step)
        python = output / 'environment/bin/python'
        metadata = subprocess.check_output([str(python), '-c',
            'import json,sys,sysconfig,importlib.util; print(json.dumps(dict(version=sys.version,base_prefix=sys.base_prefix,'
            'site_packages=sysconfig.get_path("purelib"),other_frameworks={name:importlib.util.find_spec(name) is not None '
            'for name in ("torch","tensorflow","warp","jax","drjit","mitsuba")})))'], text=True, env=environment)
        runtime = json.loads(metadata)
        if any(runtime['other_frameworks'].values()):
            raise ValueError('The data simulator environment must not contain ML/autograd frameworks')
        binary = output / 'build/manta'
        report.update(binary=str(binary), binary_sha256=digest(binary), runtime=runtime,
                      compiler=subprocess.check_output(['g++', '--version'], text=True).splitlines()[0],
                      installed=subprocess.check_output([arguments.uv, 'pip', 'freeze', '--python', str(python)], text=True))
        if sources != {'setup': digest(Path(__file__)), 'requirements': digest(REQUIREMENTS), 'project': digest(SIMULATION_PROJECT / 'pyproject.toml')}:
            raise ValueError('Build scripts changed during execution')
        if verify_source(source, arguments.reference) != report['reference']:
            raise ValueError('Reference sources changed during execution')
        report['complete'] = True
    except Exception as error:
        report['error'] = repr(error)
    report['seconds'] = time.perf_counter() - started
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Clean ignored Mantaflow checkout at the public submodule pin')
    parser.add_argument('--reference', type=Path, default=BUNDLED_REFERENCE, help='Optional historical reference; bundled source is the default')
    parser.add_argument('--output', type=Path, default=ROOT / 'work/simulation')
    parser.add_argument('--evidence', type=Path, default=ROOT / 'outputs/simulation-build')
    parser.add_argument('--uv', default='uv', help='Standalone uv binary; snap launchers cannot run inside the owned job')
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--timeout', type=float, default=1800)
    parser.add_argument('--binding-fix', action=argparse.BooleanOptionalAction, default=True, help='Clone a private build source and apply the audited NumPy return-value fix')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    arguments.output = arguments.output.resolve()
    arguments.evidence = arguments.evidence.resolve()
    if (not arguments.output.is_relative_to(ROOT / 'work') or not arguments.evidence.is_relative_to(ROOT / 'outputs')
            or arguments.jobs < 1 or not math.isfinite(arguments.timeout) or arguments.timeout <= 0):
        parser.error('Use ignored work/ and outputs/ paths and positive bounded build settings')
    if not arguments.execute:
        source = arguments.output / 'source' if arguments.binding_fix else (arguments.source or arguments.output / 'checkout').resolve()
        plan = build_plan(arguments.output, source, arguments.uv, arguments.jobs)
        if arguments.binding_fix:
            plan.insert(0, {'name': 'binding-fix', 'action': 'Clone pristine source locally and apply the exact hash-checked NumPy initialization fix',
                            'source': str((arguments.source or arguments.output / 'checkout').resolve()), 'destination': str(source)})
        print(json.dumps(plan, indent=2))
        return
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        parser.error('This source-data profile requires Linux x86_64')
    for command in (arguments.uv, 'git', 'g++', 'make'):
        if shutil.which(command) is None:
            parser.error(f'Missing build prerequisite: {command}')
    if arguments.worker:
        report = execute(arguments)
        print(json.dumps({key: report[key] for key in ('complete', 'seconds', 'error') if key in report}), flush=True)
        if not report['complete']:
            raise SystemExit(1)
        return
    from neural_flow_style.runtime.linux import GIB, run_job

    arguments.evidence.mkdir(parents=True, exist_ok=False)
    receipt = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                      arguments.evidence / 'run.log', timeout=arguments.timeout, cap=None, reserve=8 * GIB,
                      cwd=ROOT, cpu_cores=arguments.jobs)
    (arguments.evidence / 'owner.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
    if receipt.get('exit_code') != 0 or not receipt.get('reaped') or receipt.get('error') or receipt.get('cleanup_errors'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
