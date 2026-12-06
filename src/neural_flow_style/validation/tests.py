"""Plan or run the explicit Torch-only TNST regression suite, not legacy backends."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import RESOURCE_ROOT, BUNDLED_REFERENCE, PACKAGE_ROOT

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from types import ModuleType
import unittest

from neural_flow_style.features.export import digest
from neural_flow_style.recipes.catalog import ROOT

MANIFEST = RESOURCE_ROOT / 'configs/tnst-supported-tests-v1.json'
ENST_MANIFEST = RESOURCE_ROOT / 'configs/enst-experimental-tests-v1.json'
SUITE_MANIFESTS = {
    'supported': (MANIFEST,),
    'enst': (ENST_MANIFEST,),
    'all': (MANIFEST, ENST_MANIFEST),
}
EXCLUDED_FRAMEWORKS = ('tensorflow', 'warp', 'jax', 'drjit', 'mitsuba')


def reference_path(reference: Path | None = None) -> Path:
    selected = reference if reference is not None else os.environ.get('TNST_TEST_REFERENCE')
    return (Path(selected) if selected is not None else BUNDLED_REFERENCE).resolve()


def reference_identity(reference: Path | None = None) -> dict[str, str]:
    from neural_flow_style.optimization.operations import POISSON_SHA256

    directory = reference_path(reference)
    path = directory / 'poisson.py'
    if not path.is_file() or digest(path) != POISSON_SHA256:
        raise ValueError('The pinned public Poisson sampler is required; use the prepared Torch environment or --reference')
    return {'directory': str(directory), 'poisson_sha256': digest(path)}


def reference_view_generator(seed: int):
    import numpy as np
    from neural_flow_style.optimization.operations import load_poisson

    identity = reference_identity()
    return np.random.RandomState(seed), load_poisson(Path(identity['directory'])), identity['poisson_sha256']


def load_modules(path: Path | None = None, *, suite: str = 'supported') -> list[str]:
    if path is not None:
        paths = (path,)
    else:
        if suite not in SUITE_MANIFESTS:
            raise ValueError(f'Unsupported test suite: {suite}')
        paths = SUITE_MANIFESTS[suite]
    combined: list[str] = []
    for manifest_path in paths:
        manifest = json.loads(manifest_path.read_text())
        modules = manifest.get('modules')
        if (type(manifest.get('schema_version')) is not int or manifest['schema_version'] != 1
                or manifest.get('framework') != 'torch' or not isinstance(modules, list) or not modules
                or any(not isinstance(name, str) or re.fullmatch(r'tests\.(unit|integration)\.test_[a-z0-9_]+', name) is None for name in modules)
                or len(set(modules)) != len(modules)):
            raise ValueError('Unique explicit Torch regression modules and schema_version1 required')
        if any(not (ROOT / (name.replace('.', '/') + '.py')).is_file() for name in modules):
            raise ValueError('A declared regression module is missing')
        combined.extend(modules)
    if len(set(combined)) != len(combined):
        raise ValueError('Test manifests must not declare duplicate modules across suites')
    return combined


def framework_status() -> dict[str, bool]:
    status = {name: importlib.util.find_spec(name) is not None for name in ('torch', *EXCLUDED_FRAMEWORKS)}
    if not status['torch'] or any(status[name] for name in EXCLUDED_FRAMEWORKS):
        raise ValueError('Use the prepared Torch-only environment; legacy framework environments are not supported')
    return status


def loaded_sources(suite: str = 'supported') -> dict[str, str]:
    paths = {*SUITE_MANIFESTS.get(suite, (MANIFEST,)), Path(__file__).resolve()}
    for module in tuple(sys.modules.values()):
        if not isinstance(module, ModuleType):
            continue
        filename = vars(module).get('__file__')
        if isinstance(filename, str):
            path = Path(filename).resolve()
            if path.suffix == '.py' and (path.is_relative_to(PACKAGE_ROOT) or path.is_relative_to(ROOT / 'tests')) and path.is_file():
                paths.add(path)
    return {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path.relative_to(PACKAGE_ROOT.parent)): digest(path) for path in sorted(paths)}


def run_tests(suite: str = 'supported') -> dict:
    modules = load_modules(suite=suite)
    status = framework_status()
    reference = reference_identity()
    suites = [unittest.defaultTestLoader.loadTestsFromName(name) for name in modules]
    counts = dict(zip(modules, (suite_item.countTestCases() for suite_item in suites)))
    if any(count < 1 for count in counts.values()):
        raise ValueError('Every declared regression module must contain tests')
    before = loaded_sources(suite)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(suites))
    after = loaded_sources(suite)
    unchanged = all(after.get(name) == expected for name, expected in before.items())
    reference_file = Path(reference['directory']) / 'poisson.py'
    reference_unchanged = reference_file.is_file() and digest(reference_file) == reference['poisson_sha256']
    framework_status()
    return {'complete': True, 'passed': result.wasSuccessful() and unchanged and reference_unchanged,
            'suite': suite, 'tests_run': result.testsRun, 'module_test_counts': counts,
            'failures': [test.id() for test, _ in result.failures], 'errors': [test.id() for test, _ in result.errors],
            'skipped': [{'test': test.id(), 'reason': reason} for test, reason in result.skipped],
            'unexpected_successes': [test.id() for test in result.unexpectedSuccesses],
            'source_sha256': after, 'sources_unchanged': unchanged, 'framework_importable': status,
            'reference': reference, 'reference_unchanged': reference_unchanged,
            'python': sys.version, 'prefix': sys.prefix, 'base_prefix': sys.base_prefix,
            'user_site_disabled': bool(sys.flags.no_user_site),
            'scope': 'Explicit Torch-only unit regressions; not native optimization, paper, performance or production acceptance'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=tuple(SUITE_MANIFESTS), default='supported',
                        help='Select supported TNST/LNST regressions, experimental ENST regressions, or all')
    parser.add_argument('--execute', action='store_true', help='Run tests; otherwise print the explicit manifest')
    parser.add_argument('--output', type=Path, help='Fresh ignored outputs directory, required with --execute')
    parser.add_argument('--reference', type=Path, help='Pinned public checkout; defaults to the prepared environment reference')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if not arguments.execute:
        manifests = [str(p) for p in SUITE_MANIFESTS[arguments.suite]]
        print(json.dumps({'execute': False, 'suite': arguments.suite,
                          'manifest': manifests[0] if len(manifests) == 1 else manifests,
                          'modules': load_modules(suite=arguments.suite)}, indent=2))
        return
    if arguments.output is None or not arguments.output.resolve().is_relative_to(ROOT / 'outputs'):
        parser.error('--execute requires a fresh ignored outputs directory')
    output = arguments.output.resolve()
    if not arguments.worker:
        from neural_flow_style.diagnostics.examples import admit_owner
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        # The systemd user manager has a separate environment from the invoking shell.
        scratch = os.environ.get('TMPDIR')
        temporary_environment = ['TMPDIR=' + str(Path(scratch).resolve())] if scratch else []
        command = ['/usr/bin/env', *temporary_environment, 'PYTHONPATH=' + os.pathsep.join((str(ROOT), str(PACKAGE_ROOT.parent))),
                   'CUDA_VISIBLE_DEVICES=', 'PYTHONNOUSERSITE=1', 'OMP_NUM_THREADS=2', 'OPENBLAS_NUM_THREADS=2',
                   'TNST_TEST_REFERENCE=' + str(reference_path(arguments.reference)),
                   sys.executable, '-m', module_name(Path(__file__).resolve()),
                   '--suite', arguments.suite, '--execute', '--output', str(output), '--worker']
        (output / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
        owner = run_job(command, output / 'run.log', timeout=300, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=2)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        try:
            admit_owner(owner, True)
        except ValueError:
            raise SystemExit(1)
        return
    try:
        os.environ['TNST_TEST_REFERENCE'] = str(reference_path(arguments.reference))
        report = run_tests(suite=arguments.suite)
    except Exception as error:
        report = {'complete': False, 'passed': False, 'error': repr(error)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'suite', 'tests_run', 'error') if key in report}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
