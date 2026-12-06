"""Kill owned writers at checkpoint publication boundaries and verify recovery."""
from __future__ import annotations
from neural_flow_style.paths import module_name
from neural_flow_style.paths import source_file

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch

from neural_flow_style.features.export import digest
import neural_flow_style.optimization.checkpoint as tnst_checkpoint
from neural_flow_style.recipes.catalog import ROOT

PHASES = ('partial_payload', 'after_payload', 'after_receipt', 'before_swap', 'after_swap')
CASES = {'tiny': (2, (1, 1, 4, 6, 4)), 'native-single': (1, (1, 1, 200, 300, 200)),
         'native-sequence': (20, (1, 1, 200, 300, 200))}


def fingerprints() -> dict:
    return {name: digest(source_file(name)) for name in
            ('check_tnst_checkpoint_crash.py', 'tnst_checkpoint.py', 'baseline_features.py', 'export_tnst_inception.py')}


def writer(directory: Path, phase: str, case: str) -> None:
    torch.set_num_threads(2)
    count, shape = CASES[case]
    identity = {'case': case, 'purpose': 'synthetic checkpoint crash probe, not optimization', 'sources': fingerprints()}
    random_state = np.random.RandomState(777)
    history = [{'step': 0, 'random': float(random_state.uniform())}]
    fields = [torch.full(shape, (index + 1) / 128, dtype=torch.float32) for index in range(count)]
    old = tnst_checkpoint.save_checkpoint(directory, fields, random_state, 0, 1, history, identity)
    old_receipt = old.with_suffix('.json')
    (directory / 'baseline.json').write_text(json.dumps({'payload': old.name, 'payload_sha256': digest(old),
                                                       'receipt_sha256': digest(old_receipt), 'identity': identity}))
    for field in fields:
        field.add_(1)
    history.append({'step': 1, 'random': float(random_state.uniform())})

    def pause() -> None:
        temporary = directory / 'ready.json.tmp'
        temporary.write_text(json.dumps({'pid': os.getpid(), 'phase': phase}))
        temporary.rename(directory / 'ready.json')
        while True:
            signal.pause()

    original_save = tnst_checkpoint.torch.save
    original_write = tnst_checkpoint._write_json
    original_replace = tnst_checkpoint.os.replace

    class PartialWriter:
        def __init__(self, stream):
            self.stream = stream

        def write(self, data):
            result = self.stream.write(data)
            self.stream.flush()
            os.fsync(self.stream.fileno())
            pause()
            return result

        def __getattr__(self, name):
            return getattr(self.stream, name)

    def save(payload, stream):
        return original_save(payload, PartialWriter(stream) if phase == 'partial_payload' else stream)

    def write(path, value):
        if phase == 'after_payload' and 'sha256' in value:
            pause()
        original_write(path, value)
        if phase == 'after_receipt' and 'sha256' in value:
            pause()

    def replace(source, target):
        if phase == 'before_swap':
            pause()
        original_replace(source, target)
        if phase == 'after_swap':
            pause()

    tnst_checkpoint.torch.save = save
    tnst_checkpoint._write_json = write
    tnst_checkpoint.os.replace = replace
    tnst_checkpoint.save_checkpoint(directory, fields, random_state, 0, 2, history, identity)
    raise RuntimeError('Writer did not reach the selected crash boundary')


def verify_recovery(directory: Path, phase: str, case: str) -> dict:
    baseline = json.loads((directory / 'baseline.json').read_text())
    old = directory / baseline['payload']
    if digest(old) != baseline['payload_sha256'] or digest(old.with_suffix('.json')) != baseline['receipt_sha256']:
        raise ValueError('Old immutable generation was modified')
    random_state = np.random.RandomState(1)
    state = tnst_checkpoint.load_checkpoint(directory / 'checkpoint.json', random_state, baseline['identity'])
    expected_step = 2 if phase == 'after_swap' else 1
    count, shape = CASES[case]
    expected_rng = np.random.RandomState(777)
    history = [{'step': step, 'random': float(expected_rng.uniform())} for step in range(expected_step)]
    if state['next_step'] != expected_step or state['octave'] != 0 or state['history'] != history or len(state['fields']) != count:
        raise ValueError('Published progress or frame history differs from the expected complete generation')
    for index, field in enumerate(state['fields']):
        expected = (index + 1) / 128 + expected_step - 1
        if tuple(field.shape) != shape or field.dtype != torch.float32 or not torch.all(field == expected):
            raise ValueError('Recovered full field bytes differ from the expected generation')
    if not np.array_equal(random_state.uniform(size=16), expected_rng.uniform(size=16)):
        raise ValueError('Recovered RNG sequence differs')
    manifest = json.loads((directory / 'checkpoint.json').read_text())
    if expected_step == 2 and manifest['previous'] != old.with_suffix('.json').name:
        raise ValueError('New publication lost its previous-generation pointer')
    result = {'phase': phase, 'passed': True, 'published_step': expected_step, 'frames': count, 'field_shape': list(shape),
              'old_payload_sha256': baseline['payload_sha256'], 'manifest_sha256': digest(directory / 'checkpoint.json'),
              'orphan_files': sorted(path.name for path in directory.glob('checkpoint*')
                                     if path.name not in {old.name, old.with_suffix('.json').name, 'checkpoint.json',
                                                          manifest['current'], Path(manifest['current']).with_suffix('.pt').name})}
    return result


def check_phase(directory: Path, phase: str, case: str, timeout: float) -> dict:
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    with (directory / 'writer.log').open('w') as log:
        process = subprocess.Popen([sys.executable, '-m', module_name(Path(__file__).resolve()), '--output', str(directory),
                                    '--case', case, '--phase', phase, '--child'], stdout=log, stderr=subprocess.STDOUT)
        (directory / 'writer.json').write_text(json.dumps({'pid': process.pid, 'phase': phase, 'case': case}) + '\n')
        try:
            while not (directory / 'ready.json').exists():
                if process.poll() is not None:
                    raise ValueError(f'Writer exited before its selected crash boundary: {process.returncode}')
                if time.monotonic() - started > timeout:
                    raise TimeoutError('Checkpoint writer did not reach its crash boundary in time')
                time.sleep(.05)
            ready = json.loads((directory / 'ready.json').read_text())
            if ready != {'pid': process.pid, 'phase': phase} or process.poll() is not None:
                raise ValueError('Crash boundary does not belong to the live owned writer')
            process.kill()
            status = process.wait(timeout=30)
            if status != -signal.SIGKILL:
                raise ValueError('Writer did not terminate from the requested SIGKILL')
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=30)
    result = verify_recovery(directory, phase, case)
    result.update(writer_pid=process.pid, writer_exit=status, writer_reaped=True, seconds=time.monotonic() - started)
    (directory / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=tuple(CASES), default='tiny')
    parser.add_argument('--phase', choices=PHASES, help=argparse.SUPPRESS)
    parser.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if not output.is_relative_to(ROOT / 'outputs') or (arguments.child and arguments.phase is None):
        parser.error('Use a fresh ignored outputs directory and a valid child phase')
    if arguments.child:
        writer(output, arguments.phase, arguments.case)
        return
    if not arguments.worker:
        from neural_flow_style.diagnostics.examples import admit_owner
        from neural_flow_style.runtime.linux import GIB, run_job

        output.mkdir(parents=True, exist_ok=False)
        owner = run_job([sys.executable, '-m', module_name(Path(__file__).resolve()), *sys.argv[1:], '--worker'],
                        output / 'run.log', timeout=1800, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=2)
        (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
        admit_owner(owner, True)
        return
    torch.set_num_threads(2)
    sources = fingerprints()
    report = {'complete': False, 'passed': False, 'case': arguments.case, 'sources': sources, 'phases': [],
              'scope': 'Synthetic full-shape checkpoint SIGKILL publication/reload; not optimizer recovery, power-loss durability or paper reproduction'}
    try:
        for phase in PHASES:
            report['phases'].append(check_phase(output / phase, phase, arguments.case, 240))
            (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        if sources != fingerprints():
            raise ValueError('Checkpoint test sources changed during execution')
        report.update(complete=True, passed=True)
    except Exception as error:
        report['error'] = repr(error)
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('complete', 'passed', 'error') if key in report}), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
