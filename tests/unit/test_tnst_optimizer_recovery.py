import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neural_flow_style.validation.optimizer_recovery import (
    PHASES, assert_states_equal, child_command, choose_generations, compare_worker,
    kill_when_ready, load_state, numerical_history, optimizer_child, seed_checkpoint,
)
import neural_flow_style.optimization.checkpoint as tnst_checkpoint


class OptimizerRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.identity = {'parameters': {'iter': 20}, 'purpose': 'bounded unit fixture, not native optimization'}

    def receipt(self, octave, step, name=None):
        path = self.root / (name or f'checkpoint-{octave}-{step}.json')
        path.write_text(json.dumps({'identity': self.identity, 'octave': octave, 'next_step': step}))
        return path

    def state(self):
        return {'identity': self.identity, 'history': [{'step': 0, 'losses': [[2.]], 'views': [[[0., 0.]]], 'seconds': 1.}],
                'fields': [torch.arange(24, dtype=torch.float32).reshape(1, 1, 2, 3, 4)],
                'rng_name': 'MT19937', 'rng_keys': torch.arange(8), 'rng_position': 2,
                'rng_gaussian': 0, 'rng_cached': 0., 'octave': 0, 'next_step': 1}

    def test_generation_selection_leaves_real_work_before_and_after_crash(self):
        for step in (5, 10, 15, 20):
            self.receipt(2, step)
        selected = choose_generations(self.root, self.identity, 60)
        self.assertEqual((selected['seed_progress'], selected['trigger_progress'], selected['total_progress']), (50, 55, 60))
        self.assertEqual(PHASES, ('before_swap', 'after_swap'))

    def test_generation_selection_can_cross_final_octave_boundary(self):
        self.identity['parameters']['iter'] = 10
        self.receipt(2, 10)
        self.receipt(3, 5)
        self.receipt(3, 10)
        selected = choose_generations(self.root, self.identity, 40)
        self.assertEqual((selected['seed_progress'], selected['trigger_progress']), (30, 35))

    def test_duplicate_or_insufficient_generations_rejected(self):
        self.receipt(2, 10)
        with self.assertRaises(ValueError):
            choose_generations(self.root, self.identity, 60)
        self.receipt(2, 10, 'checkpoint-duplicate.json')
        with self.assertRaises(ValueError):
            choose_generations(self.root, self.identity, 60)

    def test_invalid_checkpoint_progress_and_identity_rejected(self):
        path = self.receipt(2, 10)
        value = json.loads(path.read_text())
        for change in ({'octave': -1}, {'octave': True}, {'next_step': 21}, {'next_step': 1.5}, {'identity': {}}):
            path.write_text(json.dumps({**value, **change}))
            with self.assertRaises(ValueError):
                choose_generations(self.root, self.identity, 60)

    def test_numeric_history_ignores_only_timing(self):
        first = self.state()['history']
        second = copy.deepcopy(first)
        second[0]['seconds'] = 40.
        self.assertEqual(numerical_history(first), numerical_history(second))
        second[0]['losses'][0][0] += 1.
        self.assertNotEqual(numerical_history(first), numerical_history(second))

    def test_checkpoint_state_equality_includes_rng_fields_history_dtype_and_frames(self):
        original = self.state()
        repeated = copy.deepcopy(original)
        repeated['history'][0]['seconds'] = 4.
        assert_states_equal(original, repeated)
        for key, value in (('rng_position', 3), ('rng_keys', torch.zeros(8, dtype=torch.int64)),
                           ('next_step', 2), ('fields', []), ('fields', [original['fields'][0].double()]),
                           ('fields', [original['fields'][0] + 1]), ('identity', {}),
                           ('history', [{'step': 2}])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                assert_states_equal(original, {**repeated, key: value})

    def test_seed_copy_preserves_original_generation_and_loads_exactly(self):
        original = self.root / 'baseline'
        original.mkdir()
        target = tnst_checkpoint.save_checkpoint(original, [torch.ones(1, 1, 2, 3, 4)],
                                                 np.random.RandomState(25), 0, 5, [{'step': 4}], self.identity)
        before = target.read_bytes()
        destination = self.root / 'crash/run'
        seed_checkpoint(destination, {'seed_receipt': str(target.with_suffix('.json'))})
        assert_states_equal(load_state(destination / 'checkpoint.json', self.identity), load_state(target, self.identity))
        (destination / target.name).write_bytes(b'corrupted-copy')
        self.assertEqual(target.read_bytes(), before)
        with self.assertRaises(ValueError):
            load_state(destination / 'checkpoint.json', self.identity)
        with self.assertRaises(FileExistsError):
            seed_checkpoint(destination, {'seed_receipt': str(target.with_suffix('.json'))})

    def start_child(self, body):
        return subprocess.Popen([sys.executable, '-c', body, str(self.root / 'ready.json')],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def test_live_child_is_killed_and_reaped_at_owned_ready_boundary(self):
        child = self.start_child('import json,os,pathlib,signal,sys; '
                                 'path=pathlib.Path(sys.argv[1]); temporary=path.with_suffix(".tmp"); '
                                 'temporary.write_text(json.dumps({"pid":os.getpid(),"phase":"before_swap"})); '
                                 'temporary.replace(path); signal.pause()')
        ready, status = kill_when_ready(child, self.root / 'ready.json', 'before_swap', 10)
        self.assertEqual(ready['pid'], child.pid)
        self.assertEqual(status, -signal.SIGKILL)
        self.assertIsNotNone(child.poll())
        with self.assertRaises(ProcessLookupError):
            os.kill(child.pid, 0)

    def test_wrong_ready_pid_is_rejected_and_owned_child_cleaned(self):
        child = self.start_child('import signal; signal.pause()')
        (self.root / 'ready.json').write_text(json.dumps({'pid': os.getpid(), 'phase': 'before_swap'}))
        with self.assertRaises(ValueError):
            kill_when_ready(child, self.root / 'ready.json', 'before_swap', 10)
        self.assertEqual(child.returncode, -signal.SIGKILL)

    def test_timeout_cleans_only_owned_child(self):
        child = self.start_child('import signal; signal.pause()')
        with self.assertRaises(TimeoutError):
            kill_when_ready(child, self.root / 'ready.json', 'after_swap', .1)
        self.assertEqual(child.returncode, -signal.SIGKILL)

    def test_early_exit_is_not_an_optimizer_crash_pass(self):
        child = self.start_child('pass')
        with self.assertRaises(ValueError):
            kill_when_ready(child, self.root / 'ready.json', 'after_swap', 10)
        self.assertEqual(child.returncode, 0)

    def test_child_command_keeps_exact_paths_and_selects_only_requested_stage(self):
        arguments = SimpleNamespace(**{key: self.root / key for key in ('baseline', 'reference', 'cache', 'model', 'checks', 'output')})
        command = child_command(arguments, 'optimizer', 'after_swap')
        self.assertEqual(command[0], sys.executable)
        self.assertEqual(command[-4:], ['--stage', 'optimizer', '--phase', 'after_swap'])
        self.assertEqual(command[command.index('--baseline') + 1], str(arguments.baseline))
        self.assertNotIn('--execute', command)

    def test_instrumentation_pauses_on_correct_side_of_atomic_publication(self):
        baseline = self.root / 'baseline/run'
        baseline.mkdir(parents=True)
        identity = {**self.identity, 'parameters': {'iter': 20, 'num_frames': 1}, 'device': 'cpu'}
        history = [{'step': 0, 'losses': [[1.]], 'views': [[[0., 0.]]], 'seconds': 0.}]
        (baseline / 'report.json').write_text(json.dumps({'history': history}))
        seed = tnst_checkpoint.save_checkpoint(baseline, [torch.zeros(1).expand(1, 1, 200, 300, 200)],
                                               np.random.RandomState(2), 0, 0, [], identity)
        plan = {'identity': identity, 'seed_receipt': str(seed.with_suffix('.json')), 'seed_progress': 0,
                'trigger_progress': 1, 'example': 'unit-fixture-not-native-evidence', 'budget_seconds': 10}
        arguments = SimpleNamespace(baseline=baseline.parent, output=self.root / 'probe',
                                    reference=self.root, cache=self.root, model=self.root, checks=self.root)

        def fixture_execute(options, directory):
            variable = torch.ones(1, requires_grad=True)
            derivative, = torch.autograd.grad(variable.square().sum(), variable)
            fields = [derivative.detach().expand(1, 1, 200, 300, 200)]
            tnst_checkpoint.save_checkpoint(directory, fields, np.random.RandomState(2), 0, 1, history, identity)

        for phase in PHASES:
            with self.subTest(phase=phase):
                directory = arguments.output / phase / 'crash/run'
                seed_checkpoint(directory, plan)
                with patch('neural_flow_style.validation.optimizer_recovery.execute', fixture_execute), \
                        patch.object(torch.autograd, 'grad', torch.autograd.grad), \
                        patch.object(tnst_checkpoint, 'save_checkpoint', tnst_checkpoint.save_checkpoint), \
                        patch.object(tnst_checkpoint, '_write_json', tnst_checkpoint._write_json), \
                        patch('neural_flow_style.validation.optimizer_recovery.signal.pause', side_effect=InterruptedError('unit pause')):
                    with self.assertRaisesRegex(InterruptedError, 'unit pause'):
                        optimizer_child(arguments, plan, phase)
                ready = json.loads((directory.parent / 'ready.json').read_text())
                self.assertEqual(ready['gradient_calls'], 1)
                self.assertEqual(ready['phase'], phase)
                published = load_state(directory / 'checkpoint.json', identity)
                self.assertEqual(published['next_step'], 1 if phase == 'after_swap' else 0)
                candidate = load_state(directory / ready['receipt'], identity)
                self.assertEqual(candidate['next_step'], 1)

    def test_budget_stop_or_synthetic_crash_cannot_enter_comparison(self):
        directory = self.root / 'before_swap/crash'
        directory.mkdir(parents=True)
        (directory / 'owner.json').write_text('{}')
        valid = {'complete': True, 'passed': True, 'optimizer_exit': -signal.SIGKILL,
                 'optimizer_reaped': True, 'actual_updates_before_kill': 5}
        for change in ({'optimizer_exit': 1}, {'optimizer_exit': 0}, {'optimizer_reaped': False},
                       {'actual_updates_before_kill': 0}, {'complete': False}):
            (directory / 'report.json').write_text(json.dumps({**valid, **change}))
            with patch('neural_flow_style.validation.optimizer_recovery.admit_owner'), self.assertRaises(ValueError):
                compare_worker(SimpleNamespace(output=self.root), {}, 'before_swap')


if __name__ == '__main__':
    unittest.main()
