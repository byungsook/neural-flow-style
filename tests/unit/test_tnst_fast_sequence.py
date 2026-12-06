import unittest

import torch

from neural_flow_style.optimization.torch import source_identity
from neural_flow_style.optimization.view_gradients import factorized_view_gradient
from neural_flow_style.recipes.catalog import resolve_example
from neural_flow_style.transport.compiled_temporal import _core, maccormack as compiled
from neural_flow_style.transport.profiles import GEOMETRY_PRECISION_PROFILE, TorchProfile
from neural_flow_style.transport.source_transport import maccormack, normalized_grid
from neural_flow_style.validation.fast_sequence import validate_option
from neural_flow_style.validation.transport import admit_checks, fingerprints
from neural_flow_style.workflows.stylize import parser, build_plan


class FastSequenceTests(unittest.TestCase):
    def test_factored_adjoint_matches_full_chain_and_directional_difference(self):
        generator = torch.Generator().manual_seed(934)
        source = .2 + torch.rand((1, 1, 5, 7, 6), generator=generator, dtype=torch.float64)
        potential = (.001 * torch.randn(source.shape, generator=generator, dtype=torch.float64)).requires_grad_()
        parameters = resolve_example('fire_seq')['parameters']
        profile = TorchProfile(GEOMETRY_PRECISION_PROFILE)
        views = [[-2., -3.], [1., 4.], [3., 6.]]

        def objective(image):
            weights = torch.linspace(.4, 1., image.numel(), dtype=image.dtype).reshape_as(image)
            return (image.square() * weights).mean()

        def loss(value):
            return torch.stack([objective(profile.render(profile.deform(source, value, parameters),
                parameters['transmit'], view)) for view in views]).mean()

        expected, = torch.autograd.grad(loss(potential), potential)
        actual, losses = factorized_view_gradient(source, potential, parameters, views, profile, objective)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(len(losses), 3)
        direction = torch.randn(potential.shape, generator=generator, dtype=torch.float64)
        direction /= direction.norm()
        numeric = (loss(potential + 1e-6 * direction) - loss(potential - 1e-6 * direction)) / 2e-6
        self.assertAlmostEqual(float((actual * direction).sum()), float(numeric.detach()), places=7)
        with self.assertRaises(ValueError):
            factorized_view_gradient(source, potential, parameters, [], profile, objective)

    def test_pure_kernel_preserves_signed_limiter_and_clipped_boundary_semantics(self):
        generator = torch.Generator().manual_seed(438)
        for channels in (1, 3):
            field = torch.randn((1, channels, 4, 6, 5), generator=generator, dtype=torch.float64)
            velocity = torch.randn((1, 3, 4, 6, 5), generator=generator, dtype=torch.float64) * .3
            for sign in (-1, 0, 1):
                actual, corrected = _core(field, velocity * sign, normalized_grid(field))
                torch.testing.assert_close(actual, maccormack(field, velocity * sign), rtol=0, atol=0)
                self.assertTrue(torch.isfinite(corrected).all())

    def test_compilation_is_explicit_and_rejects_cpu(self):
        validate_option(False, 'arbitrary', 'cpu', False)
        validate_option(True, GEOMETRY_PRECISION_PROFILE, 'cuda')
        for profile, device, sequence in ((GEOMETRY_PRECISION_PROFILE, 'cpu', True),
                (GEOMETRY_PRECISION_PROFILE, 'cuda', False), ('other', 'cuda', True)):
            with self.assertRaises(ValueError):
                validate_option(True, profile, device, sequence)
        with self.assertRaises(ValueError):
            validate_option(1, GEOMETRY_PRECISION_PROFILE, 'cuda')
        with self.assertRaises(ValueError):
            compiled(torch.ones(1, 1, 3, 4, 5), torch.zeros(1, 3, 3, 4, 5))

    def test_fast_sources_bind_admission_and_checkpoints(self):
        standard = source_identity(GEOMETRY_PRECISION_PROFILE)
        fast = source_identity(GEOMETRY_PRECISION_PROFILE, True)
        for name in ('transport/compiled_temporal.py', 'optimization/view_gradients.py', 'validation/fast_sequence.py'):
            self.assertNotIn(name, standard)
            self.assertIn(name, fast)
            self.assertIn(name, fingerprints(GEOMETRY_PRECISION_PROFILE, True))
        with self.assertRaisesRegex(ValueError, 'selected fast-sequence'):
            admit_checks({'fast_sequence': True}, GEOMETRY_PRECISION_PROFILE, 'fixture', 'cuda')
        with self.assertRaisesRegex(ValueError, 'compiled temporal'):
            admit_checks({'fast_sequence': True}, GEOMETRY_PRECISION_PROFILE, 'fixture', 'cuda', True)

    def test_cli_forwards_fast_mode_and_rejects_incompatible_workflows(self):
        base = ['--cache', 'outputs/cache', '--model', 'work/model', '--checks', 'outputs/check/report.json',
                '--output', 'outputs/fast-test', '--fast-sequence']
        plan = build_plan(parser().parse_args(['fire_seq', *base, '--frame-start', '0', '--frame-stop', '120']))
        self.assertIn('--fast-sequence', plan['stages'][0]['command'])
        for extra in (['--device', 'cpu'], ['--optimizer', 'mitsuba-full'], ['--initial-trial', 'outputs/trial']):
            with self.assertRaises(ValueError):
                build_plan(parser().parse_args(['fire_seq', *base, *extra]))
        with self.assertRaises(ValueError):
            build_plan(parser().parse_args(['fire', *base]))


if __name__ == '__main__':
    unittest.main()
