"""Independent scalar reconstruction and derivatives of the LNST port."""
import itertools
import math
import unittest

import numpy as np
import torch

from neural_flow_style.particles.reconstruction import particle_to_grid, weighted_particle_to_grid


def reference(positions, domain, resolution, radius, neighbors, attributes=None, density=None, average=False):
    dimensions = len(domain)
    channels = 1 if attributes is None else attributes.shape[-1]
    result = np.zeros((positions.shape[0], *resolution, channels))
    normalization = np.zeros((positions.shape[0], *resolution, 1))
    h = 4 * radius
    sigma = 40 / (7 * math.pi * h ** 2) if dimensions == 2 else 8 / (math.pi * h ** 3)
    for batch, particles in enumerate(positions):
        for index, normalized in enumerate(particles):
            physical = normalized * np.array(domain)
            if (physical < 0).any() or (physical >= domain).any():
                continue
            cell = domain[0] / resolution[0]
            base = np.floor(physical / cell).astype(int)
            for offset in itertools.product(range(-neighbors, neighbors + 1), repeat=dimensions):
                location = base + offset
                if (location < 0).any() or (location >= resolution).any():
                    continue
                q = np.linalg.norm(physical - (location + .5) * cell) / h
                if q > 1:
                    continue
                weight = sigma * (6 * (q ** 3 - q ** 2) + 1 if q <= .5 else 2 * (1 - q) ** 3)
                target = (batch, *location)
                if average:
                    result[target] += weight * attributes[batch, index]
                    normalization[target] += weight
                elif attributes is None:
                    result[target] += weight * .8 * (2 * radius) ** dimensions * 1000
                else:
                    factor = 1 if density is None else 1000 / density[batch, index]
                    result[target] += weight * .8 * (2 * radius) ** dimensions * factor * attributes[batch, index]
    if average:
        result = np.where(normalization > 1e-6, result / np.maximum(normalization, 1e-6), result)
    return np.flip(np.moveaxis(result, -1, 1), -2).copy()


class ParticleReconstructionTests(unittest.TestCase):
    def test_scalar_reference_density_color_and_average_2d_3d(self):
        for dimensions in (2, 3):
            generator = np.random.default_rng(717 + dimensions)
            points = generator.uniform(.12, .88, (2, 4, dimensions))
            attributes = generator.uniform(-.3, .8, (2, 4, 3))
            density = generator.uniform(500, 1500, (2, 4, 1))
            domain, resolution, radius = (1.,) * dimensions, (5,) * dimensions, .08
            p, a, d = (torch.tensor(x, dtype=torch.float64) for x in (points, attributes, density))
            options = dict(domain=domain, resolution=resolution, radius=radius, neighbors=2)
            for mode in ('density', 'color', 'color-density', 'average'):
                with self.subTest(dimensions=dimensions, mode=mode):
                    value = (weighted_particle_to_grid(p, a, **options) if mode == 'average' else
                        particle_to_grid(p, attributes=None if mode == 'density' else a,
                            particle_density=d if mode == 'color-density' else None, **options))
                    expected = reference(points, domain, resolution, radius, 2,
                        None if mode == 'density' else attributes, density if mode == 'color-density' else None,
                        mode == 'average')
                    np.testing.assert_allclose(value.numpy(), expected, rtol=1e-12, atol=1e-12)

    def test_position_attribute_gradients(self):
        for dimensions in (2, 3):
            points = torch.tensor([[[.37] * dimensions, [.64] * dimensions]], dtype=torch.float64, requires_grad=True)
            attributes = torch.tensor([[[.31, .69], [.53, .27]]], dtype=torch.float64, requires_grad=True)
            options = dict(domain=(1.,) * dimensions, resolution=(4,) * dimensions, radius=.1, neighbors=2)
            for function in (lambda p, a: particle_to_grid(p, attributes=a, **options),
                             lambda p, a: weighted_particle_to_grid(p, a, **options)):
                self.assertTrue(torch.autograd.gradcheck(function, (points, attributes), atol=2e-5, rtol=2e-4))

    def test_boundaries_do_not_wrap_and_invalid_particle_is_discarded(self):
        points = torch.tensor([[[.01, .01], [-.1, .5], [1., .5]]], dtype=torch.float64, requires_grad=True)
        result = particle_to_grid(points, (1., 1.), (8, 8), .03, neighbors=2)
        self.assertTrue(torch.all(result[..., :4, 4:] == 0))
        result.sum().backward()
        self.assertTrue(torch.isfinite(points.grad).all())
        self.assertTrue(torch.all(points.grad[:, 1:] == 0))

    def test_particle_clipping_is_explicit(self):
        points = torch.tensor([[[-.2, .5]]], dtype=torch.float64)
        self.assertEqual(float(particle_to_grid(points, (1., 1.), (8, 8), .1).sum()), 0)
        self.assertGreater(float(particle_to_grid(points, (1., 1.), (8, 8), .1, clip=True).sum()), 0)

    def test_y_flip_places_up_particle_near_image_top(self):
        points = torch.tensor([[[.87, .5]]], dtype=torch.float64)
        value = particle_to_grid(points, (1., 1.), (8, 8), .03)
        self.assertGreater(float(value[..., :4, :].sum()), 0)
        self.assertEqual(float(value[..., 4:, :].sum()), 0)

    def test_empty_grid_and_zero_distance_derivatives_are_finite(self):
        points = torch.tensor([[[.375, .375]]], dtype=torch.float64, requires_grad=True)
        value = weighted_particle_to_grid(points, torch.ones(1, 1, 1, dtype=torch.float64),
                                         (1., 1.), (4, 4), .03)
        value.sum().backward()
        self.assertTrue(torch.isfinite(points.grad).all())
        self.assertTrue(torch.all(value[value == 0] == 0))

    def test_geometry_and_density_contract_rejects_invalid_input(self):
        p = torch.full((1, 2, 2), .5)
        for domain, resolution in [((1., 2.), (8, 8)), ((1.,), (8,)), ((1., 1.), (8, 0))]:
            with self.assertRaises(ValueError):
                particle_to_grid(p, domain, resolution, .1)
        with self.assertRaises(ValueError):
            particle_to_grid(p, (1., 1.), (8, 8), .1, attributes=torch.ones(1, 2, 3),
                             particle_density=torch.zeros(1, 2, 1))


if __name__ == '__main__':
    unittest.main()
