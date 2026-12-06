import unittest

import numpy as np
import torch

from neural_flow_style.particles.sampling import advect_particles, grid_to_particles
from neural_flow_style.simulation.resimulation import advance_billowy_particles


class ParticleSamplingTests(unittest.TestCase):
    def test_affine_fields_preserve_physical_y_up_and_cell_centers(self):
        z, y, x = torch.meshgrid(*(torch.arange(n, dtype=torch.float64) for n in (8, 10, 12)), indexing='ij')
        field = (2 * (z + .5) / 8 + 3 * (1 - (y + .5) / 10) - 4 * (x + .5) / 12)[None, None]
        p = torch.tensor([[.4, .45, .6], [.6, .65, .35]], dtype=torch.float64, requires_grad=True)
        result = grid_to_particles(field, p)
        torch.testing.assert_close(result[:, 0], 2 * p[:, 0] + 3 * p[:, 1] - 4 * p[:, 2])
        result.sum().backward()
        torch.testing.assert_close(p.grad, p.new_tensor([2., 3., -4.]).expand_as(p))

    def test_constant_velocity_uses_original_timestep_and_component_order(self):
        velocity = torch.tensor([.04, -.06, .02], dtype=torch.float64)[None, :, None, None, None].expand(1, 3, 8, 8, 8)
        p = torch.tensor([[.45, .55, .35]], dtype=torch.float64)
        torch.testing.assert_close(advect_particles(p, velocity), p + p.new_tensor([.01, .03, .02]))

    def test_billowy_mac_substeps_use_physical_axes_and_stage_lengths(self):
        mac = np.zeros((2, 8, 10, 12, 3), dtype=np.float32)
        x = np.arange(12, dtype=np.float32)
        mac[0, ..., 0] = .8 * x
        mac[1, ..., 0] = -.4 * x
        mac[:, ..., 1] = 1.2
        mac[:, ..., 2] = -.4
        dt = [.08, .125]
        p = torch.tensor([[.45, .55, .35]])
        expected = p + p.new_tensor([-.4 * sum(dt) / 8, 1.2 * sum(dt) / 10, 0])
        for rate, duration in zip((.8, -.4), dt, strict=True):
            step = rate * duration
            expected[:, 2] *= 1 + step + step**2 / 2 + step**3 / 6 + step**4 / 24
        torch.testing.assert_close(advance_billowy_particles(p, mac, dt), expected, atol=2e-7, rtol=0)

    def test_constant_boundary_replication_and_joint_derivative(self):
        grid = torch.full((1, 1, 6, 6, 6), .75, dtype=torch.float64)
        p = torch.tensor([[-.2, .5, 1.2]], dtype=torch.float64)
        torch.testing.assert_close(grid_to_particles(grid, p), torch.tensor([[.75]], dtype=torch.float64))
        grid = torch.rand(1, 1, 6, 6, 6, dtype=torch.float64, requires_grad=True)
        p = torch.tensor([[.45, .55, .35]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(grid_to_particles, (grid, p), fast_mode=True))


if __name__ == '__main__':
    unittest.main()
