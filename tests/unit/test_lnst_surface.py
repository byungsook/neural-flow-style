import unittest

import torch

from neural_flow_style.particles.surface import surface_mesh, validate_closed


def fields():
    z, y, x = torch.meshgrid(*(torch.linspace(.025, .975, 20, dtype=torch.float64) for _ in range(3)), indexing='ij')
    density = (1.1 - ((x - .47).square() + (y - .51).square() + (z - .53).square()) * 12)[None, None]
    color = torch.stack((x, y, z))[None]
    return density, color


class SurfaceTests(unittest.TestCase):
    def test_welded_closed_outward_surface(self):
        density, color = fields()
        mesh = surface_mesh(density, color, (1., 1., 1.), .45)
        self.assertTrue(validate_closed(mesh)['closed'])
        center = torch.tensor([.47, .49, .53])  # input Y down -> world Y up
        points = mesh['vertices'][mesh['faces']]
        normals = torch.linalg.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        self.assertTrue(((normals * (points.mean(1) - center)).sum(-1) > 0).all())
        torch.testing.assert_close(mesh['color'][:, 0], mesh['vertices'][:, 0])
        torch.testing.assert_close(mesh['color'][:, 1], 1 - mesh['vertices'][:, 1])
        torch.testing.assert_close(mesh['color'][:, 2], mesh['vertices'][:, 2])
        torch.testing.assert_close(mesh['normals'].norm(dim=-1), torch.ones(len(mesh['vertices']), dtype=torch.float64))

    def test_edge_color_and_normal_local_derivative(self):
        density, color = fields()
        generator = torch.Generator().manual_seed(790)
        direction = torch.randn(density.shape, generator=generator, dtype=torch.float64) * .003
        variable = torch.tensor(.01, dtype=torch.float64, requires_grad=True)
        def evaluate(value):
            mesh = surface_mesh(density + value * direction, color, (1., 1., 1.))
            return mesh, (mesh['vertices'].square().sum() + mesh['color'].square().sum()
                          + (mesh['normals'] * mesh['vertices']).sum())
        mesh, loss = evaluate(variable)
        derivative, = torch.autograd.grad(loss, variable)
        plus, upper = evaluate(variable.detach() + 1e-4)
        minus, lower = evaluate(variable.detach() - 1e-4)
        self.assertEqual(mesh['topology_sha256'], plus['topology_sha256'])
        self.assertEqual(mesh['topology_sha256'], minus['topology_sha256'])
        torch.testing.assert_close(derivative, (upper - lower) / 2e-4, rtol=1e-5, atol=1e-7)

    def test_float32_near_node_winding_is_topological(self):
        density = torch.zeros((1, 1, 5, 5, 5))
        color = torch.ones((1, 3, 5, 5, 5)) * .4
        density[0, 0, 2, 2, 2] = .45000002
        tiny = surface_mesh(density, color, (1., 1., 1.), .45)
        self.assertTrue(validate_closed(tiny)['closed'])
        density[0, 0, 2, 2, 2] = .65
        larger = surface_mesh(density, color, (1., 1., 1.), .45)
        self.assertEqual(tiny['topology_sha256'], larger['topology_sha256'])

    def test_open_boundary_and_empty_surface_rejected(self):
        density, color = fields()
        with self.assertRaisesRegex(ValueError, 'boundary'):
            surface_mesh(torch.ones_like(density), color, (1., 1., 1.))
        with self.assertRaisesRegex(ValueError, 'No liquid'):
            surface_mesh(torch.zeros_like(density), color, (1., 1., 1.))
        mesh = surface_mesh(density, color, (1., 1., 1.))
        mesh['faces'] = mesh['faces'][1:]
        with self.assertRaisesRegex(ValueError, 'open'):
            validate_closed(mesh)


if __name__ == '__main__':
    unittest.main()
