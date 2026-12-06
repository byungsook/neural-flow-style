"""Explicit Torch execution profiles; source operators are not historical parity."""
from __future__ import annotations

CORRECTED_PROFILE = 'torch-port-corrected-transport-v1'
SOURCE_PROFILE = 'torch-port-source-operators-v1'
CUBIC_PROFILE = 'torch-port-source-cubic015-v1'
SOURCE_RENDERER_PROFILE = 'torch-port-source-renderer-v1'
GEOMETRY_PRECISION_PROFILE = 'torch-port-geometry-precision-v1'
SOURCE_RENDERER_PROFILES = (SOURCE_RENDERER_PROFILE, GEOMETRY_PRECISION_PROFILE)
CUBIC_PREPROCESSING_PROFILES = (CUBIC_PROFILE, *SOURCE_RENDERER_PROFILES)
PROFILES = (CORRECTED_PROFILE, SOURCE_PROFILE, *CUBIC_PREPROCESSING_PROFILES)


def profile_sources(name: str) -> tuple[str, ...]:
    if name not in PROFILES:
        raise ValueError('Unknown Torch execution profile')
    sources = ('tnst_profiles.py',)
    if name != CORRECTED_PROFILE:
        sources += ('tnst_public_normalize.py', 'tnst_public_smooth.py', 'tnst_public_temporal.py', 'tnst_public_transport.py')
    if name in CUBIC_PREPROCESSING_PROFILES:
        sources += ('tnst_public_resize.py',)
    if name == SOURCE_RENDERER_PROFILE:
        sources += ('tnst_public_camera.py', 'tnst_public_renderer.py')
    if name == GEOMETRY_PRECISION_PROFILE:
        sources += ('tnst_public_camera.py', 'tnst_geometry_precision.py')
    return sources


class TorchProfile:
    def __init__(self, name: str = CORRECTED_PROFILE):
        profile_sources(name)
        self.name = name

    @property
    def adaptations(self) -> list[str]:
        from neural_flow_style.optimization.operations import ADAPTATIONS

        if self.name == CORRECTED_PROFILE:
            return list(ADAPTATIONS)
        resizing = ([ADAPTATIONS[1]] if self.name == SOURCE_PROFILE else
                    ['Explicit skimage 0.15.0 cubic/antialias contract; original library versions were not pinned.',
                     'Ideal half-pixel coordinates, not historical affine-fit or library rounding equivalence.'])
        camera = ('Camera uses source matrix and neighbor/fraction arithmetic, with density clipped before rotation.'
                  if self.name == SOURCE_RENDERER_PROFILE else
                  'Camera uses the earlier port gather/matrix arithmetic and post-rotation density clipping.')
        if self.name == GEOMETRY_PRECISION_PROFILE:
            camera = ('Explicit precision adaptation: float64 camera geometry and continuous cell clipping; '
                      'weights cast to field dtype before products; field products/accumulation/absorption stay '
                      'in input dtype; density clipped before rotation only. Not historical float32 rounding.')
        return resizing + [ADAPTATIONS[-1], camera,
                'Source-operator semantics in Torch; no historical runtime/rounding equivalence claimed.']

    @property
    def preprocessing_contract(self) -> str:
        if self.name in CUBIC_PREPROCESSING_PROFILES:
            from neural_flow_style.features.resize import CONTRACT

            return CONTRACT
        return 'torch-trilinear-align-corners-pil-bilinear-uint8-stage-crop'

    def resize_volume(self, field, shape: tuple, device: str):
        if self.name in CUBIC_PREPROCESSING_PROFILES:
            from neural_flow_style.features.resize import resize_volume

            return field if tuple(field.shape[-3:]) == tuple(shape) else resize_volume(field.to(device), shape).cpu()
        from torch.nn import functional

        return functional.interpolate(field, shape, mode='trilinear', align_corners=True)

    @property
    def renderer_metadata(self) -> dict:
        if self.name == GEOMETRY_PRECISION_PROFILE:
            from neural_flow_style.transport.geometry import CONTRACT

            return {'name': 'Torch geometry-precision orthographic cumulative-transmittance proxy',
                    'camera': 'float64 normalized storage ZYX Ry(theta) Rz(phi), continuous cell clipping',
                    'density_clamp': 'before rotation; no post-rotation clamp',
                    'normalization_floor': 1e-12, 'geometry_precision_contract': dict(CONTRACT)}
        if self.name == SOURCE_RENDERER_PROFILE:
            return {'name': 'Torch source-semantic orthographic cumulative-transmittance proxy',
                    'camera': 'direct normalized storage ZYX Ry(theta) Rz(phi), source neighbor/fraction clipping',
                    'density_clamp': 'before rotation; no post-rotation clamp',
                    'normalization_floor': 1e-12}
        return {'name': 'Torch public orthographic cumulative-transmittance proxy',
                'camera': 'normalized storage ZYX Ry(theta) Rz(phi)'}

    def render(self, density, transmit: float, view=None):
        if self.name == GEOMETRY_PRECISION_PROFILE:
            from neural_flow_style.transport.geometry import render
        elif self.name == SOURCE_RENDERER_PROFILE:
            from neural_flow_style.rendering.torch_volume import render
        else:
            from neural_flow_style.optimization.operations import render

        return render(density, transmit, view)

    def deform(self, density, potential, parameters: dict):
        from neural_flow_style.optimization.operations import deform, field_velocity

        if self.name == CORRECTED_PROFILE:
            return deform(density, potential, parameters)
        from neural_flow_style.transport.source_transport import maccormack, semi_lagrangian

        velocity = field_velocity(potential, parameters['w_field'])
        transport = maccormack if parameters['adv_order'] == 2 else semi_lagrangian
        return transport(density, velocity).clamp_min(0)

    def normalize_gradient(self, gradient, sigma: float, levels: int):
        if self.name == CORRECTED_PROFILE:
            from neural_flow_style.transport.primitives import gaussian_smooth, laplacian_normalize

            return laplacian_normalize(gaussian_smooth(gradient, sigma), levels)
        from neural_flow_style.features.normalize import laplacian_normalize
        from neural_flow_style.optimization.smoothing import smooth_gradient

        return laplacian_normalize(smooth_gradient(gradient, sigma), levels)

    def gradient_update(self, gradient, learning_rate: float, sigma: float, levels: int, mask=None):
        update = -float(learning_rate) * self.normalize_gradient(gradient, sigma, levels)
        if mask is not None:
            update *= mask.to(gradient.device)
        return update

    def prepare_masks(self, densities: list, sigma: float, device: str) -> list:
        import torch

        if (not densities or any(value.ndim != 5 or value.shape[:2] != (1, 1)
                                 or value.shape != densities[0].shape for value in densities)):
            raise ValueError('Matching single-frame scalar NCDHW densities required')
        if self.name == CORRECTED_PROFILE:
            from neural_flow_style.transport.primitives import gaussian_smooth

            return [gaussian_smooth(value.to(device), sigma).cpu() for value in densities]
        from neural_flow_style.optimization.smoothing import smooth_mask_frames

        return smooth_mask_frames(densities, sigma, device)

    def average_updates(self, updates: list, velocities: list, window_size: int, device: str, fast: bool = False) -> list:
        import torch

        from neural_flow_style.validation.fast_sequence import validate_option

        validate_option(fast, self.name, device)
        if (type(window_size) is not int or window_size < 1 or window_size % 2 != 1
                or not updates or len(velocities) != len(updates) - 1):
            raise ValueError('Nonempty updates, matching intervals and positive odd window required')
        if self.name != CORRECTED_PROFILE:
            from neural_flow_style.optimization.temporal import ordered_average
            from neural_flow_style.transport.source_transport import maccormack

            if fast:
                from neural_flow_style.transport.compiled_temporal import maccormack

            # Preserve the ordered averaging arithmetic while avoiding a host
            # round trip at every hop of the native sequence's temporal window.
            working = [value.to(device) for value in updates]
            motion = [value.to(device) for value in velocities]
            return [value.cpu() for value in ordered_average(working, motion, window_size, maccormack)]
        from neural_flow_style.transport.operators import maccormack

        aligned = []
        radius = (window_size - 1) // 2
        for target in range(len(updates)):
            start, end = max(0, target - radius), min(len(updates), target + radius + 1)
            total = torch.zeros_like(updates[target], device=device)
            for source_frame in range(start, end):
                value = updates[source_frame].to(device)
                if source_frame < target:
                    for interval in range(source_frame, target):
                        value = maccormack(value, velocities[interval].to(device))
                elif source_frame > target:
                    for interval in reversed(range(target, source_frame)):
                        value = maccormack(value, -velocities[interval].to(device))
                total += value / (end - start)
            aligned.append(total.cpu())
        return aligned


def apply_updates(potentials: list, aligned: list, masks: list, use_mask: bool) -> list:
    if not potentials or len(aligned) != len(potentials) or len(masks) != len(potentials):
        raise ValueError('Matching nonempty potential, aligned update and mask sequences required')
    # Apply support cleanup one frame at a time: retaining both complete
    # unmasked and masked native sequences doubles the intermediate host data.
    fields = []
    for potential, update, mask in zip(potentials, aligned, masks):
        field = potential + update
        fields.append(field * mask.ceil() if use_mask else field)
    return fields
