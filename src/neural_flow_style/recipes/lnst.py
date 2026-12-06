"""Historical LNST presets and separately authored 3D liquid experiments."""
from __future__ import annotations

SEMANTICS = {'net': ('mixed3b_3x3_bottleneck_pre_relu', 44),
    'square': ('mixed3b_3x3_bottleneck_pre_relu', 65), 'cloud': ('mixed4b_pool_reduce_pre_relu', 6),
    'flower': ('mixed4b_pool_reduce_pre_relu', 16), 'fluffy': ('mixed4b_pool_reduce_pre_relu', 60),
    'ribbon': ('mixed4b_pool_reduce_pre_relu', 38)}
RECIPES = {f'smokegun-{name}': dict(mode='density', appearance='smoke', network='inception',
    content_layer=layer, content_channel=channel, steps=20, lr=.1, temporal_policy='per-frame',
    window_sigma=3., feature_side=300, density_mask_updates=True) for name, (layer, channel) in SEMANTICS.items()}
RECIPES.update({f'smokegun-{name}': dict(mode='density', appearance='smoke', network='inception',
    style=name, steps=20, lr=.1, feature_side=300, window_sigma=3.,
    temporal_policy='per-frame', density_mask_updates=True)
    for name in ('fire', 'volcano', 'seated-nude', 'starry', 'blue_strokes', 'pattern1')})
RECIPES['chocolate'] = dict(mode='position', appearance='liquid', network='inception',
    liquid_preview='silhouette', style='pattern1', lr=.002, steps=20, octaves=2, octave_scale=1.8,
    temporal_policy='per-frame', window_sigma=9., transmit=.2, boundary_margin=0.)
RECIPES['dambreak2d'] = dict(mode='color', appearance='smoke', network='vgg19', style='wave',
    lr=.01, steps=100, octaves=3, octave_scale=1.7, grid_scale=4., temporal_policy='per-frame',
    window_sigma=3., style_layers='conv2_1,conv3_1', layer_weights='.5,.5', tv_weight=.01,
    noise_init=True, style_tiling=2)

# These use the authored FLIP cache, not the original paper's 2D SPH source.
# Keep the two controls separate so color and geometry can be compared directly.
RECIPES['dambreak3d-color'] = dict(mode='color', appearance='liquid', network='vgg19',
    style='wave', lr=.02, steps=100, feature_side=128, transmit=.1,
    temporal_policy='shared', style_layers='conv2_1,conv3_1', layer_weights='.5,.5',
    tv_weight=.01, isovalue=.350123)
RECIPES['dambreak3d-position'] = dict(mode='position', appearance='liquid', network='vgg19',
    style='wave', lr=.0005, steps=40, feature_side=128, transmit=.1,
    position_limit=.025, temporal_policy='shared',
    style_layers='conv2_1,conv3_1', layer_weights='.5,.5', isovalue=.350123)


def apply_recipe(args, explicit):
    if not args.example:
        return args
    for key, value in RECIPES[args.example].items():
        if '--' + key.replace('_', '-') not in explicit:
            setattr(args, key, value)
    if '--style-file' in explicit and '--style' not in explicit:
        args.style = None
    return args
