"""Installed resources, workspace outputs and stable source identity names."""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
RESOURCE_ROOT = PACKAGE_ROOT / 'resources'
# User outputs belong to the working directory, never inside site-packages.
ROOT = Path(os.environ.get('NFS_WORKSPACE', Path.cwd())).resolve()
BUNDLED_REFERENCE = RESOURCE_ROOT / 'reference'

SOURCE_MODULES = {'baseline_features.py': 'neural_flow_style.features.preprocessing', 'baseline_ops.py': 'neural_flow_style.transport.primitives', 'check_tnst_camera.py': 'neural_flow_style.validation.camera', 'check_tnst_checkpoint_crash.py': 'neural_flow_style.validation.checkpoint_crash', 'check_tnst_native_chain.py': 'neural_flow_style.validation.native_chain', 'check_tnst_optimizer_recovery.py': 'neural_flow_style.validation.optimizer_recovery', 'check_tnst_public_normalize.py': 'neural_flow_style.validation.public_normalize', 'check_tnst_public_resize.py': 'neural_flow_style.validation.public_resize', 'check_tnst_public_smooth.py': 'neural_flow_style.validation.public_smooth', 'check_tnst_public_temporal.py': 'neural_flow_style.validation.public_temporal', 'check_tnst_public_transport.py': 'neural_flow_style.validation.public_transport', 'check_tnst_torch.py': 'neural_flow_style.validation.torch', 'check_tnst_transport.py': 'neural_flow_style.validation.transport', 'check_tnst_view_schedule.py': 'neural_flow_style.validation.view_schedule', 'compare_tnst_examples.py': 'neural_flow_style.diagnostics.examples', 'compare_tnst_temporal.py': 'neural_flow_style.diagnostics.temporal', 'diagnose_tnst_extinction.py': 'neural_flow_style.diagnostics.extinction', 'diagnose_tnst_gradient_aggregation.py': 'neural_flow_style.diagnostics.gradient_aggregation', 'diagnose_tnst_native_derivative.py': 'neural_flow_style.diagnostics.native_derivative', 'diagnose_tnst_semantic_previews.py': 'neural_flow_style.diagnostics.semantic_previews', 'export_tnst_inception.py': 'neural_flow_style.features.export', 'export_tnst_result.py': 'neural_flow_style.data.export', 'generate_tnst_source.py': 'neural_flow_style.simulation.generate', 'inspect_tnst_sequence.py': 'neural_flow_style.diagnostics.sequence', 'inspect_tnst_temporal_comparison.py': 'neural_flow_style.diagnostics.temporal_comparison', 'inspect_tnst_trajectory.py': 'neural_flow_style.diagnostics.trajectory', 'lnst_linux_job_v2.py': 'neural_flow_style.runtime.linux', 'read_tnst_native_chain.py': 'neural_flow_style.diagnostics.native_chain', 'read_tnst_source_renderer_chain.py': 'neural_flow_style.diagnostics.source_renderer_chain', 'render_tnst_presentation.py': 'neural_flow_style.presentation.render', 'render_tnst_reference_gallery.py': 'neural_flow_style.presentation.gallery', 'render_tnst_teaser.py': 'neural_flow_style.rendering.scene', 'render_tnst_views.py': 'neural_flow_style.rendering.views', 'run_tnst_example.py': 'neural_flow_style.optimization.torch', 'run_tnst_mitsuba.py': 'neural_flow_style.optimization.mitsuba', 'run_tnst_suite.py': 'neural_flow_style.workflows.suite', 'run_tnst_tests.py': 'neural_flow_style.validation.tests', 'setup_tnst_reproduction.py': 'neural_flow_style.environment.setup', 'setup_tnst_source.py': 'neural_flow_style.simulation.build', 'tnst.py': 'neural_flow_style.workflows.stylize', 'tnst_checkpoint.py': 'neural_flow_style.optimization.checkpoint', 'tnst_example_ops.py': 'neural_flow_style.optimization.operations', 'tnst_example_specs.py': 'neural_flow_style.recipes.catalog', 'tnst_footprint_ops.py': 'neural_flow_style.transport.footprint', 'tnst_geometry_precision.py': 'neural_flow_style.transport.geometry', 'tnst_graphdef.py': 'neural_flow_style.features.graphdef', 'tnst_inception.py': 'neural_flow_style.features.inception', 'tnst_mitsuba_renderer.py': 'neural_flow_style.rendering.mitsuba', 'tnst_ops.py': 'neural_flow_style.transport.operators', 'tnst_profiles.py': 'neural_flow_style.transport.profiles', 'tnst_public_camera.py': 'neural_flow_style.rendering.source_camera', 'tnst_public_normalize.py': 'neural_flow_style.features.normalize', 'tnst_public_renderer.py': 'neural_flow_style.rendering.torch_volume', 'tnst_public_resize.py': 'neural_flow_style.features.resize', 'tnst_public_smooth.py': 'neural_flow_style.optimization.smoothing', 'tnst_public_temporal.py': 'neural_flow_style.optimization.temporal', 'tnst_public_transport.py': 'neural_flow_style.transport.source_transport', 'tnst_source_cache.py': 'neural_flow_style.data.cache', 'tnst_source_provenance.py': 'neural_flow_style.data.provenance'}

SOURCE_MODULES.update({'paths.py': 'neural_flow_style.paths', 'resources.py': 'neural_flow_style.resources',
                       'styles.py': 'neural_flow_style.scenes.styles',
                       'style_assets.py': 'neural_flow_style.environment.styles'})


def source_file(name: str) -> Path:
    """Resolve stable historical identity labels to their v2 module sources."""
    module = SOURCE_MODULES[name.removeprefix('scripts/')]
    return PACKAGE_ROOT.parent / Path(module.replace('.', '/')).with_suffix('.py')


def module_name(path: Path) -> str:
    relative = path.resolve().relative_to(PACKAGE_ROOT)
    return 'neural_flow_style.' + '.'.join(relative.with_suffix('').parts)


def worker_environment() -> dict[str, str]:
    """Expose this installed package to dependency-only optional runtimes."""
    environment = dict(os.environ)
    existing = environment.get('PYTHONPATH', '')
    environment['PYTHONPATH'] = os.pathsep.join(
        [str(PACKAGE_ROOT.parent), *([existing] if existing else [])])
    environment['NFS_WORKSPACE'] = str(ROOT)
    return environment
