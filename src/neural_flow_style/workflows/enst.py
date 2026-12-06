"""ENST volumetric stylization commands (direct optimization & feed-forward 3D CNN)."""
from __future__ import annotations

import argparse
import importlib
import sys

STAGE_GROUPS = {
    'Core workflow': {
        'weights': 'neural_flow_style.environment.enst',
        'train': 'neural_flow_style.optimization.enst_training',
        'fig11-train': 'neural_flow_style.reproductions.enst_fig11_density_cnn',
        'dark-matter-train': 'neural_flow_style.reproductions.enst_dark_matter_512',
        'optimize': 'neural_flow_style.optimization.enst_direct',
        'fit-views': 'neural_flow_style.optimization.enst_view_fit',
        'infer': 'neural_flow_style.optimization.enst_export',
        'time-inference': 'neural_flow_style.diagnostics.enst_runtime',
        'render': 'neural_flow_style.rendering.enst_final',
        'preview-views': 'neural_flow_style.rendering.enst_preview',
    },
    'Data, scenes and diagnostics': {
        'generate': 'neural_flow_style.simulation.enst',
        'generate-bunny': 'neural_flow_style.simulation.enst_bunny',
        'import-vdb': 'neural_flow_style.data.enst_vdb',
        'paper-targets': 'neural_flow_style.reproductions.enst_paper_targets',
        'prepare-artwork': 'neural_flow_style.workflows.enst_artwork',
        'film-inputs': 'neural_flow_style.rendering.enst_film_inputs',
        'density-compare': 'neural_flow_style.optimization.enst_density_comparison',
        'mitsuba': 'neural_flow_style.optimization.enst_mitsuba',
        'compare': 'neural_flow_style.diagnostics.enst',
        'check': 'neural_flow_style.validation.enst',
    },
}

STAGES = {name: target for group in STAGE_GROUPS.values() for name, target in group.items()}


def _help_epilog() -> str:
    lines = ['Stages by category:']
    for title, mapping in STAGE_GROUPS.items():
        lines.append(f'  {title}:')
        lines.append('    ' + ', '.join(mapping))
    return '\n'.join(lines)


def main():
    argv = sys.argv[1:]
    if argv and argv[0] in STAGES:
        stage, argv = argv[0], argv[1:]
        previous = sys.argv
        try:
            sys.argv = ['nfs enst ' + stage, *argv]
            module, _, entry = STAGES[stage].partition(':')
            getattr(importlib.import_module(module), entry or 'main')()
        finally:
            sys.argv = previous
        return
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=_help_epilog(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('stage', nargs='?', choices=tuple(STAGES), metavar='STAGE')
    parser.print_help()


if __name__ == '__main__':
    main()
