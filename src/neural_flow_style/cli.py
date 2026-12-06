"""Stable commands for humans and coding agents; numerical imports remain lazy."""
from __future__ import annotations

import argparse
import importlib
import json
import sys

from neural_flow_style import __version__
from neural_flow_style.paths import RESOURCE_ROOT, ROOT

COMMANDS = {
    'enst': 'neural_flow_style.workflows.enst',
    'vnca': 'neural_flow_style.workflows.vnca',
    'lnst': 'neural_flow_style.workflows.lnst',
    'foam': 'neural_flow_style.workflows.foam',
    'lava': 'neural_flow_style.workflows.lava',
    'stylize': 'neural_flow_style.workflows.stylize',
    'recipes': 'neural_flow_style.recipes.catalog',
    'setup': 'neural_flow_style.environment.setup',
    'runtime': 'neural_flow_style.environment.runtime',
    'assets': 'neural_flow_style.environment.assets',
    'scene-build': 'neural_flow_style.simulation.build',
    'scene-generate': 'neural_flow_style.simulation.generate',
    'cache-import': 'neural_flow_style.data.cache',
    'check': 'neural_flow_style.validation.transport',
    'test': 'neural_flow_style.validation.tests',
    'render': 'neural_flow_style.rendering.scene',
    'render-sequence': 'neural_flow_style.rendering.volume_sequence',
    'render-orbit': 'neural_flow_style.rendering.volume_orbit',
    'render-chocolate': 'neural_flow_style.presentation.chocolate',
    'export': 'neural_flow_style.data.export',
    'suite': 'neural_flow_style.workflows.suite',
}


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ('scene', 'cache') and len(argv) > 1:
        argv[:2] = [argv[0] + '-' + argv[1]]
    if argv and argv[0] in COMMANDS:
        command = argv.pop(0)
        if command == 'render' and (not argv or argv[0] not in ('prepare', 'render')):
            argv.insert(0, 'render')
        if command in ('check', 'suite') and not any(
                argument == '--profile' or argument.startswith('--profile=') for argument in argv):
            argv += ['--profile', 'torch-port-geometry-precision-v1']
        if command == 'check' and not any(
                argument == '--device' or argument.startswith('--device=') for argument in argv):
            argv += ['--device', 'cuda']
        previous = sys.argv
        try:
            sys.argv = ['nfs ' + command, *argv]
            importlib.import_module(COMMANDS[command]).main()
        finally:
            sys.argv = previous
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', action='version', version=__version__)
    parser.add_argument('command', nargs='?', choices=(*COMMANDS, 'info', 'status'))
    parser.add_argument('path', nargs='?', help='Run directory for status')
    args = parser.parse_args(argv)
    if args.command == 'info':
        from neural_flow_style.resources import audit_bundle
        print(json.dumps({'version': __version__, 'workspace': str(ROOT), 'resources': str(RESOURCE_ROOT),
                          'commands': list(COMMANDS), 'bundle': audit_bundle()}, indent=2))
    elif args.command == 'status':
        from neural_flow_style.runtime.status import status
        if args.path is None:
            parser.error('status requires a run directory')
        print(json.dumps(status(args.path), indent=2))
    else:
        parser.print_help()
