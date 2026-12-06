"""Prepare an isolated optional runtime from its packaged uv project and lock."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from neural_flow_style.paths import RESOURCE_ROOT, ROOT


def prepare(name: str, output: Path, uv: str = 'uv', execute: bool = False) -> dict:
    project = RESOURCE_ROOT / 'environments' / name
    if name not in ('mitsuba', 'render', 'simulation', 'sph', 'feature-export'):
        raise ValueError('Unknown optional runtime')
    command = [uv, 'sync', '--locked', '--no-dev', '--project', str(project)]
    result = {'runtime': name, 'environment': str(output.resolve()),
              'python': str(output.resolve() / 'bin/python'), 'command': command, 'complete': False}
    if execute:
        if shutil.which(uv) is None:
            raise RuntimeError('Install the standalone uv executable first')
        subprocess.run(command, env=dict(os.environ, UV_PROJECT_ENVIRONMENT=str(output.resolve())),
                       check=True, timeout=7200)
        result['complete'] = True
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare',))
    parser.add_argument('runtime', choices=('mitsuba', 'render', 'simulation', 'sph', 'feature-export'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--uv', default='uv')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    output = args.output or ROOT / 'work/runtimes' / args.runtime
    print(json.dumps(prepare(args.runtime, output, args.uv, args.execute), indent=2))
