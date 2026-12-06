"""Read run receipts without confusing a saved file with a live process."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess


def status(directory: str | Path) -> dict:
    root = Path(directory).resolve()
    result = {'directory': str(root), 'reports': {}, 'owners': []}
    for name in ('pipeline.json', 'report.json', 'run/report.json', 'progress.json', 'run/progress.json'):
        path = root / name
        if path.is_file():
            result['reports'][name] = json.loads(path.read_text())
    seen: set[Path] = set()
    owner_paths: list[Path] = []
    for candidate in sorted(root.glob('**/owner.json')):
        if candidate not in seen:
            seen.add(candidate)
            owner_paths.append(candidate)
    for sibling in (root.with_name(root.name + '-owner'), root.with_name(root.name + '-owners')):
        if sibling.is_dir():
            for candidate in sorted(sibling.glob('*.json')):
                if candidate not in seen:
                    seen.add(candidate)
                    owner_paths.append(candidate)
    for path in owner_paths:
        owner = json.loads(path.read_text())
        unit = owner.get('unit')
        live = None
        if unit:
            check = subprocess.run(['systemctl', '--user', 'show', str(unit),
                                    '--property=ActiveState', '--property=SubState'],
                                   capture_output=True, text=True, timeout=10)
            live = {'returncode': check.returncode, 'properties': check.stdout.strip()}
        result['owners'].append({'path': str(path), 'receipt': owner, 'current_unit': live})
    return result
