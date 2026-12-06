"""Verify the licensed source and recipe resources shipped with the package."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from neural_flow_style.paths import BUNDLED_REFERENCE, RESOURCE_ROOT


def audit_bundle(reference: Path = BUNDLED_REFERENCE) -> dict:
    manifest_path = reference / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema_version') != 1:
        raise ValueError('Unsupported bundled resource manifest')
    checks = {}
    for name, expected in manifest['files_sha256'].items():
        path = RESOURCE_ROOT / name
        if not path.resolve().is_relative_to(RESOURCE_ROOT.resolve()):
            raise ValueError('Resource path escapes the package')
        checks[name] = path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected
    return {'passed': all(checks.values()), 'checks': checks,
            'reference_revision': manifest['source_revision'],
            'scope': 'Bundled licensed source and recipe identity; no runtime qualification claim'}
