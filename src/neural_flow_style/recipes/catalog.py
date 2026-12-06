"""Resolve public TNST recipes without importing numerical dependencies."""
from __future__ import annotations
from neural_flow_style.paths import RESOURCE_ROOT, BUNDLED_REFERENCE

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import shlex

from neural_flow_style.paths import ROOT
CATALOG = RESOURCE_ROOT / 'configs/tnst-examples-v1.json'
REVISION = 'b07735e8c51fb92918969143cdf94f86ae374626'
SUITES = ('semantic', 'style', 'sequence', 'parameters')


def load_catalog(path: Path = CATALOG) -> dict:
    catalog = json.loads(path.read_text())
    if catalog['schema_version'] != 1 or catalog['reference_revision'] != REVISION:
        raise ValueError('Unsupported TNST catalog identity')
    names = [example['name'] for example in catalog['examples']]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate TNST example name')
    for example in catalog['examples']:
        if example['suite'] not in SUITES:
            raise ValueError('Unknown TNST suite')
        if set(example['overrides']) - set(catalog['defaults']):
            raise ValueError('Unknown TNST override')
    return catalog


def resolve_example(name: str, catalog: dict | None = None) -> dict:
    catalog = load_catalog() if catalog is None else catalog
    matches = [example for example in catalog['examples'] if example['name'] == name]
    if len(matches) != 1:
        raise ValueError(f'Unknown or ambiguous TNST example: {name}')
    example = matches[0]
    parameters = {**catalog['defaults'], **example['overrides'], 'tag': name}
    return copy.deepcopy({
        'name': name, 'suite': example['suite'], 'status': 'specified_not_executed',
        'reference_revision': catalog['reference_revision'], 'dataset': catalog['dataset'],
        'parameters': parameters, 'notes': example.get('notes', ''),
    })


def select_sequence_frames(example: dict, start: int | None, stop: int | None) -> dict:
    """Select the complete native smoke sequence without changing the source catalog."""
    if start is None and stop is None:
        return example
    if example['suite'] != 'sequence':
        raise ValueError('Frame selection requires a sequence recipe')
    start, stop = (0 if start is None else start), (120 if stop is None else stop)
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= 120:
        raise ValueError('Select a nonempty native sequence range within frames 0–119')
    result = copy.deepcopy(example)
    result['parameters'].update(target_frame=start, num_frames=stop - start)
    return result


def source_defaults(path: Path) -> dict:
    result = {}
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != 'add_argument' or not node.args:
            continue
        name = ast.literal_eval(node.args[0]).removeprefix('--')
        for keyword in node.keywords:
            if keyword.arg == 'default':
                result[name] = ast.literal_eval(keyword.value)
    return result


def source_recipes(path: Path, include_commented: bool) -> dict:
    recipes = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith('REM '):
            if not include_commented:
                continue
            line = line[4:]
        tokens = shlex.split(line)
        if len(tokens) < 2 or tokens[:2] not in (['python', 'styler.py'], ['python3', 'styler.py']):
            continue
        options = {}
        remaining = iter(tokens[2:])
        for token in remaining:
            if not token.startswith('--'):
                raise ValueError('Unexpected recipe token')
            name, separator, value = token[2:].partition('=')
            options[name] = value if separator else next(remaining)
        tag = options.pop('tag')
        if tag in recipes:
            raise ValueError('Duplicate reference tag')
        recipes[tag] = options
    return recipes


def audit_reference(reference: Path | None = None, catalog: dict | None = None) -> dict:
    from neural_flow_style.paths import BUNDLED_REFERENCE
    from neural_flow_style.resources import audit_bundle

    if reference is None or reference.resolve() == BUNDLED_REFERENCE.resolve():
        return audit_bundle()
    catalog = load_catalog() if catalog is None else catalog
    checks = {}
    for name, expected in catalog['source_sha256'].items():
        source = reference / name
        checks['source:' + name] = source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest() == expected
    if not all(checks.values()):
        return {'passed': False, 'checks': checks, 'scope': 'pinned recipe source identity'}
    defaults = source_defaults(reference / 'styler.py')
    checks['defaults'] = all(defaults.get(key) == value for key, value in catalog['defaults'].items())
    for filename, include_commented in (('run.sh', False), ('run.bat', True)):
        recipes = source_recipes(reference / filename, include_commented)
        selected = [example for example in catalog['examples'] if include_commented or example['suite'] != 'parameters']
        checks[filename + ':coverage'] = set(recipes) == {example['name'] for example in selected}
        for example in selected:
            options = recipes.get(example['name'], {})
            resolved = dict(defaults)
            for key, value in options.items():
                previous = defaults.get(key)
                if isinstance(previous, bool):
                    resolved[key] = value.lower() == 'true'
                elif isinstance(previous, (int, float)):
                    resolved[key] = type(previous)(value)
                else:
                    resolved[key] = value
            actual = resolve_example(example['name'], catalog)['parameters']
            checks[filename + ':' + example['name']] = all(resolved.get(key) == value for key, value in actual.items() if key != 'tag')
    return {'passed': all(checks.values()), 'checks': checks,
            'scope': 'recipe/default identity only; no runtime reproduction claim',
            'reference_revision': catalog['reference_revision']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    listing = commands.add_parser('list')
    listing.add_argument('--suite', choices=SUITES)
    showing = commands.add_parser('show')
    showing.add_argument('name')
    audit = commands.add_parser('audit', aliases=['audit-reference'])
    audit.add_argument('--reference', type=Path, default=BUNDLED_REFERENCE,
                       help='Bundled resources by default; optionally audit a pinned historical checkout')
    arguments = parser.parse_args()
    catalog = load_catalog()
    if arguments.command == 'list':
        for example in catalog['examples']:
            if arguments.suite is None or arguments.suite == example['suite']:
                print(f"{example['name']:12} {example['suite']:12} specified_not_executed")
    elif arguments.command == 'show':
        print(json.dumps(resolve_example(arguments.name, catalog), indent=2))
    else:
        report = audit_reference(arguments.reference, catalog)
        print(json.dumps(report, indent=2))
        if not report['passed']:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
