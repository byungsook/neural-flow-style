"""Verify a completed source-generator run before certifying imported TNST caches."""
from __future__ import annotations
from neural_flow_style.paths import source_file

import json
from pathlib import Path

from neural_flow_style.features.export import digest
from neural_flow_style.simulation.generate import successful_owner
from neural_flow_style.simulation.build import BINDING_PATCH_SHA256, MANTA_REVISION
from neural_flow_style.recipes.catalog import ROOT, load_catalog


def verify_receipts(report: dict, owner: dict, build: dict) -> None:
    catalog = load_catalog()
    dataset = catalog['dataset']
    if (report.get('schema_version') != 1 or report.get('complete') is not True
            or report.get('passed') is not True or report.get('probe_complete') is not False
            or report.get('input_kind') != 'simulation' or not successful_owner(owner)):
        raise ValueError('A complete successful source simulation and clean owner receipt are required')
    if report['frames'] != dataset['frames'] or report['grid_xyz'] != dataset['resolution_xyz']:
        raise ValueError('Source generation did not use the full native public dataset')
    if [entry['frame'] for entry in report['saved']] != list(range(dataset['frames'])):
        raise ValueError('Source generation has missing, duplicate or reordered frames')
    reference = report['identity']['reference']
    if (reference['revision'] != MANTA_REVISION
            or reference['generator_sha256'] != catalog['source_sha256'][dataset['generator']]
            or reference.get('compatibility') not in ('none', 'numpy-initialization-return-v1')):
        raise ValueError('Unrecognized simulator/generator source identity')
    expected_patch = BINDING_PATCH_SHA256 if reference['compatibility'] != 'none' else None
    if reference['patch_sha256'] != expected_patch:
        raise ValueError('Unapproved source compatibility patch')
    if (build.get('complete') is not True or build['reference'] != reference
            or build['binary_sha256'] != report['identity']['binary_sha256']
            or any(build['runtime']['other_frameworks'].values())):
        raise ValueError('Source build and generation identities disagree')


def verify_generation(directory: Path, source: Path, start: int, frames: int) -> dict:
    directory = directory.resolve()
    if source.resolve() != directory / 'raw' or start < 0 or frames < 1 or start + frames > 120:
        raise ValueError('Source directory or requested frame interval does not match generation evidence')
    report_path, owner_path = directory / 'report.json', directory / 'owner.json'
    report = json.loads(report_path.read_text())
    owner = json.loads(owner_path.read_text())
    identity = report['identity']
    build_path, build_owner_path = Path(identity['build_report']), Path(identity['build_owner'])
    if digest(build_path) != identity['build_report_sha256'] or digest(build_owner_path) != identity['build_owner_sha256']:
        raise ValueError('Build evidence changed after source generation')
    if not successful_owner(json.loads(build_owner_path.read_text())):
        raise ValueError('Source simulator build owner did not succeed and clean up')
    build = json.loads(build_path.read_text())
    verify_receipts(report, owner, build)
    expected = [build['binary'], report['command'][1], '--data_dir', str(directory / 'raw'), '--num_frames', '120']
    if report['command'] != expected or Path(report['command'][1]).name != 'smoke_gun.py':
        raise ValueError('Generation command contains altered simulation parameters')
    sources = {'generator_wrapper': digest(source_file('generate_tnst_source.py')),
               'source_setup': digest(source_file('setup_tnst_source.py'))}
    if report['source_sha256'] != sources:
        raise ValueError('Source generation wrapper/checker identity changed')
    for frame in range(start, start + frames):
        for field in ('d', 'v') if frame < start + frames - 1 else ('d',):
            if digest(source / field / f'{frame:03d}.npz') != report['saved'][frame][field]['sha256']:
                raise ValueError('Raw source arrays disagree with the generation report')
    return {'directory': str(directory), 'report_sha256': digest(report_path), 'owner_sha256': digest(owner_path),
            'build_report_sha256': identity['build_report_sha256'], 'build_owner_sha256': identity['build_owner_sha256'],
            'generator_sha256': identity['reference']['generator_sha256'],
            'compatibility': identity['reference']['compatibility'], 'patch_sha256': identity['reference']['patch_sha256'],
            'scope': 'Hash-bound execution of the pinned generator and solver sources; not original executable or teaser pixel equivalence'}
