"""Download and export the official VGG19 asset without installing TF in Torch."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import urllib.request

from neural_flow_style.features.export import digest
from neural_flow_style.features.vgg_constants import ARCHIVE_SHA256, CHECKPOINT_SHA256, URL
from neural_flow_style.paths import ROOT, worker_environment


def prepare(output: Path, checkpoint: Path | None, python: Path) -> dict:
    if not python.is_file():
        raise ValueError('Select --export-python from an isolated TensorFlow environment; see docs/LNST.md')
    output.mkdir(parents=True, exist_ok=False)
    download = None
    if checkpoint is None:
        checkpoint = output / 'vgg_19.ckpt'
        class Stream:
            def __init__(self, response):
                self.response, self.sha = response, hashlib.sha256()
            def read(self, size=-1):
                data = self.response.read(size)
                self.sha.update(data)
                return data
        with urllib.request.urlopen(URL, timeout=120) as response:
            stream = Stream(response)
            with tarfile.open(fileobj=stream, mode='r|gz') as archive:
                for member in archive:
                    if member.name in ('vgg_19.ckpt', './vgg_19.ckpt'):
                        with archive.extractfile(member) as source, checkpoint.open('xb') as destination:
                            while block := source.read(1024 * 1024):
                                destination.write(block)
            while stream.read(1024 * 1024):
                pass
        if stream.sha.hexdigest() != ARCHIVE_SHA256:
            raise ValueError('Official VGG19 download hash mismatch')
        download = dict(url=URL, sha256=stream.sha.hexdigest())
    if digest(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError('Official VGG19 checkpoint hash mismatch')
    command = [str(python.resolve()), '-m', 'neural_flow_style.features.vgg_export',
               '--checkpoint', str(checkpoint.resolve()), '--output', str(output / 'model')]
    from neural_flow_style.runtime.linux import GIB, run_job
    from neural_flow_style.diagnostics.examples import admit_owner
    environment = worker_environment()
    command = ['/usr/bin/env', 'PYTHONPATH=' + environment['PYTHONPATH'], 'CUDA_VISIBLE_DEVICES=',
               'TF_NUM_INTRAOP_THREADS=2', 'TF_NUM_INTEROP_THREADS=1', *command]
    owner = run_job(command, output / 'export.log', timeout=300, cap=None, reserve=8 * GIB, cwd=ROOT, cpu_cores=2)
    (output / 'owner.json').write_text(json.dumps(owner, indent=2) + '\n')
    admit_owner(owner, True)
    report = dict(complete=True, network='vgg19', download=download,
        checkpoint_sha256=CHECKPOINT_SHA256, model=str((output / 'model').resolve()),
        model_manifest_sha256=digest(output / 'model/model.json'))
    (output / 'assets.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
