"""Hash-certified CPU checkpoints with immutable generations and atomic publication.

checkpoint.json is the sole mutable manifest. Data and receipts are flushed before
its atomic replacement; the previous published receipt stays available. Unpublished
files after interruption are harmless orphans. No generation is deleted here.
Legacy checkpoint.pt + checkpoint.json pairs are read-only, with exact identity.
"""
import gzip
import json
import os
from pathlib import Path
import uuid

import numpy as np
import torch

from neural_flow_style.features.preprocessing import sha256


def _write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())


def _receipt_path(directory, name):
    if not isinstance(name, str) or Path(name).name != name or not name.startswith('checkpoint-') or not name.endswith('.json'):
        raise ValueError('invalid checkpoint generation receipt')
    return directory/name


def _verify_receipt(path, identity):
    receipt=json.loads(path.read_text())
    target=path.with_suffix('.pt')
    if receipt['identity']!=identity or receipt['sha256']!=sha256(target):
        raise ValueError('checkpoint source/config identity or hash mismatch')
    return target,receipt


def save_checkpoint(directory, fields, rng, octave, next_step, history, identity, *, compression=False):
    directory=Path(directory)
    manifest_path=directory/'checkpoint.json'
    previous=None
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if manifest.get('format_version')!=2:
            raise ValueError('refusing to overwrite legacy checkpoint; use a new output directory')
        previous=manifest['current']
        _verify_receipt(_receipt_path(directory,previous),identity)
    state=rng.get_state()
    payload=dict(fields=fields, rng_name=state[0],rng_keys=torch.from_numpy(state[1].astype(np.int64)),
                 rng_position=state[2],rng_gaussian=state[3],rng_cached=state[4],
                 octave=octave,next_step=next_step,history=history,identity=identity)
    target=directory/f'checkpoint-{uuid.uuid4().hex}.pt'
    with target.open('xb') as stream:
        if compression:
            with gzip.GzipFile(fileobj=stream, mode='wb', compresslevel=1, mtime=0) as compressed:
                torch.save(payload,compressed)
        else:
            torch.save(payload,stream)
        stream.flush()
        os.fsync(stream.fileno())
    receipt_path=target.with_suffix('.json')
    receipt=dict(sha256=sha256(target),identity=identity,octave=octave,next_step=next_step)
    if compression:
        receipt['compression'] = 'gzip-v1'
    _write_json(receipt_path,receipt)
    temporary=directory/f'checkpoint-manifest-{uuid.uuid4().hex}.tmp'
    _write_json(temporary,dict(format_version=2,current=receipt_path.name,previous=previous))
    os.replace(temporary,manifest_path)
    return target


def load_checkpoint(path, rng, identity):
    path=Path(path)
    if path.name=='checkpoint.json':
        manifest=json.loads(path.read_text())
        if manifest.get('format_version')!=2:
            raise ValueError('legacy checkpoints must be loaded via checkpoint.pt')
        receipt_path=_receipt_path(path.parent,manifest['current'])
    else:
        receipt_path=path.with_suffix('.json')
    path,receipt=_verify_receipt(receipt_path,identity)
    if receipt.get('compression') == 'gzip-v1':
        with gzip.open(path, 'rb') as stream:
            payload=torch.load(stream,map_location='cpu',weights_only=True)
    elif 'compression' not in receipt:
        payload=torch.load(path,map_location='cpu',weights_only=True)
    else:
        raise ValueError('Unknown checkpoint compression')
    if payload['identity']!=identity:raise ValueError('checkpoint payload identity mismatch')
    if any(payload[k]!=receipt[k] for k in ('octave','next_step')):
        raise ValueError('checkpoint payload/receipt progress mismatch')
    rng.set_state((payload['rng_name'],payload['rng_keys'].numpy().astype(np.uint32),
                   payload['rng_position'],payload['rng_gaussian'],payload['rng_cached']))
    return payload
