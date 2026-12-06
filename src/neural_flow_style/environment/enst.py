"""Provision official VGG19 convolution weights without installing TorchVision."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import urllib.request

import torch

from neural_flow_style.features.enst import CHECKPOINT_SHA256, CHECKPOINT_URL, convolution_keys
from neural_flow_style.features.export import digest


def provision(output: Path):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {'schema_version': 1, 'complete': False, 'network': 'torchvision-vgg19-imagenet1k-v1',
              'checkpoint_url': CHECKPOINT_URL,
              'reference': 'https://github.com/pytorch/vision/blob/v0.23.0/torchvision/models/vgg.py',
              'license_reference': 'https://github.com/pytorch/vision/blob/v0.23.0/LICENSE',
              'scope': 'Provisioned feature dependency; weights are not bundled or redistributed',
              'preprocessing': 'RGB [0,1], ImageNet mean/std, max pooling, no classification resize/crop'}
    checkpoint = output / 'download.pth'
    try:
        # Classifier weights are needed only to verify the upstream archive once.
        if shutil.disk_usage(output).free < 2 * 1024**3 + 700 * 1024**2:
            raise RuntimeError('VGG19 provisioning requires a 2 GiB disk reserve plus download/extraction space')
        with urllib.request.urlopen(CHECKPOINT_URL, timeout=60) as response, checkpoint.open('xb') as target:
            size = 0
            while block := response.read(8 * 1024**2):
                size += len(block)
                if size > 600 * 1024**2:
                    raise ValueError('Official VGG19 download exceeds declared storage allowance')
                target.write(block)
        report.update(checkpoint_sha256=digest(checkpoint), checkpoint_bytes=size)
        if report['checkpoint_sha256'] != CHECKPOINT_SHA256:
            raise ValueError('Official VGG19 checkpoint hash mismatch')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        features = {}
        for name, key, shape in convolution_keys():
            for suffix, expected in (('.weight', shape), ('.bias', (shape[0],))):
                value = state[key + suffix]
                if value.shape != expected or value.dtype != torch.float32 or not bool(torch.isfinite(value).all()):
                    raise ValueError('Official VGG19 feature shape/dtype mismatch')
                features[name + suffix] = value.clone()
        target = output / 'features.pt'
        torch.save(features, target)
        current = torch.load(target, map_location='cpu', weights_only=True)
        if any(not torch.equal(current[key], value) for key, value in features.items()):
            raise ValueError('Extracted VGG19 features did not roundtrip exactly')
        report.update(weights_sha256=digest(target), weights_bytes=target.stat().st_size,
                      retained_checkpoint=False, download_cleanup='verified classifier archive removed after exact feature readback',
                      complete=True)
        checkpoint.unlink()
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        (output / 'model.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(provision(args.output), indent=2))


if __name__ == '__main__':
    main()
