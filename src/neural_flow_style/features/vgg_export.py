"""One-time official VGG checkpoint conversion in an isolated TensorFlow runtime."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from neural_flow_style.features.export import digest
from neural_flow_style.features.vgg_constants import ARCHIVE_SHA256, CHECKPOINT_SHA256, LAYERS, MEAN, URL


def export(checkpoint: Path, output: Path):
    if digest(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError('Official TF-Slim VGG19 checkpoint hash mismatch')
    import tensorflow as tf
    reader = tf.train.load_checkpoint(str(checkpoint))
    weights = {}
    for name in LAYERS:
        block = name.split('_')[0]
        source = f'vgg_19/{block}/{name}'
        weights[name + '.weight'] = reader.get_tensor(source + '/weights').transpose(3, 2, 0, 1).copy()
        weights[name + '.bias'] = reader.get_tensor(source + '/biases')
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / 'weights.npz', **weights)
    report = dict(schema_version=1, network='vgg19', checkpoint_sha256=CHECKPOINT_SHA256,
        archive_sha256=ARCHIVE_SHA256, model_url=URL, weights_sha256=digest(output / 'weights.npz'),
        preprocessing=dict(mean_rgb=list(MEAN), scale=255, standard_deviation=None),
        pooling='average, 2x2 stride 2, VALID', tensorflow_export_version=tf.__version__,
        scope='Official TF-Slim convolution weights, LNST average-pool feature graph; no classifier bundled')
    (output / 'model.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.checkpoint, args.output), indent=2))


if __name__ == '__main__':
    main()
