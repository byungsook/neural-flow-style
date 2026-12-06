"""Export official Inception weights with NumPy/stdlib only; no TensorFlow."""
from __future__ import annotations
from neural_flow_style.paths import source_file

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from neural_flow_style.features.graphdef import constant_array, float_attribute, graph_nodes, integer_list

ARCHIVE_SHA256 = 'd13569f6a98159de37e92e9c8ec4dae8f674fbf475f69fe6199b514f756d4364'
GRAPH_SHA256 = 'a39b08b826c9d5a5532ff424c03a3a11a202967544e389aca4b06c2bd8aef63f'
ENDPOINTS = ('conv2d2', 'mixed3b', 'mixed4b',
             'mixed3b_3x3_bottleneck_pre_relu', 'mixed4b_pool_reduce_pre_relu')


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(archive: Path, output: Path) -> dict:
    import numpy as np

    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError('Official Inception archive hash mismatch')
    with zipfile.ZipFile(archive) as bundle:
        graph_bytes = bundle.read('tensorflow_inception_graph.pb')
    if hashlib.sha256(graph_bytes).hexdigest() != GRAPH_SHA256:
        raise ValueError('Official Inception GraphDef hash mismatch')
    nodes = graph_nodes(graph_bytes)
    ordered = []
    visited = set()

    def visit(name: str) -> None:
        if name in visited:
            return
        visited.add(name)
        node = nodes[name]
        for source in node['inputs']:
            if source.startswith('^') or ':' in source:
                raise ValueError('Unexpected control or output-port dependency')
            visit(source)
        ordered.append(node)

    for endpoint in ENDPOINTS:
        visit(endpoint)
    operations = []
    weights = {}
    for node in ordered:
        record = {key: node[key] for key in ('name', 'op', 'inputs')}
        attributes = node['attributes']
        if node['op'] == 'Const':
            weights[node['name']] = constant_array(attributes['value'])
        elif node['op'] in ('Conv2D', 'MaxPool'):
            record['strides'] = integer_list(attributes['strides'])
            record['padding'] = attributes['padding'].one(2, 2).decode('utf-8')
            if node['op'] == 'MaxPool':
                record['ksize'] = integer_list(attributes['ksize'])
        elif node['op'] == 'LRN':
            record.update({name: float_attribute(attributes[name]) for name in ('alpha', 'beta', 'bias')})
            record['depth_radius'] = attributes['depth_radius'].one(3, 0)
        elif node['op'] not in ('Placeholder', 'BiasAdd', 'Relu', 'Concat'):
            raise ValueError(f"Unsupported graph operation: {node['op']}")
        operations.append(record)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'tensorflow_inception_graph.pb').write_bytes(graph_bytes)
    np.savez(output / 'constants.npz', **weights)
    manifest = {
        'schema_version': 1, 'graph_sha256': GRAPH_SHA256,
        'archive_sha256': ARCHIVE_SHA256, 'constants_sha256': digest(output / 'constants.npz'),
        'exporter_sha256': digest(Path(__file__)),
        'decoder_sha256': digest(source_file('tnst_graphdef.py')),
        'decoder': 'restricted-stdlib-protobuf-v1', 'numpy': np.__version__,
        'endpoints': list(ENDPOINTS), 'operations': operations,
        'source_url': 'https://storage.googleapis.com/download.tensorflow.org/models/inception5h.zip',
        'scope': 'official weights and graph metadata; no TensorFlow runtime or internal source dependency',
    }
    (output / 'model.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    manifest = export(arguments.archive, arguments.output)
    print(json.dumps({key: value for key, value in manifest.items() if key != 'operations'}, indent=2))


if __name__ == '__main__':
    main()
