"""Classify film source files against the frame split recorded by a CNN export."""

from collections import defaultdict


SPLIT_SCOPE = (
    'Split membership refers to source frame IDs recorded in the exported checkpoint identity. '
    'Exact matches compare the entire source file by SHA-256, including matches under other frame IDs. '
    'Different manifests or file bytes alone do not establish independent simulations.'
)


def frame_split_evidence(report, cache, source_hashes):
    """Use admitted source hashes, independently reporting split membership and byte overlap."""
    model = report.get('model') or {}
    checkpoint = model.get('checkpoint_sha256')
    identity = (model.get('identity') or {}) if checkpoint else {}
    training_cache = identity.get('cache') or {}
    train_sha = training_cache.get('manifest_sha256')
    cache_sha = cache['manifest_sha256']
    split = {}
    for name, key in (('training', 'train_frames'), ('heldout', 'heldout_frames')):
        values = identity.get(key)
        if values is not None:
            if not isinstance(values, list) or any(type(v) is not int for v in values) or len(set(values)) != len(values):
                raise ValueError('Expected unique integer frame IDs in the recorded training split')
            split[name] = set(values)
    if split.get('training', set()) & split.get('heldout', set()):
        raise ValueError('A frame ID appears in both partitions of the recorded training split')

    by_frame = {}
    by_hash = defaultdict(list)
    for entry in training_cache.get('frames') or []:
        number, sha = entry.get('frame'), entry.get('sha256')
        if type(number) is not int or number in by_frame:
            raise ValueError('Expected unique integer frame IDs in the training cache inventory')
        by_frame[number] = sha
        if sha:
            by_hash[sha].append(number)
    inventory_complete = {name: name in split and all(by_frame.get(n) for n in split[name])
                          for name in ('training', 'heldout')}

    relationship = 'unknown'
    parent_frame = None
    if train_sha:
        relationship = 'same_training_cache' if train_sha == cache_sha else 'different_cache'
        # Native crop caches describe one selected frame. A cache-wide selection cannot
        # assign a parent frame to every entry in a multi-frame shot.
        origin = cache.get('origin') or {}
        witnesses = [(origin, 'cache_manifest_sha256', 'frame_sha256'),
                     (report.get('heldout_patch'), 'parent_manifest_sha256', 'source_frame_sha256'),
                     (report.get('training_draw'), 'cache_manifest_sha256', 'frame_sha256')]
        for witness, manifest_key, frame_key in witnesses:
            if not isinstance(witness, dict) or witness.get(manifest_key) != train_sha or train_sha == cache_sha:
                continue
            relationship = 'recorded_crop_parent'
            selection = witness.get('selection') or {}
            number = selection.get('frame')
            if len(cache.get('frames', [])) != 1 or type(number) is not int:
                continue
            if parent_frame is not None and parent_frame != number:
                raise ValueError('The recorded crop parent frame IDs disagree')
            if witness.get(frame_key) and by_frame.get(number) and witness[frame_key] != by_frame[number]:
                raise ValueError('The recorded crop parent file differs from the training cache inventory')
            parent_frame = number

    rows = []
    for frame, sha in source_hashes.items():
        related = frame if relationship == 'same_training_cache' else parent_frame
        if relationship == 'same_training_cache' and by_frame.get(frame) and by_frame[frame] != sha:
            raise ValueError('The source file differs from its frame in the recorded training cache')
        matches = {}
        for name, exhaustive in inventory_complete.items():
            known = sorted(split.get(name, set()).intersection(by_hash.get(sha, ())))
            matches[name] = known if known or exhaustive else None
        use = 'unknown'
        if related is not None:
            for name, numbers in split.items():
                if related in numbers:
                    use = name + '_frame'
                    break
            else:
                if len(split) == 2:
                    raise ValueError('The bound frame is missing from its recorded training split')
        elif matches['training']:
            use = 'matches_training_frame'
        elif matches['heldout']:
            use = 'matches_heldout_frame'
        elif relationship == 'different_cache' and all(inventory_complete.values()):
            use = 'different_cache'
        rows.append(dict(frame=frame, source_file_sha256=sha, evaluation_frame_use=use,
                         related_training_cache_frame=related, exact_source_file_matches=matches))
    return dict(checkpoint_sha256=checkpoint, training_cache_manifest_sha256=train_sha,
                source_cache_manifest_sha256=cache_sha, cache_relationship=relationship,
                exact_file_inventory_complete=inventory_complete, frames=rows)


def film_result_split(report, export_sha256, source_manifest_sha256, source_hashes, result_hashes):
    """Bind the split to the same exported weights, source files and styled frames as the film."""
    if 'identity_sha256' in report and 'model' not in report:
        return None  # Historical per-volume Direct, with a separate identity file.
    if report.get('passed') is False:
        raise ValueError('The result did not pass its export checks')
    cache = report['cache']
    source_files = {entry['frame']: entry['sha256'] for entry in cache['frames']}
    result_files = {entry['frame']: entry['sha256'] for entry in report['saved']}
    if (cache['manifest_sha256'] != source_manifest_sha256
            or any(source_files.get(n) != sha for n, sha in source_hashes.items())
            or any(n not in result_hashes or result_files.get(n) != result_hashes[n] for n in source_hashes)):
        raise ValueError('The training-split source or result differs from its bound export')
    return dict(export_sha256=export_sha256, **frame_split_evidence(report, cache, source_hashes))
