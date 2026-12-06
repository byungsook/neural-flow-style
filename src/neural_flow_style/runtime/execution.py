"""Shared runtime, hashing, storage and owned-worker helpers for TNST, LNST and ENST."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from neural_flow_style.paths import ROOT, worker_environment
from neural_flow_style.runtime import linux
from neural_flow_style.runtime.linux import GIB

MIB = 1024**2


def digest(path: str | Path) -> str:
    """Compute a streaming SHA-256 hex digest without loading large volumes into RAM."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def configure_torch(seed: int) -> None:
    """Apply deterministic Torch CPU/CUDA settings shared across rendering and optimization."""
    import torch

    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def storage_admit(directory: str | Path, *, additional: int = 0,
                  cap: int = 512 * MIB, reserve: int = 2 * GIB) -> dict[str, int]:
    """Verify both the per-run artifact ceiling and the host physical disk reserve."""
    import shutil

    if additional < 0 or cap <= 0 or reserve < 2 * GIB:
        raise ValueError('Positive artifact allowance and at least 2 GiB disk reserve required')
    directory = Path(directory)
    used = sum(path.stat().st_size for path in directory.rglob('*') if path.is_file())
    free = shutil.disk_usage(directory).free
    if used + additional > cap or free - additional < reserve:
        raise RuntimeError('Storage admission failed: artifact allowance or physical disk reserve')
    return {'artifact_bytes': used, 'available_bytes': free, 'artifact_cap_bytes': cap, 'reserve_bytes': reserve}


def admit_output_dir(output: str | Path) -> Path:
    """Ensure a user output path lies strictly inside the workspace ignored outputs/ directory."""
    resolved = Path(output).resolve()
    outputs = (ROOT / 'outputs').resolve()
    if not resolved.is_relative_to(outputs) or resolved == outputs:
        raise ValueError('Use a fresh directory inside outputs/')
    return resolved


def launch_worker(
    command: list[str],
    owner_dir: str | Path,
    *,
    log_name: str = 'run.log',
    owner_name: str = 'owner.json',
    timeout: float,
    cpu_cores: int = 8,
    env_extra: dict[str, str] | None = None,
    exist_ok: bool = False,
    reserve: int = 8 * GIB,
    cap: int | None = None,
    threads: int | None = 8,
    runner=None,
) -> dict:
    """Launch an owned cgroup worker with consistent workspace root and PYTHONPATH."""
    from neural_flow_style.diagnostics.examples import admit_owner

    owner = Path(owner_dir)
    owner.mkdir(parents=True, exist_ok=exist_ok)
    environment = worker_environment()
    env_args = [
        'PYTHONPATH=' + environment['PYTHONPATH'],
        'NFS_WORKSPACE=' + environment['NFS_WORKSPACE'],
    ]
    if threads is not None:
        env_args.extend((f'OMP_NUM_THREADS={threads}', f'OPENBLAS_NUM_THREADS={threads}'))
    if env_extra:
        env_args.extend(f'{key}={value}' for key, value in env_extra.items())
    wrapped = ['/usr/bin/env', *env_args, *command]
    run = linux.run_job if runner is None else runner
    receipt = run(wrapped, owner / log_name, timeout=timeout, cap=cap,
                  reserve=reserve, cwd=ROOT, cpu_cores=cpu_cores)
    (owner / owner_name).write_text(json.dumps(receipt, indent=2) + '\n')
    admit_owner(receipt, True)
    return receipt
