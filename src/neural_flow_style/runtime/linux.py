"""Linux cgroup ownership with an optional, explicitly disabled job memory cap."""
from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any
import uuid

GIB = 1024**3
CGROUP = Path('/sys/fs/cgroup')
ENVIRONMENT = (
    'LNST_DEADLINE_WALL', 'LNST_DEADLINE_MONO', 'CUDA_VISIBLE_DEVICES',
    'TF_ENABLE_ONEDNN_OPTS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
    'OPENBLAS_NUM_THREADS', 'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS',
    'PYTHONDONTWRITEBYTECODE', 'CUBLAS_WORKSPACE_CONFIG', 'NFS_WORKSPACE',
)


def host_memory() -> dict[str, int]:
    fields = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        name, value = line.split(':', 1)
        fields[name] = int(value.split()[0]) * 1024
    return {'available_ram': fields['MemAvailable'],
            'available_commit': fields['CommitLimit'] - fields['Committed_AS']}


def admit_host(cap: int | None, reserve: int, host: dict[str, int]) -> None:
    if (cap is not None and cap <= 0) or reserve < 8 * GIB:
        raise ValueError('Use a positive cap or None, and preserve the 8 GiB host reserve')
    available = host['available_ram'] if cap is None else min(host.values())
    if available < (cap or 0) + reserve:
        raise RuntimeError('Insufficient RAM/commit headroom for the requested reserve')


def control(*arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(['systemctl', '--user', *arguments], text=True,
                          capture_output=True, check=check, timeout=15)


def properties(unit: str) -> dict[str, str]:
    names = ('LoadState', 'ActiveState', 'SubState', 'ControlGroup', 'Result',
             'ExecMainCode', 'ExecMainStatus', 'MemoryPeak', 'MemoryMax',
             'MemorySwapMax', 'InvocationID')
    output = control('show', unit, '--property=' + ','.join(names)).stdout
    return dict(line.split('=', 1) for line in output.splitlines() if '=' in line)


def populated(group: Path) -> bool:
    try:
        return dict(line.split() for line in (group / 'cgroup.events').read_text().splitlines())['populated'] != '0'
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ENODEV):
            return False
        raise


def memory_limit(group: Path) -> int | str | None:
    try:
        value = (group / 'memory.max').read_text().strip()
        return 'max' if value == 'max' else int(value)
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ENODEV):
            return None
        raise


def preflight() -> None:
    if os.name != 'posix' or not (CGROUP / 'cgroup.controllers').is_file():
        raise RuntimeError('Linux cgroup v2 is required; no unprotected fallback')
    if 'memory' not in (CGROUP / 'cgroup.controllers').read_text().split():
        raise RuntimeError('cgroup memory controller unavailable')
    control('show-environment')


def run_job(command: list[str], log: Path, timeout: float, cap: int | None,
            reserve: int, cwd: Path, cpu_cores: int = 2) -> dict[str, Any]:
    preflight()
    admit_host(cap, reserve, host_memory())
    if timeout <= 0:
        raise TimeoutError('No remaining owned runtime')
    if not 1 <= cpu_cores <= (os.cpu_count() or 1):
        raise ValueError('Invalid CPU allocation')
    unit = 'lnst-' + uuid.uuid4().hex + '.service'
    start_wall, start_mono = time.time(), time.perf_counter()
    result: dict[str, Any] = {
        'unit': unit, 'backend': 'systemd-user-cgroup-v2-optional-cap',
        'memory_accounting': 'aggregate cgroup memory including file cache; not Windows private commit',
        'cap_bytes': cap, 'reserve_bytes': reserve, 'timeout_seconds': timeout,
        'job_memory_cap_enabled': cap is not None,
        'cpu_cores': cpu_cores,
        'host_reserve_accounting': 'physical MemAvailable only' if cap is None else 'RAM and commit',
        'exit_code': None, 'reaped': False, 'active_after_cleanup': None,
        'cleanup_errors': [], 'peak_cgroup_bytes': 0,
    }
    group: Path | None = None
    launch = ['systemd-run', '--user', '--quiet', '--unit=' + unit,
              '--property=Type=exec', '--property=RemainAfterExit=yes',
              '--property=MemoryAccounting=yes', '--property=MemoryMax=' + ('infinity' if cap is None else str(cap)),
              '--property=MemorySwapMax=0',
              '--property=OOMPolicy=kill', '--property=TasksMax=256',
              '--property=CPUQuota=' + str(cpu_cores * 100) + '%', '--property=KillMode=control-group',
              '--property=RuntimeMaxSec=' + str(timeout), '--property=TimeoutStopSec=3',
              '--property=LimitCORE=0', '--property=NoNewPrivileges=yes',
              '--property=WorkingDirectory=' + str(cwd.resolve()),
              '--property=StandardOutput=append:' + str(log.resolve()),
              '--property=StandardError=inherit']
    from neural_flow_style.paths import PACKAGE_ROOT
    launch.append('--setenv=PYTHONPATH=' + os.pathsep.join((str(PACKAGE_ROOT.parent), str(cwd.resolve()))))
    launch.extend('--setenv=' + key + '=' + os.environ[key] for key in ENVIRONMENT if key in os.environ)
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(launch + ['--', *command], text=True, capture_output=True,
                       check=True, timeout=20)
        while True:
            state = properties(unit)
            result['last_properties'] = state
            if state.get('MemoryMax') != ('infinity' if cap is None else str(cap)) or state.get('MemorySwapMax') != '0':
                raise RuntimeError('systemd did not report the required memory/swap ceiling')
            if state.get('ControlGroup'):
                group = CGROUP / state['ControlGroup'].lstrip('/')
                result['control_group'] = str(group)
                actual_limit = memory_limit(group)
                if actual_limit is not None and actual_limit != ('max' if cap is None else cap):
                    raise RuntimeError('Kernel cgroup memory.max differs from the required ceiling')
            peak = state.get('MemoryPeak', '')
            if peak.isdigit():
                result['peak_cgroup_bytes'] = max(result['peak_cgroup_bytes'], int(peak))
            if state.get('SubState') in ('exited', 'failed', 'dead'):
                result['exit_code'] = int(state.get('ExecMainStatus', '-1'))
                result['service_result'] = state.get('Result')
                result['root_exit_observed'] = state.get('ExecMainCode') in ('1', '2', '3')
                if state.get('Result') != 'success' or state.get('ExecMainCode') != '1':
                    result['error'] = 'Service failed: ' + json.dumps(state, sort_keys=True)
                break
            elapsed = max(time.time() - start_wall, time.perf_counter() - start_mono)
            if elapsed >= timeout:
                result['stopped'] = 'dual_clock_timeout'
                break
            host = host_memory()
            available = host['available_ram'] if cap is None else min(host.values())
            if available < reserve:
                result['stopped'] = 'host_headroom_reserve'
                result['host_at_stop'] = host
                break
            time.sleep(.1)
    except Exception as error:
        result['error'] = repr(error)
        if isinstance(error, subprocess.CalledProcessError):
            result['command_stderr'] = error.stderr
    finally:
        try:
            stopped = control('stop', unit, check=False)
            after = properties(unit)
            if stopped.returncode and after.get('LoadState') != 'not-found':
                raise RuntimeError(stopped.stderr)
            if after.get('ActiveState') not in ('inactive', 'failed'):
                raise RuntimeError('Service not stopped: ' + json.dumps(after))
            if group is not None and populated(group):
                raise RuntimeError('Descendants remain in the owned cgroup')
            result['active_after_cleanup'] = 0
            result['reaped'] = bool(result.get('root_exit_observed') or after.get('ExecMainCode') in ('1', '2', '3'))
            result['cleanup_properties'] = after
            control('reset-failed', unit, check=False)
        except Exception as error:
            result['cleanup_errors'].append(repr(error))
            control('kill', '--kill-whom=all', '--signal=KILL', unit, check=False)
    result['charged_seconds'] = max(time.time() - start_wall, time.perf_counter() - start_mono)
    return result
