"""Machine checks: the bench shares the machine, so it records load and refuses to start on a busy one."""
import os
import platform
import socket
import subprocess


ARM = platform.machine() in ('aarch64', 'arm64')


def asan_options():
    """On ARM the check for use of a stack frame after return makes a run up to 30 times slower."""
    return 'detect_leaks=1' + (':detect_stack_use_after_return=0' if ARM else '')


def asan_command(cmd, env):
    """On ARM kernels that randomize 33 address bits one start in seven of an ASAN program crashes."""
    return ['setarch', '-R'] + cmd if ARM and 'ASAN_OPTIONS' in (env or {}) else cmd


def load1():
    return os.getloadavg()[0]


def mem_available_gb():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 1048576
    return 0.0


def cpu_model():
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
        # /proc/cpuinfo of ARM has part numbers only; lscpu knows their names.
        for line in subprocess.check_output(['lscpu'], universal_newlines=True).splitlines():
            if line.startswith('Model name:'):
                return line.split(':', 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return 'unknown'


def check(limits, tier):
    """Returns a list of reasons the machine is too busy (empty when fine)."""
    problems = []
    ncpu = os.cpu_count() or 1
    if load1() > limits['max_load_per_core'] * ncpu:
        problems.append('load %.1f on %d cores (limit %.1f per core)' % (load1(), ncpu, limits['max_load_per_core']))
    need = limits['min_mem_gb'][tier]
    if mem_available_gb() < need:
        problems.append('%.0f GB memory available, tier %s needs %d GB' % (mem_available_gb(), tier, need))
    return problems


def host():
    return '%s, %s, %d cores' % (socket.gethostname(), cpu_model(), os.cpu_count() or 0)
