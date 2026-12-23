"""Choose an installed, local GPU runtime. CPU-only installs stay usable."""
from pathlib import Path
import os
import sys

from registry import RUNTIME, HOME

MODE = os.environ.get('OYSTER_APOLLO_DEVICE', 'auto').lower().strip()
if MODE not in ('auto', 'cpu', 'cuda', 'directml'):
    MODE = 'cpu'
GPU_DIR = HOME / f'accelerators-{sys.version_info.major}.{sys.version_info.minor}'
CUDA = 'CUDAExecutionProvider'
DML = 'DmlExecutionProvider'
CPU = 'CPUExecutionProvider'


def installed(kind):
    where = GPU_DIR / (kind + '-1')
    try:
        if (where/'ready').read_text('ascii').strip() == where.name:
            return where
    except (OSError, UnicodeError):
        pass
    return None


def activate():
    # The worker receives only an administrator-selected mode, never a path
    # from the photograph, plan, IPC request or browser.
    if RUNTIME.is_dir() and str(RUNTIME) not in sys.path:
        sys.path.insert(0, str(RUNTIME))
    if MODE == 'cpu':
        return 'cpu'
    for kind in (('cuda','directml') if MODE == 'auto' else (MODE,)):
        folder = installed(kind)
        if folder is None:
            continue
        sys.path.insert(0, str(folder))
        if kind == 'cuda':
            try:
                # PyTorch loads the matching CUDA 12 / cuDNN 9 libraries first.
                import torch
                if not torch.cuda.is_available():
                    sys.path.remove(str(folder))
                    continue
            except (OSError, ImportError, RuntimeError):
                sys.path.remove(str(folder))
                continue
        return kind
    return 'cpu'


ACTIVE = activate()


def cuda_room(minimum_mib):
    if ACTIVE != 'cuda':
        return False
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= minimum_mib * 1024**2
    except (RuntimeError, OSError, ImportError):
        return False


def provider(ort, force_cpu=False):
    if force_cpu:
        return CPU
    available = ort.get_available_providers()
    if ACTIVE == 'cuda' and CUDA in available and cuda_room(768):
        return CUDA
    if ACTIVE == 'directml' and DML in available:
        return DML
    return CPU


def session(ort, path, threads, *, force_cpu=False):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning","0")
    options.log_severity_level = 3
    kind = provider(ort, force_cpu)
    spec = kind
    if kind == CPU and os.environ.get("OYSTER_APOLLO_LOW_MEMORY") == "1":
        # Release CPU workspaces after each inference so retaining multiple
        # models does not also retain their largest activation buffers.
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
    if kind == CUDA:
        spec = (kind, {'cudnn_conv_algo_search':'HEURISTIC', 'use_tf32':'0',
                       'cudnn_conv_use_max_workspace':'0', 'arena_extend_strategy':'kSameAsRequested'})
    elif kind == DML:
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    try:
        return ort.InferenceSession(str(path), options, providers=[spec])
    except Exception:
        if kind == CPU:
            raise
        return session(ort, path, threads, force_cpu=True)


def name(net):
    return {CUDA:'CUDA', DML:'DirectML', CPU:'CPU'}.get(net.get_providers()[0], 'CPU')


def run_onnx(ort, nets, key, source, threads, view, all_outputs=False):
    if key not in nets:
        nets[key] = session(ort, source(), threads)
    def execute(net):
        outputs = None if all_outputs else [net.get_outputs()[0].name]
        return net.run(outputs, {net.get_inputs()[0].name:view})
    try:
        return execute(nets[key])
    except Exception:
        if name(nets[key]) == 'CPU':
            raise
    # An initialization success does not rule out a later OOM on a large crop.
    del nets[key]
    nets[key] = session(ort, source(), threads, force_cpu=True)
    return execute(nets[key])
