"""Install optional GPU wheels next to a working CPU runtime.

A ready marker is written only after a new interpreter has imported the
requested provider. No driver, system Python, PATH or base runtime is changed.
"""
import argparse
from hashlib import file_digest
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urlsplit

from registry import RUNTIME, HOME


TORCH = ('https://download.pytorch.org/whl/cu128/torch-2.10.0%2Bcu128-cp312-cp312-win_amd64.whl',
         'fbde8f6a9ec8c76979a0d14df21c10b9e5cab6f0d106a73ca73e2179bc597cae')
ORT = ('https://files.pythonhosted.org/packages/f2/86/70cecfdab1e963cc7f8c11e72040dfcd5cff85b1de2de74deba9611e0059/onnxruntime_gpu-1.24.4-cp312-cp312-win_amd64.whl',
       'da5c1e327d8e119a831be2790e69f93cf6daab9145ed0aca7577f412a620f709')
DML = ('https://files.pythonhosted.org/packages/88/ea/33814eb0ec96775eda4c1d30b0d86e91d7d2cd0d84c66d3915aef0e06fa3/onnxruntime_directml-1.24.4-cp312-cp312-win_amd64.whl',
       'f2ecb68b7b7b259d2ef3112ae760149f9b5a1e7c0fbb73d539da6250a648a614')


def wheel(record, folders):
    url, checksum = record
    name = unquote(urlsplit(url).path.rsplit('/', 1)[1])
    for folder in folders:
        path = folder / name
        if path.is_file():
            with path.open('rb') as f:
                if file_digest(f, 'sha256').hexdigest() != checksum:
                    raise ValueError(f'Invalid wheel checksum for {name}')
            return str(path)
    if folders:
        raise FileNotFoundError(name)
    return url + '#sha256=' + checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend', choices=['cuda', 'directml'])
    parser.add_argument('--offline', type=Path, action='append', default=[],
                        help='Directory of pinned wheels. Repeat for multiple directories.')
    args = parser.parse_args()
    if os.name != 'nt' or sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
        parser.error('The prebuilt add-on requires Windows and 64-bit Python 3.12')
    if not (RUNTIME/'torch').is_dir() or not (RUNTIME/'onnxruntime').is_dir():
        parser.error('Run Apollo/Install.cmd first for the base CPU runtime')
    dest = HOME / 'accelerators-3.12' / (args.backend + '-1')
    dest.parent.mkdir(exist_ok=True, parents=True)
    if (dest / 'ready').is_file():
        print('Already installed:', dest.name)
        return
    records = [TORCH, ORT] if args.backend == 'cuda' else [DML]
    items = [wheel(row, args.offline) for row in records]
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        root = Path(folder)/'packages'
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-input', '--no-index',
                        '--no-deps', '--no-compile', '--disable-pip-version-check', '--target',
                        str(root), *items], check=True)
        check = """import sys
sys.path[:0] = sys.argv[1:3]
import torch
import onnxruntime as ort
provider = 'CUDAExecutionProvider' if sys.argv[3] == 'cuda' else 'DmlExecutionProvider'
if provider not in ort.get_available_providers():
    raise RuntimeError('Provider unavailable')
if sys.argv[3] == 'cuda':
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    a = torch.ones((8,8),device='cuda')
    if (a@a)[0,0].item() != 8:
        raise RuntimeError('CUDA test failed')
    print(torch.cuda.get_device_name(),torch.__version__)
print(ort.__version__,provider)"""
        subprocess.run([sys.executable, '-B', '-I', '-X', 'utf8', '-c', check, str(root),
                        str(RUNTIME), args.backend], check=True)
        (root/'ready').write_text(args.backend+'-1\n',encoding='ascii')
        root.rename(dest)
    print('Installed:', dest.name, '· restart the Apollo worker to use it.')


if __name__ == '__main__':
    main()
