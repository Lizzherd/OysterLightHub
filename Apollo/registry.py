"""Shared local model registry. Only verified, fixed files are opened by the inference worker."""
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
HOME = Path(os.environ.get('OYSTER_APOLLO_HOME') or
    Path(os.environ.get('LOCALAPPDATA') or Path.home()/'.local'/'share')/'OysterLightLab'/'Apollo')
RUNTIME = HOME / f'runtime-{sys.version_info.major}.{sys.version_info.minor}'
REGISTRY = json.loads((HERE/'models.json').read_text('utf-8'))
MODELS = HOME / 'models'


def valid(path, row):
    if not path.is_file() or path.stat().st_size != row['size']:
        return False
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == row['sha256']


def model_path(key):
    row = REGISTRY[key]
    path = MODELS / row['name']
    if not valid(path,row):
        raise RuntimeError('Apollo 本机模型未就绪或未通过校验。请重新运行安装程序。缺少 '+key)
    return path
