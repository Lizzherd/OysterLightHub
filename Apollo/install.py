"""Install Apollo locally, without writing into the Python distribution or the repository."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen
from zipfile import ZipFile

from registry import HERE, MODELS, REGISTRY, RUNTIME, valid


def download(path, row):
    cap = row.get('archiveSize', row['size'])
    with urlopen(Request(row['url'], headers={'User-Agent':'OysterLightLab-Apollo/1'}), timeout=130) as res, path.open('wb') as dst:
        if not res.url.startswith('https://'):
            raise ValueError('Expected HTTPS')
        while dst.tell() <= cap:
            buf=res.read(1024**2)
            if not buf:
                break
            dst.write(buf)
    return valid(path, {'size':cap,'sha256':row.get('archiveHash',row['sha256'])})


def install(key):
    row=REGISTRY[key]
    dest=MODELS/row['name']
    if not valid(dest,row):
        with tempfile.TemporaryDirectory(dir=MODELS) as folder:
            candidate=Path(folder)/'download'
            for attempt in range(2):
                try:
                    if download(candidate,row):
                        break
                    raise ValueError('Incomplete download')
                except (ValueError,OSError):
                    if attempt:
                        raise RuntimeError('下载失败，请检查网络后重新运行安装程序。模型 '+key) from None
            if row.get('member'):
                with ZipFile(candidate) as z:
                    member=z.getinfo(row['member'])
                    if member.file_size != row['size']:
                        raise ValueError('Unexpected file size')
                    candidate=Path(folder)/'verified.pt'
                    with z.open(member) as src,candidate.open('wb') as out:
                        shutil.copyfileobj(src,out)
            if not valid(candidate,row):
                raise ValueError('请重新下载 '+key)
            candidate.replace(dest)
    print('已校验',key,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify',action='store_true',help='Only check dependencies and local model hashes, never download')
    p.add_argument('--models-only',action='store_true',help='Use an existing Python environment')
    args=p.parse_args()
    if sys.version_info[:2]!=(3,12) and not (args.models_only or args.verify):
        p.error('默认安装使用 Python 3.12。其他版本可自行装依赖后使用 --models-only。')
    if not (args.models_only or args.verify):
        print('Apollo 本机研究版 · 模型来源与使用范围见 Apollo/README.md。',flush=True)
        cmd=[sys.executable,'-m','pip','install','--disable-pip-version-check','--only-binary=:all:',
             '--target',str(RUNTIME),'--upgrade','--no-input']
        subprocess.run(cmd+['-r',str(HERE/'requirements.txt')], check=True)
        subprocess.run(cmd+['--no-deps','torch==2.10.0+cpu','--index-url','https://download.pytorch.org/whl/cpu'], check=True)
    if not args.verify:
        MODELS.mkdir(exist_ok=True,parents=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(install,REGISTRY))
    subprocess.run([sys.executable,'-B','-X','utf8',str(HERE/'segment.py'),'--verify'],check=True)


if __name__=='__main__':
    main()
