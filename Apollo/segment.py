"""Apollo. CLI for one photograph and stdin/stdout worker for AgPicasso.
All inference stays on this computer. No embedded paths or camera metadata are exported.
"""
import argparse
import base64
import json
from pathlib import Path
import sys
import time
import os
from registry import REGISTRY, RUNTIME, model_path

os.environ.setdefault('OPENCV_IO_MAX_IMAGE_PIXELS','120000000')
sys.path.insert(0,str(RUNTIME))


def decode(data,*,overview=True):
    from inference import cv,np
    if not data:raise ValueError("Empty photo")
    bgr=cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_COLOR)
    if bgr is None:raise ValueError('Unreadable photo')
    h,w=bgr.shape[:2]
    if min(h,w)<32:raise ValueError('Photo too small')
    if max(h,w)>30000 or h*w>120000000:raise ValueError('Photo too large')
    if overview and max(h,w)>1800:
        s=1800/max(h,w)
        bgr=cv.resize(bgr,(max(1,round(w*s)),max(1,round(h*s))),interpolation=cv.INTER_AREA)
    if min(bgr.shape[:2])<32:raise ValueError('Extreme aspect ratio')
    return cv.cvtColor(bgr,cv.COLOR_BGR2RGB)


def process(model,data,*,local_geometry=False,original=None):
    from regions import scan
    start=time.monotonic()
    rgb=decode(data)
    model.used.clear()
    result=scan(model,rgb)
    if original is not None:
        from tile_fusion import run
        result=run(model,rgb,original,result)
    result['devices']=model.devices()
    if local_geometry and any(n['kind']=='person' for n in result['nodes']):
        result['sifFace']=model.sif_face(rgb)
    result['seconds']=round(time.monotonic()-start,2)
    return result


def read_request(stream,line):
    """Legacy previews use base64 lines. Large originals use one bounded binary frame.

    The raw stream is RGBA from this process's local parent. The worker accepts
    dimensions and pixels only. No file name or program is part of a request.
    """
    if not line.startswith(b'@'):
        return base64.b64decode(line.strip(),validate=True),None
    from inference import np,cv
    w,h,n = map(int,line[1:].strip().split(b','))
    if min(w,h)<32 or max(w,h)>30000 or w*h>120000000 or not 1<=n<=17000000:
        raise ValueError('Invalid original size')
    data = stream.read(n)
    raw = np.empty((h,w,4),np.uint8)
    if len(data)!=n or stream.readinto(raw)!=raw.nbytes:
        raise ValueError('Incomplete source frame')
    return data,cv.cvtColor(raw,cv.COLOR_RGBA2RGB)


def serve(model,stream):
    while True:
        line = stream.readline(24000000)
        if not line:
            return
        try:
            data,original = read_request(stream,line)
        except (ValueError,MemoryError):
            # A truncated binary frame cannot be resynchronized safely.
            print('{"error":"InvalidFrame"}',flush=True)
            return
        try:
            result=process(model,data,local_geometry=True,original=original)
            print(json.dumps(result,separators=(',',':'),ensure_ascii=False,allow_nan=False),flush=True)
        except Exception as e:
            print(json.dumps({'error':type(e).__name__}),flush=True)
        finally:
            data=original=result=None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--worker', action='store_true',help='Receive base64 PNG lines')
    mode.add_argument('--verify',action='store_true')
    detail=p.add_mutually_exclusive_group()
    detail.add_argument('--overview-only',action='store_true',help='Skip full original tiles on large images')
    detail.add_argument('--full',action='store_true',help='Check the native grid even on small images')
    p.add_argument('--no-adapters',action='store_true',help='Use frozen base models without optional adapters')
    p.add_argument('image',nargs='?',type=Path)
    p.add_argument('output',nargs='?',type=Path)
    args=p.parse_args()
    if args.verify:
        for name in REGISTRY:model_path(name)
        from inference import ort,cv,compute
        import torch
        print('Apollo · 7 models verified · ORT',ort.__version__,'PyTorch',torch.__version__,'OpenCV',cv.__version__,'·',compute.provider(ort))
        return
    from inference import Models
    model=Models(adapters=not args.no_adapters and os.environ.get('OYSTER_APOLLO_BASELINE')!='1')
    if args.worker:
        serve(model,sys.stdin.buffer)
        return
    if not args.image or not args.output:
        p.error('Pass IMAGE OUTPUT.json or --verify')
    if args.image.resolve()==args.output.resolve() or args.output.suffix.lower()!='.json':
        p.error('Use a separate JSON output file')
    data=args.image.read_bytes()
    original=None if args.overview_only else decode(data,overview=False)
    if original is not None and max(original.shape[:2])<=1800 and not args.full:
        original=None
    result=process(model,data,original=original)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf8')
    print(len(result['nodes']),'regions,',result['seconds'],'seconds')


if __name__=='__main__':
    main()
