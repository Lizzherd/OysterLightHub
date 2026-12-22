"""Optional CPU benchmark. Extract fixed, generic image features into a *private* cache."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision.models import mobilenet_v3_small

from fit import dedupe

SHA256 = '047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'


def transformed(base, row):
    file = (base / row['file']).resolve(strict=True)
    if not file.is_relative_to(base):
        raise ValueError('File outside manifest')
    with Image.open(file) as src:
        rgb = ImageOps.exif_transpose(src).convert('RGB')
    if 'crop' in row:
        w, h = rgb.size
        rgb = rgb.crop(tuple(round(v*m) for v, m in zip(row['crop'], (w, h, w, h))))
    if row.get('quarterTurns'):
        rgb = rgb.rotate(90*row['quarterTurns'], expand=True)
    # Preserve all four borders. A center crop could discard the edge light under study.
    rgb = ImageOps.pad(rgb, (224, 224), Image.Resampling.BILINEAR, color=(124, 116, 104))
    return np.asarray(rgb).copy()


def main():
    p = argparse.ArgumentParser()
    for arg in ('manifest', 'measurements', 'weights', 'cache'):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != SHA256:
        raise ValueError('Expected torchvision MobileNet V3 Small ImageNet v1 weights')
    rows = [json.loads(line) for line in args.measurements.read_text('utf8').splitlines()]
    rows = list(dedupe(r for r in rows if 'field' in r))
    files = {x['id']: x for x in map(json.loads, args.manifest.read_text('utf-8-sig').splitlines())}
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    net = mobilenet_v3_small(weights=None)
    net.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True))
    net.eval()
    means = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
    scale = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
    x = []
    batch_size = 16
    with torch.inference_mode():
        for i in range(0, len(rows), batch_size):
            batch = np.stack([transformed(args.manifest.resolve().parent, files[r['id']]) for r in rows[i:i+batch_size]])
            img = torch.as_tensor(batch).float().permute(0, 3, 1, 2)/255.
            encoded = net.avgpool(net.features((img-means)/scale)).flatten(1)
            x.append(encoded.numpy())
            if i % 400 == 0:
                print(i, '/', len(rows), flush=True)
    x = np.vstack(x)
    print('Private embedding array', x.shape)
    np.savez_compressed(args.cache, ids=np.array([r['id'] for r in rows]), features=x)


if __name__ == '__main__':
    main()
