"""Prepare optional, locally licensed reference media. Existing files stay untouched."""
import argparse
import io
import json
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
CATALOG = json.loads((ROOT / 'cinema.json').read_text(encoding='utf-8'))['styles']
PRODUCTS = json.loads((ROOT / 'product-sources.json').read_text(encoding='utf-8'))
HOSTS = {'film-grab.com', 'www.godox.com', 'broncolor.swiss', 'dev.elinchrom.com'}


def download(url, file):
    parsed = urlparse(url)
    if parsed.scheme != 'https' or parsed.hostname not in HOSTS:
        raise ValueError('来源不在目录内')
    request = urllib.request.Request(url, headers={'User-Agent': 'OysterLightLab/1.0 local reference viewer'})
    with urllib.request.urlopen(request, timeout=65) as response:
        if not response.geturl().startswith('https://'):
            raise ValueError('需要 HTTPS')
        shutil.copyfileobj(response, file)


def image_from_web(url):
    from PIL import Image
    data = io.BytesIO()
    download(url, data)
    data.seek(0)
    with Image.open(data) as img:
        if 'A' in img.getbands() or 'transparency' in img.info:
            rgba = img.convert('RGBA')
            bg = Image.new('RGB', img.size, 'white')
            bg.paste(rgba, mask=rgba.getchannel(3))
            return bg
        return img.convert('RGB')


def product_photo(spec, cache):
    if 'doc' in spec:
        import pypdfium2 as pdfium
        doc = spec['doc']
        pdf = cache / (doc + '.pdf')
        if not pdf.exists():
            partial = pdf.with_suffix('.part')
            with partial.open('wb') as out:
                download(PRODUCTS['catalogues'][doc], out)
            partial.replace(pdf)
        with pdfium.PdfDocument(str(pdf)) as source:
            page = source[spec['page'] - 1]
            bitmap = page.render(scale=spec['width'] * 4 / page.get_width())
            img = bitmap.to_pil().convert('RGB').copy()
            bitmap.close()
            page.close()
            from PIL import ImageOps
            crop = img.crop(tuple(4 * x for x in spec['bounds']))
            return ImageOps.mirror(crop) if spec.get('mirror') else crop
    img = image_from_web(spec['url'])
    if 'bounds' in spec:
        scale = img.width / spec['width']
        img = img.crop(tuple(round(scale * x) for x in spec['bounds']))
    return img


def jobs(style=None, products=False):
    for item in CATALOG:
        if style in ('all', item['name']):
            for ref in item['references']:
                yield Path(item['folder']) / ref['file'], {'url': ref['imageSource']}
    if products:
        for name, spec in PRODUCTS['images'].items():
            yield Path('products') / name, spec


def main():
    p = argparse.ArgumentParser(description='准备本人的本地参考图。联网前请确认自己有权使用相关素材。')
    p.add_argument('--cinema', choices=['all'] + [s['name'] for s in CATALOG], metavar='风格名或 all')
    p.add_argument('--products', action='store_true', help='包括器材图片')
    p.add_argument('--from-dir', type=Path, help='从已有 3DLight 文件夹离线复制')
    p.add_argument('--check', action='store_true', help='只检查本机文件')
    p.add_argument('--download', action='store_true', help='明确允许从来源网站下载所选参考资料')
    args = p.parse_args()
    if sum([args.download, args.from_dir is not None, args.check]) != 1:
        p.error('选择 --check、--from-dir 或 --download 其中一项')
    if not args.cinema and not args.products:
        if args.download:
            p.error('请指定需要联网获取的 --cinema 风格名 或 --products')
        args.cinema, args.products = 'all', True
    if args.download:
        from PIL import Image
        if args.products:
            import pypdfium2  # Check before beginning network work.
    todo = list(jobs(args.cinema, args.products))
    missing, added = [], 0
    with tempfile.TemporaryDirectory(prefix='oyster-references-') as tmp:
        for rel, spec in todo:
            target = (ROOT / rel).resolve()
            if not target.is_relative_to(ROOT) or rel.suffix not in ('.jpg', '.webp'):
                raise ValueError('异常文件名')
            if target.is_file() and target.stat().st_size > 0:
                continue
            if args.check:
                missing.append(str(rel))
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(target.suffix + '.part')
            try:
                if args.from_dir:
                    source = args.from_dir / rel
                    if source.stat().st_size == 0:
                        raise ValueError('空文件')
                    shutil.copyfile(source, partial)
                elif rel.suffix == '.jpg':
                    img = image_from_web(spec['url'])
                    img.thumbnail((960, 720), Image.Resampling.LANCZOS)
                    img.save(partial, format='JPEG', quality=90, subsampling=0, optimize=True)
                else:
                    img = product_photo(spec, Path(tmp))
                    img.thumbnail((640, 500), Image.Resampling.LANCZOS)
                    img.save(partial, format='WEBP', quality=89)
                partial.replace(target)
                added += 1
                print('+', rel, flush=True)
            except Exception as exc:
                partial.unlink(missing_ok=True)
                missing.append(str(rel))
                print('!', rel, exc, file=sys.stderr)
            if args.download and 'url' in spec:
                time.sleep(0.75)
    print(f'已就绪 {len(todo)-len(missing)}/{len(todo)}，新增 {added}，缺少 {len(missing)}。')
    if missing:
        print('缺少的前 8 项', *missing[:8], sep='\n')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
