"""Emit clean copies beside manifests after the optional geometry audit."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('report', type=Path)
    p.add_argument('manifests', nargs='+', type=Path)
    args = p.parse_args()
    report = json.loads(args.report.read_text('utf-8-sig'))
    drop = set(report['conservativeExclusions'])
    wanted = {row['later'] for row in report['hits']}
    loaded = {}
    ids = []
    for path in args.manifests:
        out = path.with_name(path.stem+'.clean.ndjson')
        if out.resolve() in {q.resolve() for q in [args.report, *args.manifests]}:
            p.error('Output overlaps input')
        rows = [json.loads(line) for line in path.read_text('utf-8-sig').splitlines() if line.strip()]
        ids.extend(r['id'] for r in rows)
        loaded[out] = rows
    if len(set(ids)) != len(ids) or len(ids) != report['count'] or drop != wanted or not drop.issubset(ids):
        p.error('The report does not match the input manifests')
    if report.get('order') is not None and report['order'] != ids:
        p.error('The manifests or their order changed after the audit')
    for out, rows in loaded.items():
        keep = [row for row in rows if row['id'] not in drop]
        tmp = out.with_suffix('.ndjson.partial')
        tmp.write_text(''.join(json.dumps(x, ensure_ascii=False)+'\n' for x in keep), 'utf8')
        tmp.replace(out)
        print(out.name, len(keep), 'of', len(rows))


if __name__ == '__main__':
    main()
