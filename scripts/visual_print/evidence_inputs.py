"""Restore approved public study pages by byte hash on the scoring pod."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from time import sleep
from urllib.request import urlopen


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def restore(row, staged, output):
    target = output / row['id']
    if row['source'] == 'synthetic':
        source = staged / 'office' / (row['id'] + '.png')
        shutil.copyfile(source, target)
    else:
        tmp = target.with_suffix('.partial')
        for i in range(4):
            try:
                with urlopen(row['locator'], timeout=35) as response, tmp.open('wb') as f:
                    while piece := response.read(1 << 17):
                        if f.tell() + len(piece) > 32 << 20:
                            raise ValueError('study asset exceeds the expected page limit')
                        f.write(piece)
                if digest(tmp) != row['source_sha256']:
                    raise ValueError('study asset differs from the approved bytes')
                tmp.replace(target)
                break
            except (OSError, ValueError):
                tmp.unlink(missing_ok=True)
                if i == 3:
                    raise ValueError(f"public page unavailable or changed: {row['id']}") from None
                sleep(i + 1)
    if digest(target) != row['source_sha256']:
        raise ValueError(f"study source hash differs for {row['id']}")
    return dict(row, path=str(target))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('staged', type=Path)
    p.add_argument('pages', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--jobs', type=int, choices=range(1, 17), default=1)
    args = p.parse_args()
    with (args.staged / 'roster.jsonl').open() as f:
        roster = [json.loads(line) for line in f]
    args.pages.mkdir(parents=True, exist_ok=True)

    def lock(row):
        return restore(row, args.staged, args.pages)

    if args.jobs == 1:
        rows = list(map(lock, roster))
    else:
        with ThreadPoolExecutor(max_workers=min(6, args.jobs)) as pool:
            rows = list(pool.map(lock, roster))
    args.output.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    print(f'{len(rows)} approved study pages verified by hash', flush=True)


if __name__ == '__main__':
    main()
