"""Inventory the official uncompressed P-DESTRE tar using small HTTP ranges.

Never downloads the whole archive. Saves its file inventory and (optionally)
small original annotation files for auditing the frame/box schema.
"""
import argparse
import hashlib
import json
import re
import tarfile
import time
from pathlib import Path, PurePosixPath

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

URL = 'https://p-destre.di.ubi.pt/datasets/dataset.tar'


class Ranges:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers['Accept-Encoding'] = 'identity'
        self.session.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
            status_forcelist=(429, 500, 502, 503, 504))))
        self.downloaded = 0
        self.total = None

    def read(self, start, length):
        with self.session.get(URL, headers={'Range': f'bytes={start}-{start+length-1}'},
                              stream=True, timeout=(15, 45)) as response:
            if response.status_code != 206:
                raise RuntimeError(f'Server did not honor byte range ({response.status_code}); full download refused')
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
            if not match or tuple(map(int, match.groups()[:2])) != (start, start + length - 1):
                raise RuntimeError('Unexpected Content-Range; archive could have changed')
            total = int(match.group(3))
            if self.total is not None and total != self.total:
                raise RuntimeError('Archive length changed during indexing')
            self.total = total
            data = b''.join(response.iter_content(65536))
            if len(data) != length:
                raise RuntimeError('Truncated range response')
            self.downloaded += len(data)
            return data

    def download(self, start, length, path):
        """Stream one archive member with resumption; bound every HTTP request."""
        path = Path(path)
        temporary = path.with_suffix(path.suffix + '.part')
        offset = temporary.stat().st_size if temporary.exists() else 0
        if offset > length:
            raise ValueError(f'Partial download larger than member: {temporary}')
        failures = 0
        while offset < length:
            try:
                end = min(start + length - 1, start + offset + 16 * 1024 * 1024 - 1)
                with self.session.get(URL, headers={'Range': f'bytes={start+offset}-{end}'},
                                      stream=True, timeout=(15, 45)) as response:
                    expected = f'bytes {start+offset}-{end}/'
                    if response.status_code != 206 or not response.headers.get('Content-Range', '').startswith(expected):
                        raise RuntimeError('Server did not honor bounded member request')
                    total = int(response.headers['Content-Range'].rsplit('/', 1)[1])
                    if self.total is not None and total != self.total:
                        raise RuntimeError('Archive changed during transfer')
                    self.total = total
                    last = time.monotonic()
                    with temporary.open('ab') as output:
                        for chunk in response.iter_content(1024 * 1024):
                            if offset + len(chunk) > length:
                                raise ValueError('Response exceeds bounded member size')
                            output.write(chunk)
                            offset += len(chunk)
                            self.downloaded += len(chunk)
                            if time.monotonic() - last > 15:
                                print(f'DOWNLOAD | {path.name} | {offset:,}/{length:,} bytes', flush=True)
                                last = time.monotonic()
                if start + offset != end + 1:
                    raise requests.ConnectionError('Truncated member')
                failures = 0
            except requests.RequestException:
                offset = temporary.stat().st_size if temporary.exists() else 0
                failures += 1
                if failures == 4:
                    raise
                print('RESUME |', path.name, '| bytes:', offset, flush=True)
        if temporary.stat().st_size != length:
            raise RuntimeError('Member download incomplete')
        temporary.replace(path)


def inspect(output, sample_labels=0):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reader = Ranges()
    rows, offset, long_name = [], 0, None
    try:
        for _ in range(2000):
            header = reader.read(offset, 512)
            if not header.strip(b'\x00'):
                break
            entry = tarfile.TarInfo.frombuf(header, 'utf-8', 'surrogateescape')
            start = offset + 512
            if entry.type == tarfile.GNUTYPE_LONGNAME:
                if entry.size > 8192:
                    raise ValueError('Unreasonably long archive filename')
                long_name = reader.read(start, entry.size).rstrip(b'\x00').decode('utf-8')
            elif entry.isfile() or entry.isdir():
                name = long_name or entry.name
                long_name = None
                path = PurePosixPath(name)
                if path.is_absolute() or '..' in path.parts:
                    raise ValueError('Unsafe archive member path')
                row = dict(name=name, size=entry.size, start=start, is_file=entry.isfile())
                rows.append(row)
                print(f"INDEX | {name} | {entry.size:,} bytes", flush=True)
            else:
                raise ValueError(f'Unsupported TAR record {entry.type!r}; inspect before interpreting offsets')
            offset = start + ((entry.size + 511) // 512) * 512
        else:
            raise ValueError('Unexpectedly many tar headers; index not complete')
        payload = dict(source=URL, archive_bytes=reader.total, members=rows,
            transfer_bytes=reader.downloaded)
        (output / 'tar-inventory.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
        samples = [r for r in rows if r['is_file'] and r['name'].lower().endswith('.txt')
                   and not PurePosixPath(r['name']).name.startswith('.')][:sample_labels]
        for row in samples:
            if row['size'] > 16 * 1024 * 1024:
                print('SKIP large annotation:', row['name'], flush=True)
                continue
            path = output / 'annotation-samples' / PurePosixPath(row['name']).name
            if path.exists():
                raise FileExistsError(f'Refusing to overwrite {path}')
            path.parent.mkdir(exist_ok=True)
            data = reader.read(row['start'], row['size'])
            path.write_bytes(data)
            print('LABEL SAMPLE |', path, '| first row:', data.splitlines()[0][:200], flush=True)
        print(f"INDEX COMPLETE | {len(rows)} entries | transferred {reader.downloaded:,} bytes "
              f"of {reader.total:,} archive bytes", flush=True)
        return payload
    finally:
        reader.session.close()


def fetch_members(output, names, max_member_bytes=32 * 1024 * 1024):
    output = Path(output)
    inventory = json.loads((output / 'tar-inventory.json').read_text())
    rows = {r['name']: r for r in inventory['members'] if r['is_file']}
    reader = Ranges()
    try:
        for name in names:
            path = PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or name not in rows:
                raise ValueError('Member must be a safe, exact path from the inspected inventory')
            row = rows[name]
            if row['size'] > max_member_bytes:
                raise ValueError(f'{name} exceeds the explicit per-member download budget')
            target = output / 'source' / path
            if target.exists():
                if target.stat().st_size != row['size']:
                    raise ValueError(f'Incomplete existing download: {target}')
                print('ALREADY DOWNLOADED |', target, flush=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            reader.download(row['start'], row['size'], target)
            if reader.total != inventory['archive_bytes']:
                raise ValueError('Archive changed; rebuild its inventory')
            with target.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            print('DOWNLOADED |', target, '| bytes:', target.stat().st_size, '| SHA256:', digest, flush=True)
    finally:
        reader.session.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('.cache/pdestre-download'))
    parser.add_argument('--sample-labels', type=int, default=0)
    parser.add_argument('--member', action='append', default=[])
    args = parser.parse_args()
    if args.member:
        fetch_members(args.output, args.member)
    else:
        inspect(args.output, args.sample_labels)
