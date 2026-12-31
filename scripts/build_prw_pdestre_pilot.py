"""Build an explicitly sampled pilot: full PRW + one P-DESTRE clip per date.

The remaining 64 P-DESTRE videos are NOT part of this pilot. This selection is
for integration/initial fine-tuning, not the published full-data benchmark.
"""
import argparse
import concurrent.futures
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inspect_pdestre_tar import fetch_members
from notebooks.people.prw_pdestre_prepare import prepare, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prw-archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / '.cache/prw-pdestre-pilot-coco')
    args = parser.parse_args()
    cache = ROOT / '.cache/pdestre-download'
    inventory = json.loads((cache / 'tar-inventory.json').read_text())
    videos = [r for r in inventory['members'] if r['name'].lower().endswith('.mp4')
              and not PurePosixPath(r['name']).name.startswith('.')]
    selected = {}
    for row in videos:
        date = PurePosixPath(row['name']).stem[:10]
        if date not in selected or row['size'] < selected[date]['size']:
            selected[date] = row
    print(f'PILOT | full PRW + {len(selected)}/{len(videos)} P-DESTRE videos, one shortest clip/date', flush=True)
    prw = ROOT / '.cache/prw-download/source'
    required_roots = {'frames', 'annotations'}
    required_files = {'frame_train.mat', 'frame_test.mat', 'ID_train.mat', 'ID_test.mat', 'readme.txt'}
    with zipfile.ZipFile(args.prw_archive) as archive:
        names = set(archive.namelist())
        if not {'frame_train.mat', 'frame_test.mat'}.issubset(names):
            raise ValueError('Expected the verified original-scene Kaggle PRW archive')
        for member in archive.infolist():
            name = PurePosixPath(member.filename)
            if name.is_absolute() or '..' in name.parts:
                raise ValueError('Unsafe PRW archive path')
            if not name.parts or (name.parts[0] not in required_roots and str(name) not in required_files):
                continue
            if member.is_dir():
                continue
            target = prw / name
            if target.exists():
                if target.stat().st_size != member.file_size:
                    raise ValueError(f'Incomplete PRW member: {target}')
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + '.part')
            with archive.open(member) as source, temporary.open('wb') as output:
                while chunk := source.read(1024 * 1024):
                    output.write(chunk)
            temporary.replace(target)
    print('PRW | original frames/annotations and splits extracted', flush=True)
    members = []
    for video in selected.values():
        stem = PurePosixPath(video['name']).stem
        members += [video['name'], f'P-DESTRE/annotation/{stem}.txt']
    # Each worker streams rather than retaining hundreds of MB in RAM.
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(fetch_members, cache, [name], 1024 * 1024 * 1024) for name in members]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    selection = dict(full_dataset=False, purpose='integration and initial fine-tuning pilot',
        prw='All original frames and annotations; official test retained',
        pdestre_total_videos=len(videos), pdestre_selected_videos=len(selected),
        selection_policy='One shortest original video per recording date; convenience sample, not official benchmark',
        videos=[r['name'] for r in selected.values()], annotation_source=inventory['source'])
    write_json(cache / 'pilot-selection.json', selection)
    manifest = prepare(prw, cache / 'source/P-DESTRE', args.output,
                       pdestre_frame_base=1, pdestre_box_order='xywh')
    manifest['source_selection'] = selection
    write_json(args.output / 'dataset-manifest.json', manifest)
    print('PILOT MERGE COMPLETE |', args.output, flush=True)


if __name__ == '__main__':
    main()
