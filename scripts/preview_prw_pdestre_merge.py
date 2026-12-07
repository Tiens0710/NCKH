"""Render original ground-truth boxes from the completed merged dataset."""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    dataset = ROOT / '.cache/prw-pdestre-pilot-coco'
    manifest = json.loads((dataset / 'dataset-manifest.json').read_text(encoding='utf-8'))
    if manifest.get('ready') is not True:
        raise RuntimeError('Merged dataset is not complete')
    figure, axes = plt.subplots(2, 2, figsize=(16, 10))
    for column, split in enumerate(('train', 'test')):
        payload = json.loads((dataset / split / '_annotations.coco.json').read_text(encoding='utf-8'))
        by_image = defaultdict(list)
        for annotation in payload['annotations']:
            by_image[annotation['image_id']].append(annotation)
        for row, source in enumerate(('prw', 'pdestre')):
            records = [r for r in payload['images'] if r['source_dataset'] == source and by_image[r['id']]]
            record = records[len(records) // 2]
            axis = axes[row, column]
            with Image.open(dataset / split / record['file_name']) as image:
                axis.imshow(image.convert('RGB'))
            for annotation in by_image[record['id']]:
                x, y, width, height = annotation['bbox']
                axis.add_patch(Rectangle((x, y), width, height, fill=False, edgecolor='#65ff36', linewidth=1.5))
            axis.set_title(f"{source.upper()} | {split.upper()} | {len(by_image[record['id']])} ground-truth boxes\n"
                           + record['source_key'], fontsize=10, pad=12)
            axis.axis('off')
    figure.suptitle('PRW + P-DESTRE: samples from the merged COCO dataset', fontsize=18, fontweight='bold')
    figure.text(.5, .015, 'Green boxes are source ground-truth labels used for training. '
                'P-DESTRE pilot: 11 of 75 videos; RF-DETR training has not started.', ha='center', fontsize=10)
    figure.subplots_adjust(left=.025, right=.985, top=.88, bottom=.07, hspace=.28, wspace=.06)
    output = ROOT / 'artifacts/datasets/prw-pdestre-pilot-preview.png'
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=130)
    plt.close(figure)
    print(output)


if __name__ == '__main__':
    main()
