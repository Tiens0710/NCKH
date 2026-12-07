"""Draw both possible bbox orders on actual source frames for release auditing."""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def main():
    root = Path(__file__).resolve().parents[1] / '.cache/pdestre-download/source/P-DESTRE'
    stem = '14-07-2019-1-1'
    rows = np.loadtxt(root / 'annotation' / (stem + '.txt'), delimiter=',')
    frame = int(rows[:, 0].min())
    boxes = rows[rows[:, 0] == frame, 2:6]
    capture = cv2.VideoCapture(str(root / 'videos' / (stem + '.MP4')))
    try:
        for _ in range(frame):  # Actual archive labels are one-based.
            ok, bgr = capture.read()
        if not ok:
            raise RuntimeError('Cannot decode annotated frame')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
    figure, axes = plt.subplots(1, 2, figsize=(16, 6))
    for axis, order in zip(axes, ('xywh', 'xyhw')):
        axis.imshow(rgb)
        for x, y, a, b in boxes:
            width, height = (a, b) if order == 'xywh' else (b, a)
            axis.add_patch(Rectangle((x, y), width, height, fill=False, edgecolor='lime', linewidth=1.5))
        axis.set_title(f'Original TXT interpreted as {order} | label frame {frame} (1-based)')
        axis.axis('off')
    figure.tight_layout()
    path = root.parents[1] / 'box-order-audit.png'
    figure.savefig(path, dpi=120)
    print(path)


if __name__ == '__main__':
    main()
