"""Inspect current clothing color estimation on one previously detected frame."""
import json
import math
from pathlib import Path

import cv2
import numpy as np

from backend.ai.clothing.clothing_colors import estimate_clothing_colors


def main():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / 'test_data/clothing-color-demo/detections.json').read_text(encoding='utf-8'))
    sample = next(frame for frame in data['frames'] if frame['frame_index'] == 36)
    detection = sample['detections'][0]
    capture = cv2.VideoCapture(str(root / 'test_data/people-detection.mp4'))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, sample['frame_index'])
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        raise RuntimeError('Cannot read source frame')
    box = detection['xyxy']
    colors = estimate_clothing_colors(frame, box)
    output = root / 'outputs/clothing-one-frame'
    output.mkdir(parents=True, exist_ok=True)
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    annotated = frame.copy()
    cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 210, 0), 2)
    crops = []
    for part, start, end, color in [('upper', .23, .52, (0, 220, 255)), ('lower', .52, .70, (255, 200, 0))]:
        left, right = math.floor(x1 + width * .25), math.ceil(x1 + width * .75)
        top, bottom = math.floor(y1 + height * start), math.ceil(y1 + height * end)
        cv2.rectangle(annotated, (left, top), (right, bottom), color, 2)
        cv2.putText(annotated, part + ': ' + colors[part]['name'], (max(0, int(x1) - 115), max(15, top - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
        crop = frame[top:bottom, left:right]
        crops.append(cv2.resize(crop, (180, 130), interpolation=cv2.INTER_NEAREST))
    detail = cv2.hconcat(crops)
    cv2.imwrite(str(output / 'frame-36-analysis.jpg'), annotated)
    cv2.imwrite(str(output / 'sampled-regions.jpg'), detail)
    result = {'frame_index': 36, 'time_seconds': sample['time_seconds'], 'box_source': 'saved RetinaNet detection',
              'person_score': detection['score'], 'xyxy': box, 'colors': colors}
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
