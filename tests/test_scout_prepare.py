import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from notebooks.scout_prepare import prepare, image_key, clipped_box, find_root


class ScoutPrepareTests(unittest.TestCase):
    def fixture(self, folder, duplicate=False):
        root = Path(folder) / 'source'
        annotations = root / 'annotations/coco_format'
        annotations.mkdir(parents=True)
        images, boxes = [], []
        for cam in (0, 1, 8):
            target = root / f'images/sequence_1/cam_{cam}'
            target.mkdir(parents=True)
            for frame in range(0, 1200, 10):
                key = f'1{cam:02d}{frame:05d}'
                images.append(dict(id=key, width=32, height=40))
                # Unique colors across all timestamps/cameras, except intentional leakage fixture.
                color = (12, 20, 30) if duplicate else (frame//10, cam*20, 120)
                Image.new('RGB', (32, 40), color).save(target / f'image_{frame}.jpg')
                boxes.append(dict(id=len(boxes)+1, image_id=key, category_id=991,
                                  bbox={'x': -3, 'y': 2, 'w': 20, 'h': 35}))
        (annotations / 'annotations_coco_sequence_1.json').write_text(json.dumps(dict(images=images, annotations=boxes)))
        return root

    def workspace(self):
        base = Path(__file__).resolve().parents[1] / '.cache/scout-tests'
        base.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(dir=base)

    def test_official_image_id_and_bbox_validation(self):
        self.assertEqual(image_key('10300127'), (1, 3, 127))
        with self.assertRaises(ValueError): image_key('wrong')
        self.assertEqual(clipped_box([-3, 2, 20, 35], 32, 40), [0., 2., 17., 35.])
        self.assertIsNone(clipped_box([-1, -1, -1, -1], 32, 40))
        with self.assertRaises(ValueError): clipped_box([0, 0, float('nan'), 1], 32, 40)

    def test_permission_and_pseudo_camera_gates(self):
        with self.assertRaises(PermissionError): prepare('missing', 'missing')
        with self.assertRaises(ValueError): prepare('missing', 'missing', cameras=(8,), access_confirmed=True)

    def test_temporal_views_grouped_person_class_and_no_source_copy(self):
        with self.workspace() as folder:
            source = self.fixture(folder)
            self.assertEqual(find_root(folder), source)
            output = Path(folder) / 'prepared'
            summary = prepare(source, output, cameras=(0, 1), gap_frames=20, max_timepoints=100,
                              access_confirmed=True)
            payloads = {split: json.loads((output / split / '_annotations.coco.json').read_text()) for split in ('train', 'valid', 'test')}
            frame_sets = {split: {r['scout_frame'] for r in p['images']} for split, p in payloads.items()}
            self.assertFalse(frame_sets['train'] & frame_sets['valid'])
            self.assertLess(max(frame_sets['train'])+20, min(frame_sets['valid'])+1)
            self.assertLess(max(frame_sets['valid'])+20, min(frame_sets['test'])+1)
            for split, data in payloads.items():
                self.assertEqual({a['category_id'] for a in data['annotations']}, {1})
                self.assertEqual({a['scout_identity'] for a in data['annotations']}, {991})
                self.assertEqual(len(data['images']), 2*len(frame_sets[split]))
                image = data['images'][0]
                original = source / f"images/sequence_1/cam_{image['scout_camera']}/image_{image['scout_frame']}.jpg"
                self.assertTrue((output / split / image['file_name']).samefile(original))
            self.assertFalse(summary['pseudo_labels_allowed'])
            with self.assertRaises(FileExistsError): prepare(source, output, access_confirmed=True)

    def test_duplicate_pixels_across_splits_rejected(self):
        with self.workspace() as folder:
            source = self.fixture(folder, duplicate=True)
            with self.assertRaisesRegex(ValueError, 'Identical image'):
                prepare(source, Path(folder)/'out', cameras=(0, 1), gap_frames=20, access_confirmed=True)

    def test_missing_real_image_never_becomes_background(self):
        with self.workspace() as folder:
            source = self.fixture(folder)
            (source / 'images/sequence_1/cam_0/image_0.jpg').unlink()
            with self.assertRaises(FileNotFoundError):
                prepare(source, Path(folder)/'out', cameras=(0, 1), gap_frames=20, access_confirmed=True)


if __name__ == '__main__':
    unittest.main()
