import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from rfdetr_scene_finetune import audit_scene_dataset


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for split in ('train', 'valid', 'test'):
            folder = self.root / split
            folder.mkdir()
            (folder / 'image.jpg').write_bytes(split.encode())
            data = {'categories': [{'id': 0, 'name': 'person'}],
                    'images': [{'id': 1, 'file_name': 'image.jpg', 'width': 100, 'height': 100}],
                    'annotations': [{'id': 1, 'image_id': 1, 'category_id': 0, 'bbox': [10, 10, 30, 70]}]}
            (folder / '_annotations.coco.json').write_text(json.dumps(data))

    def change(self, mutation):
        path = self.root / 'valid' / '_annotations.coco.json'
        data = json.loads(path.read_text())
        mutation(data)
        path.write_text(json.dumps(data))

    def test_valid_structure(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = audit_scene_dataset(self.root)
        self.assertEqual(result['train']['boxes'], 1)

    def test_weak_labels_rejected(self):
        self.change(lambda d: d.update(info={'description': 'weak full-crop boxes'}))
        with self.assertRaises(ValueError):
            audit_scene_dataset(self.root)

    def test_full_frame_boxes_rejected(self):
        self.change(lambda d: d['annotations'][0].update(bbox=[0, 0, 100, 100]))
        with self.assertRaises(ValueError):
            audit_scene_dataset(self.root)

    def test_duplicate_split_rejected(self):
        (self.root / 'valid' / 'image.jpg').write_bytes(b'train')
        with self.assertRaises(ValueError):
            audit_scene_dataset(self.root)

    def test_bad_box_rejected(self):
        self.change(lambda d: d['annotations'][0].update(bbox=[10, 10, 200, 70]))
        with self.assertRaises(ValueError):
            audit_scene_dataset(self.root)

    def test_sequence_leakage_rejected(self):
        for split in ('train', 'valid'):
            path = self.root / split / '_annotations.coco.json'
            data = json.loads(path.read_text())
            data['images'][0]['sequence_id'] = 'same-video'
            path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            audit_scene_dataset(self.root)


if __name__ == '__main__':
    unittest.main()
