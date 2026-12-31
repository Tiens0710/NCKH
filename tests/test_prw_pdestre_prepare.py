"""Real MAT/TXT/video fixtures test format conversion and split integrity."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.io import savemat

from notebooks.people.prw_pdestre_prepare import (
    clip_xywh, discover, group_split, iter_images, mat_strings, parse_pdestre,
    pdestre_records, prepare, prw_records,
)


class MergeTests(unittest.TestCase):
    def workspace(self):
        root = Path(__file__).resolve().parents[1] / '.cache/prw-pdestre-tests'
        root.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(dir=root)

    def fixture(self, folder):
        prw, destre = Path(folder) / 'prw', Path(folder) / 'pdestre'
        (prw / 'frames').mkdir(parents=True)
        (prw / 'annotations').mkdir()
        destre.mkdir()
        train, test = [], []
        for camera in range(1, 7):
            for frame in (0, 100):
                name = f'c{camera}s1_{frame:06d}.jpg'
                (train if camera <= 4 else test).append(name[:-4])
                rng = np.random.default_rng(camera * 1000 + frame)
                Image.fromarray(rng.integers(0, 255, (64, 80, 3), dtype=np.uint8)).save(prw / 'frames' / name)
                savemat(prw / 'annotations' / (name + '.mat'),
                        {'box_new': np.array([[-2, 8, 10, 20, 40], [camera, 40, 10, 20, 40]])})
        savemat(prw / 'frame_train.mat', {'img_index_train': np.array(train, dtype=object).reshape(-1, 1)})
        savemat(prw / 'frame_test.mat', {'img_index_test': np.array(test, dtype=object).reshape(-1, 1)})
        for video in range(6):
            path = destre / f'session-{video}.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10., (64, 48))
            if not writer.isOpened():
                raise RuntimeError('MJPG codec required for the video alignment fixture')
            labels = []
            for frame in range(5):
                rng = np.random.default_rng(100000 + video * 100 + frame)
                writer.write(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))
                labels.append(','.join(map(str, [frame + 1, video, 5, 6, 12, 20] + [0] * 20)))
            writer.release()
            path.with_suffix('.txt').write_text('\n'.join(labels), encoding='utf-8')
        return prw, destre

    def test_hw_order_unknown_id_and_column_frame_checks(self):
        with self.workspace() as folder:
            label = Path(folder) / 'sample.txt'
            label.write_text(','.join(map(str, [0, -1, 5, 6, 20, 12] + [0] * 20)))
            self.assertEqual(parse_pdestre(label, frame_base=0, box_order='xyhw')[0], [([5., 6., 12., 20.], -1)])
            label.write_text(','.join(map(str, [1, -1, 5, 6, 12, 20] + [0] * 20)))
            self.assertEqual(parse_pdestre(label)[0], [([5., 6., 12., 20.], -1)])
            label.write_text(','.join(map(str, [0, -1, 5, 6, 12, 20] + [0] * 20)))
            with self.assertRaisesRegex(ValueError, 'frame_base'):
                parse_pdestre(label, frame_base=1)
            with self.assertRaisesRegex(ValueError, 'columns'):
                parse_pdestre(label, columns=22)
            label.write_text(label.read_text() + '\n' + label.read_text())
            with self.assertRaisesRegex(ValueError, 'repeated'):
                parse_pdestre(label, frame_base=0)

    def test_original_prw_splits_and_unknown_people(self):
        with self.workspace() as folder:
            prw, _ = self.fixture(folder)
            records = prw_records(prw)
            self.assertEqual(len(records), 12)
            self.assertTrue(all(row['boxes'][0][1] == -2 for row in records))
            train_groups = {r['group'] for r in records if r['split'] == 'train'}
            valid_groups = {r['group'] for r in records if r['split'] == 'valid'}
            self.assertFalse(train_groups & valid_groups)
            self.assertEqual({r['key'][:2] for r in records if r['split'] == 'test'}, {'c5', 'c6'})
            savemat(prw / 'annotations/c1s1_000000.jpg.mat',
                    {'box_new': np.array([[933, 8, 10, 20, 40]])})
            self.assertTrue(any(identity == 933 for r in prw_records(prw) for box, identity in r['boxes']))
            missing = prw / 'annotations' / 'c1s1_000000.jpg.mat'
            missing.unlink()
            with self.assertRaises(FileNotFoundError):
                prw_records(prw)

    def test_discover_videos_and_labels_in_separate_directories(self):
        with self.workspace() as folder:
            prw, destre = self.fixture(folder)
            annotations = destre / 'annotations'
            annotations.mkdir()
            for label in list(destre.glob('*.txt')):
                label.rename(annotations / label.name)
            found_prw, found_destre = discover(folder)
            self.assertEqual(found_prw.resolve(), prw.resolve())
            self.assertEqual(found_destre.resolve(), destre.resolve())
            found = discover(folder, prw_root=prw, pdestre_root=destre)
            self.assertEqual(found, (prw, destre))
            # AppleDouble metadata in the official tar is not video/annotation data.
            (destre / '._session-0.avi').write_bytes(b'not a video')
            self.assertEqual(len(pdestre_records(destre, stride=1, max_frames_per_video=1)), 6)

    def test_sampling_and_exact_decoded_frame_alignment(self):
        with self.workspace() as folder:
            _, destre = self.fixture(folder)
            records = pdestre_records(destre, stride=2, max_frames_per_video=3)
            self.assertEqual(len(records), 18)
            for video in {r['video'] for r in records}:
                self.assertEqual({r['frame_index'] for r in records if r['video'] == video}, {0, 2, 4})
                self.assertEqual(len({r['split'] for r in records if r['video'] == video}), 1)
            decoded = list(iter_images(records))
            for row, image in decoded:
                cap = cv2.VideoCapture(str(row['video']))
                try:
                    for _ in range(row['frame_index'] + 1):
                        ok, bgr = cap.read()
                    self.assertTrue(ok)
                    self.assertTrue(np.array_equal(np.array(image), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                finally:
                    cap.release()

    def test_end_to_end_merge_resize_balance_and_source_views(self):
        with self.workspace() as folder:
            prw, destre = self.fixture(folder)
            output = Path(folder) / 'merged'
            manifest = prepare(prw, destre, output, pdestre_stride=1,
                               max_frames_per_video=3, max_image_side=32)
            self.assertTrue(manifest['ready'])
            self.assertEqual(manifest['labels'], 'original_scene_boxes')
            self.assertLessEqual(manifest['splits']['train']['pdestre']['images'],
                                 manifest['splits']['train']['prw']['images'] * .5)
            image_ids, pixel_sets = set(), {}
            for split in ('train', 'valid', 'test'):
                data = json.loads((output / split / '_annotations.coco.json').read_text())
                self.assertEqual({a['category_id'] for a in data['annotations']}, {1})
                self.assertFalse(image_ids & {r['id'] for r in data['images']})
                image_ids.update(r['id'] for r in data['images'])
                pixel_sets[split] = {r['pixel_sha256'] for r in data['images']}
                for row in data['images']:
                    self.assertLessEqual(max(row['width'], row['height']), 32)
                    anns = [a for a in data['annotations'] if a['image_id'] == row['id']]
                    if row['source_dataset'] == 'pdestre':
                        self.assertEqual(anns[0]['bbox'], [2.5, 3., 6., 10.])
                for source in ('prw', 'pdestre'):
                    view = output / 'by-source' / source / split
                    subset = json.loads((view / '_annotations.coco.json').read_text())
                    self.assertTrue(all(r['source_dataset'] == source for r in subset['images']))
                    row = subset['images'][0]
                    resolved = (view / row['file_name']).resolve()
                    original = next(r for r in data['images'] if r['id'] == row['id'])
                    self.assertTrue(resolved.samefile(output / split / original['file_name']))
                    self.assertTrue(resolved.is_relative_to(output))
            self.assertFalse(pixel_sets['train'] & pixel_sets['test'])
            self.assertFalse(pixel_sets['valid'] & pixel_sets['test'])
            with self.assertRaises(FileExistsError):
                prepare(prw, destre, output)

    def test_duplicate_across_official_test_is_rejected(self):
        with self.workspace() as folder:
            prw, destre = self.fixture(folder)
            (prw / 'frames/c5s1_000000.jpg').write_bytes((prw / 'frames/c1s1_000000.jpg').read_bytes())
            output = Path(folder) / 'merged'
            with self.assertRaisesRegex(ValueError, 'Duplicate image pixels across splits'):
                prepare(prw, destre, output, pdestre_stride=1, max_frames_per_video=2)
            self.assertFalse((output / 'dataset-manifest.json').exists())
            self.assertTrue((output / 'prepare-failure.json').is_file())

    def test_session_map_is_complete_and_prevents_cross_split_groups(self):
        with self.workspace() as folder:
            _, destre = self.fixture(folder)
            mapping = {f'session-{i}.avi': f'capture-{i // 2}' for i in range(6)}
            records = pdestre_records(destre, stride=1, max_frames_per_video=1, session_groups=mapping)
            for group in mapping.values():
                self.assertEqual(len({r['split'] for r in records if r['group'] == group}), 1)
            with self.assertRaisesRegex(ValueError, 'Missing recording-session'):
                pdestre_records(destre, session_groups={})

    def test_geometry_and_mat_name_reader(self):
        self.assertEqual(clip_xywh([-2, 3, 12, 10], 20, 20), [0., 3., 10., 10.])
        self.assertIsNone(clip_xywh([30, 3, 12, 10], 20, 20))
        with self.assertRaises(ValueError):
            clip_xywh([0, 0, float('nan'), 10], 20, 20)
        self.assertEqual(mat_strings(np.array(['c1s1_000001'], dtype=object)), ['c1s1_000001'])
        with self.assertRaises(ValueError):
            group_split(['one'])

    def test_rfdetr_reads_both_merged_and_source_specific_views(self):
        from rfdetr.datasets.coco import CocoDetection
        with self.workspace() as folder:
            prw, destre = self.fixture(folder)
            output = Path(folder) / 'merged'
            prepare(prw, destre, output, pdestre_stride=1, max_frames_per_video=2)
            for root in (output, output / 'by-source/prw', output / 'by-source/pdestre'):
                dataset = CocoDetection(root / 'test', root / 'test/_annotations.coco.json',
                                        transforms=None, remap_category_ids=True)
                image, target = dataset[0]
                self.assertEqual(dataset.cat2label, {1: 0})
                self.assertGreater(len(target['boxes']), 0)
                self.assertEqual(set(target['labels'].tolist()), {0})
                self.assertGreater(min(image.size), 0)


if __name__ == '__main__':
    unittest.main()
