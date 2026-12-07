import importlib.util
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image


SCRIPT = Path(__file__).with_name("rfdetr_crowdhuman_citypersons_finetune.py")
spec = importlib.util.spec_from_file_location("rfdetr_crowd_city", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ConverterTests(unittest.TestCase):
    def test_clip_box_to_image(self):
        self.assertEqual(module._clip_xywh([-5, 10, 20, 100], 100, 80), [0.0, 10.0, 15.0, 70.0])
        self.assertIsNone(module._clip_xywh([0, 0, 0, 10], 100, 80))

    def test_mat_field_walks_nested_cells(self):
        record = np.array([[{"city_name": "city", "im_name": "f.png", "bbs": [[1, 2, 3]]}]],
                          dtype=object)
        self.assertEqual(module._citypersons_field(record, "city_name"), "city")
        self.assertEqual(module._citypersons_field(record, "im_name"), "f.png")

    def test_citypersons_anonymous_cell_layout(self):
        record = np.empty((1, 3), dtype=object)
        record[0, 0] = "frankfurt"
        record[0, 1] = "frankfurt_000001_000002_leftImg8bit.png"
        record[0, 2] = np.array([[1, 5, 7, 20, 35, 9, 5, 7, 18, 34]], dtype=float)
        city, image_name, boxes = module._citypersons_cell_fallback(record)
        self.assertEqual(city, "frankfurt")
        self.assertEqual(image_name, "frankfurt_000001_000002_leftImg8bit.png")
        self.assertEqual(boxes.shape, (1, 10))

    def test_read_citypersons_mat_struct_record(self):
        fake_scipy = types.ModuleType("scipy")
        fake_io = types.ModuleType("scipy.io")
        fake_scipy.io = fake_io
        fake_io.loadmat = lambda *_args, **_kwargs: {
            "anno_train_aligned": np.array([{
                "city_name": "frankfurt",
                "im_name": "frankfurt_000001_000002_leftImg8bit.png",
                "bbs": np.array([[1, 2, 3, 4, 5, 9, 2, 3, 4, 5]], dtype=float),
            }], dtype=object)
        }
        with patch.dict("sys.modules", {"scipy": fake_scipy, "scipy.io": fake_io}):
            records = list(module._read_citypersons_mat(Path("synthetic.mat")))
        self.assertEqual(records[0][0], "frankfurt")
        self.assertEqual(records[0][1], "frankfurt_000001_000002_leftImg8bit.png")
        self.assertEqual(records[0][2].shape, (1, 10))

    def test_read_normalized_yolo_person_box(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp_dir:
            label = Path(temp_dir) / "sample.txt"
            label.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
            self.assertEqual(
                module._read_yolo_person_labels(label, 100, 80),
                [[25.0, 20.0, 50.0, 40.0]],
            )

    def test_end_to_end_conversion_with_citypersons_yolo(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp_dir:
            root = Path(temp_dir)
            crowd_root = root / "crowdhuman"
            city_root = root / "citypersons"
            for folder in (
                crowd_root / "train" / "Images", crowd_root / "val" / "Images",
                city_root / "data" / "images" / "train",
                city_root / "data" / "images" / "val",
                city_root / "data" / "labels" / "train",
                city_root / "data" / "labels" / "val",
            ):
                folder.mkdir(parents=True)
            for index, (image_id, folder) in enumerate((
                ("ch_train", crowd_root / "train" / "Images"),
                ("ch_val", crowd_root / "val" / "Images"),
            )):
                Image.new("RGB", (100, 80), (index * 40, index * 30, index * 20)).save(
                    folder / f"{image_id}.jpg"
                )
            for path, image_id in (
                (crowd_root / "annotation_train.odgt", "ch_train"),
                (crowd_root / "annotation_val.odgt", "ch_val"),
            ):
                path.write_text(json.dumps({"ID": image_id, "gtboxes": [
                    {"tag": "person", "fbox": [5, 4, 30, 60], "extra": {"ignore": 0}},
                ]}) + "\n", encoding="utf-8")
            for split, color in (("train", (70, 20, 10)), ("val", (90, 25, 15))):
                Image.new("RGB", (100, 80), color).save(
                    city_root / "data" / "images" / split / f"city_{split}.jpg"
                )
                (city_root / "data" / "labels" / split / f"city_{split}.txt").write_text(
                    "0 0.5 0.5 0.5 0.5\n", encoding="utf-8"
                )

            with patch.object(module, "CROWDHUMAN_ROOT", crowd_root), \
                 patch.object(module, "CITYPERSONS_ROOT", city_root), \
                 patch.object(module, "CITYPERSONS_FORMAT", "auto"), \
                 patch.object(module, "COPY_IMAGES_IF_SYMLINK_UNAVAILABLE", True):
                output = root / "prepared-yolo"
                manifest = module.prepare_combined_dataset(output)
                report = module.audit_prepared_dataset(output)

            self.assertEqual(manifest["sources"]["citypersons_format"], "yolo")
            self.assertEqual(manifest["splits"]["train"]["citypersons_images"], 1)
            self.assertEqual(report["valid"]["person_boxes"], 2)
            valid_payload = json.loads(
                (output / "valid" / "_annotations.coco.json").read_text(encoding="utf-8")
            )
            city_box = next(a["bbox"] for a in valid_payload["annotations"]
                            if valid_payload["images"][a["image_id"] - 1]["source"] == "citypersons_yolo")
            self.assertEqual(city_box, [25.0, 20.0, 50.0, 40.0])

    def test_end_to_end_conversion_and_audit(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp_dir:
            root = Path(temp_dir)
            crowd_root = root / "crowdhuman"
            city_root = root / "citypersons"
            left_root = root / "cityscapes" / "leftImg8bit"
            for folder in (
                crowd_root / "train" / "Images", crowd_root / "val" / "Images",
                city_root / "annotations", left_root / "train" / "town",
                left_root / "val" / "town",
            ):
                folder.mkdir(parents=True)
            for index, (name, folder) in enumerate((
                ("ch_train", crowd_root / "train" / "Images"),
                ("ch_val", crowd_root / "val" / "Images"),
                ("town_000_train_leftImg8bit", left_root / "train" / "town"),
                ("town_000_val_leftImg8bit", left_root / "val" / "town"),
            )):
                Image.new("RGB", (64, 48), (index * 40, index * 30, index * 20)).save(
                    folder / f"{name}.jpg"
                )
            train_odgt = crowd_root / "train" / "annotation_train.odgt"
            valid_odgt = crowd_root / "val" / "annotation_val.odgt"
            for path, image_id in ((train_odgt, "ch_train"), (valid_odgt, "ch_val")):
                path.write_text(json.dumps({"ID": image_id, "gtboxes": [
                    {"tag": "person", "fbox": [2, 3, 20, 40], "extra": {"ignore": 0}},
                    {"tag": "mask", "fbox": [30, 3, 20, 40], "extra": {"ignore": 1}},
                ]}) + "\n", encoding="utf-8")
            city_train_mat = city_root / "annotations" / "anno_train.mat"
            city_valid_mat = city_root / "annotations" / "anno_val.mat"
            city_train_mat.touch()
            city_valid_mat.touch()

            fake_mat = {
                str(city_train_mat): [{"city_name": "town", "im_name": "town_000_train_leftImg8bit.jpg",
                                      "bbs": np.array([[1, 1, 2, 20, 30, 7, 1, 2, 19, 29],
                                                       [5, 30, 2, 20, 20, 8, 30, 2, 20, 20]])}],
                str(city_valid_mat): [{"city_name": "town", "im_name": "town_000_val_leftImg8bit.jpg",
                                      "bbs": np.array([[2, 1, 2, 20, 30, 7, 1, 2, 19, 29]])}],
            }
            fake_scipy = types.ModuleType("scipy")
            fake_io = types.ModuleType("scipy.io")
            fake_io.loadmat = lambda path, **kwargs: {"anno_train_aligned": np.array(
                fake_mat[str(path)], dtype=object)}
            fake_scipy.io = fake_io

            def loadmat(path, **kwargs):
                key = str(path)
                variable = "anno_train_aligned" if "train" in key else "anno_val_aligned"
                return {variable: np.array(fake_mat[key], dtype=object)}

            fake_io.loadmat = loadmat
            with patch.object(module, "CROWDHUMAN_ROOT", crowd_root), \
                 patch.object(module, "CITYPERSONS_ROOT", city_root), \
                 patch.object(module, "CITYSCAPES_LEFTIMG_ROOT", root / "cityscapes"), \
                 patch.object(module, "COPY_IMAGES_IF_SYMLINK_UNAVAILABLE", True), \
                 patch.dict("sys.modules", {"scipy": fake_scipy, "scipy.io": fake_io}):
                output = root / "prepared"
                manifest = module.prepare_combined_dataset(output)
                report = module.audit_prepared_dataset(output)

            self.assertEqual(manifest["splits"]["train"]["images"], 2)
            self.assertEqual(manifest["splits"]["valid"]["images"], 2)
            self.assertEqual(report["train"]["person_boxes"], 2)
            self.assertEqual(report["train"]["ignored_regions"], 2)
            self.assertTrue((output / "train" / "_annotations.coco.json").is_file())


if __name__ == "__main__":
    unittest.main()
