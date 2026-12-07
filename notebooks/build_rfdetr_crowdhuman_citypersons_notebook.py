"""Build a self-contained Kaggle notebook from the tested training script."""

import ast
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "rfdetr_crowdhuman_citypersons_finetune.py"
NOTEBOOK = HERE / "rfdetr_crowdhuman_citypersons_finetune.ipynb"
source = SCRIPT.read_text(encoding="utf-8")
prefix, remainder = source.split("def _find_unique", maxsplit=1)
helpers, _main = ("def _find_unique" + remainder).split("\ndef main():", maxsplit=1)
ast.parse(source, filename=SCRIPT.name)


def markdown(cell_id, text):
    return {"cell_type": "markdown", "id": cell_id,
            "metadata": {}, "source": text.splitlines(keepends=True)}


def code(cell_id, text):
    return {"cell_type": "code", "execution_count": None,
            "id": cell_id, "metadata": {}, "outputs": [],
            "source": text.splitlines(keepends=True)}


cells = [
    markdown("overview", """# RF-DETR Medium fine-tuning — CrowdHuman + CityPersons

Fine-tune the standard RF-DETR Medium pretrained weights for one `person` class. CrowdHuman ODGT and the official CityPersons MAT annotations are converted to COCO; only train splits feed training and the held-out validation splits remain separate. The matching Cityscapes `leftImg8bit` images are required because CityPersons annotations contain labels, not image pixels. This is not training from scratch and does not use OSNet or the old crop-box checkpoint.

## Kaggle inputs

1. Attach CrowdHuman (`leducnhuan/crowdhuman`) with `annotation_train.odgt`, `annotation_val.odgt`, and its train/validation images.
2. Attach City Persons Annotations (`wildred/city-persons-annotations`) with `anno_train.mat` and `anno_val.mat`.
3. Attach CityPersons_trainvaltest (`leducnhuan/citypersons-trainvaltest`) for matching `leftImg8bit/train` and `leftImg8bit/val` images. The test split is not used. These annotations/image sources are separate Kaggle inputs but form one CityPersons dataset.
4. GPU and Internet must be enabled. The config defaults to up to five epochs and `RUN_TRAIN=True`; Run All converts/audits the data, previews boxes, then fine-tunes. Defaults use the Kaggle slugs above; edit the three roots only if Kaggle mounted different folder names.

The conversion symlinks images into `/kaggle/working` where supported rather than copying the full datasets. It checks labels, image bounds, and split leakage before training. RF-DETR writes a resumable `last.ckpt` each epoch and an archive checkpoint every two epochs; a run manifest is also saved under `/kaggle/working`. Download or save a Kaggle version to keep them after the session ends.
"""),
    code("config", prefix),
    code("functions", helpers),
    code("prepare-audit", "DATASET_MANIFEST = prepare_combined_dataset()\nDATASET_AUDIT = audit_prepared_dataset()\n"),
    code("preview", "preview_dataset(samples_per_split=4)\n"),
    code("train", """if RUN_TRAIN:
    TRAIN_RESULT_DIR = train_model(epochs=EPOCHS)
else:
    print("Training is OFF. Inspect the dataset audit and preview first.")
    print("When ready: set RUN_TRAIN=True in the config cell, then run this cell.")
"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kaggle": {
            "accelerator": "gpu",
            "dataSources": [],
            "isGpuEnabled": True,
            "isInternetEnabled": True,
            "language": "python",
            "sourceType": "notebook",
        },
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

for cell in cells:
    if cell["cell_type"] == "code":
        ast.parse("".join(cell["source"]), filename=cell["id"])

NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Built and syntax-checked {NOTEBOOK}")
