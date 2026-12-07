"""Synchronize the standalone trainer into the self-contained Kaggle notebook."""

import ast
import json
from pathlib import Path


base = Path(__file__).resolve().parent
notebook_path = base / "rfdetr_clean_two_epochs.ipynb"
trainer_path = base / "rfdetr_train_two_epochs.py"
notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
trainer_source = trainer_path.read_text(encoding="utf-8")

# Dataset attachments are managed in Kaggle's notebook UI. Preserve them when
# synchronizing local code; KaggleHub cannot attach a new dataset in a committed run.
notebook["metadata"]["kaggle"]["isInternetEnabled"] = True

cell = next(cell for cell in notebook["cells"] if cell.get("id") == "clean-4")
source = cell["source"]
assignment_index = next(
    index for index, line in enumerate(source) if line.startswith("TRAIN_PROGRAM = ")
)
source[assignment_index] = f"TRAIN_PROGRAM = {trainer_source!r}\n"
cell["source"] = source
ast.parse(trainer_source, filename=trainer_path.name)
for code_cell in notebook["cells"]:
    if code_cell.get("cell_type") == "code":
        ast.parse("".join(code_cell["source"]), filename=code_cell.get("id", "cell"))

notebook_path.write_text(
    json.dumps(notebook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
print(f"Synchronized and syntax-checked {trainer_path.name} into {notebook_path.name}")
