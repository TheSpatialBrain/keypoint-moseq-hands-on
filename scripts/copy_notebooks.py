"""Make your own copies of the notebooks, which git ignores.

`notebooks/03_fit_model.ipynb` is copied to `notebooks/my_03_fit_model.ipynb`, and so
on. A copy that already exists is never replaced, so your work is safe.

    uv run python scripts/copy_notebooks.py
"""

import shutil
from pathlib import Path

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"

for original in sorted(NOTEBOOKS.glob("0*.ipynb")):
    copy = original.with_name(f"my_{original.name}")
    if copy.exists():
        print(f"kept     {copy.name} (already there)")
    else:
        shutil.copyfile(original, copy)
        print(f"created  {copy.name}")
