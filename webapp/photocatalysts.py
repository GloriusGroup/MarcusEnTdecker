"""The photocatalyst library of entdecker (entdecker/data/photocatalysts.csv), with drawings.

Table: written by scripts/build_photocatalysts.py, read by entdecker.library.
Drawings: data/pc_structures/<id>.png, where present.
"""

from __future__ import annotations

import importlib.resources as ir
from typing import Optional

from entdecker.library import (COLUMNS, get_photocatalyst,  # noqa: F401
                               load_photocatalysts_df, records as photocatalysts)


def structure_image(pc_id: str) -> Optional[bytes]:
    """pc_structures/<id>.png for a table id, or None. Only table ids are looked up."""
    pc = get_photocatalyst(pc_id)
    if pc is None:
        return None
    image = ir.files("webapp.data").joinpath("pc_structures", f"{pc['id']}.png")
    return image.read_bytes() if image.is_file() else None
