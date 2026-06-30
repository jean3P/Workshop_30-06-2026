#!/usr/bin/env python3
"""Embed the two slide PNGs directly into the workshop notebook as
base64 data URIs. After running this once, the notebook is fully
self-contained: it renders the diagrams without needing
examples/slides/ on disk and without running any download cell.

Run on genepi-3:
    cd ~/repos/pol/workshop
    python3 embed_slides.py

Modifies wan22_audio_workshop.ipynb in place (backup written to .bak).
Safe to re-run: idempotent on already-embedded cells.
"""

import base64
import json
import shutil
import sys
from pathlib import Path

NB_PATH    = Path("wan22_audio_workshop.ipynb")
SLIDES_DIR = Path("examples/slides")

SLIDES = [
    "Overview-Wan2.2-S2v.png",
    "Pipeline_audio_injection-Wan2.2-S2V.png",
]

# --- Sanity checks ---------------------------------------------------
if not NB_PATH.exists():
    sys.exit(f"ERROR: {NB_PATH} not found. Run from ~/repos/pol/workshop")

for name in SLIDES:
    if not (SLIDES_DIR / name).exists():
        sys.exit(
            f"ERROR: {SLIDES_DIR / name} not found.\n"
            f"Run the slide-download cell of the notebook first, "
            f"or rsync the PNGs into {SLIDES_DIR}/"
        )

# --- Backup ----------------------------------------------------------
backup = NB_PATH.with_suffix(NB_PATH.suffix + ".bak")
shutil.copy(NB_PATH, backup)
print(f"Backup: {backup}")

# --- Encode PNGs as base64 ------------------------------------------
encoded = {}
for name in SLIDES:
    raw = (SLIDES_DIR / name).read_bytes()
    encoded[name] = base64.b64encode(raw).decode("ascii")
    print(f"  {name}: {len(raw)/1024:>7.1f} KB  ->  "
          f"{len(encoded[name])/1024:>7.1f} KB base64")

# --- Load notebook --------------------------------------------------
with NB_PATH.open() as f:
    nb = json.load(f)

# --- Patch markdown image references --------------------------------
patched = 0
already_embedded = 0
removed_indices = []

for i, cell in enumerate(nb["cells"]):
    src = "".join(cell["source"])

    if cell["cell_type"] == "markdown":
        new_src = src
        for name in SLIDES:
            path_ref = f"examples/slides/{name}"
            if path_ref in new_src:
                data_uri = f"data:image/png;base64,{encoded[name]}"
                new_src = new_src.replace(path_ref, data_uri)
                patched += 1
            elif f"base64,{encoded[name][:32]}" in new_src:
                already_embedded += 1
        if new_src != src:
            cell["source"] = new_src.splitlines(keepends=True)

    elif cell["cell_type"] == "code":
        # The slide-download cell becomes unnecessary once images are
        # embedded. Recognise it by the comment header we wrote earlier.
        if "Download the two slide diagrams" in src:
            removed_indices.append(i)

# Remove obsolete download cell(s), back-to-front so indices stay valid.
for i in reversed(removed_indices):
    print(f"Removing obsolete slide-download cell at index {i}")
    del nb["cells"][i]

# --- Save ------------------------------------------------------------
with NB_PATH.open("w") as f:
    json.dump(nb, f, indent=1)

print()
print(f"  patched references:   {patched}")
print(f"  already embedded:     {already_embedded}")
print(f"  total cells now:      {len(nb['cells'])}")
nb_size_kb = NB_PATH.stat().st_size / 1024
print(f"  notebook size:        {nb_size_kb:.1f} KB")
print()
print("Done. In Jupyter: close the open notebook tab, then re-open it.")
print("The diagrams will now render immediately, before any cell runs.")
