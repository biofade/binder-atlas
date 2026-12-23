# binder-atlas

Portable analysis, verification, and figure-generation code for **A curated atlas of protein binder candidates, assay labels and predicted interfaces** (`v1.1.0`).

The complete audited data archive (curated tables, data dictionary, figure source data, and 600-DPI/vector figures) is hosted on Zenodo at [10.5281/zenodo.25555174](https://doi.org/10.5281/zenodo.25555174).

## Contents

- `code/` — portable analysis and reproducibility scripts (`reproduce_clean_atlas.py`, `reproduce_final_stage.py`, `48_hotspot_q.py`, `71_epitope_permutation.py`, `p1_het_analysis.py`, `feature_utils.py`, `sequence_metrics.py`; legacy `18_epitope_analysis.py` retained for provenance).
- `figure_scripts/` — scripts generating Figures 1–5.
- `requirements.txt` — pinned Python dependencies.
- `CITATION.cff` — citation metadata.
- `LICENSE` — MIT license for code.

## Quick Start

```bash
python -m pip install -r requirements.txt
python code/reproduce_clean_atlas.py
python code/reproduce_final_stage.py
```

Download and unpack `binder-atlas-v1.1.0.zip` from Zenodo ([10.5281/zenodo.25555174](https://doi.org/10.5281/zenodo.25555174)) and run scripts against its `02_原始数据/` and `03_表格/` paths (see each script's `--help`).

## Licenses & Citation

- **Code:** MIT License
- **Curated data, documentation, and figures (Zenodo):** CC BY 4.0
- Please cite the associated article and the Zenodo archive ([10.5281/zenodo.25555174](https://doi.org/10.5281/zenodo.25555174)).
