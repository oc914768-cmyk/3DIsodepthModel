# Input data and attribution

The three regional snapshots include **30,894 cells before nonuniform selection**. Each compressed CSV is row-aligned with its NPZ. Training uses 10,419 retained cells across all three groups. The raw whole-brain matrices are accessible from the pinned public URLs. No private storage links are needed.

| Files | Region and source | Snapshot | Terms |
|---|---|---:|---|
| DG.csv.gz, DG.npz | Dentate gyrus, source A | 24,894 × 500 | CC BY-NC 4.0 |
| D7.csv.gz, D7.npz | Visceral area (VISC A), source A | 3,000 × 500 | CC BY-NC 4.0 |
| D8.csv.gz, D8.npz | Visceral area (VISC B), source B | 3,000 × 500 | CC BY 4.0 for the source B dataset |

- **Source A.** Allen Institute for Brain Science, Allen Brain Cell Atlas, [MERFISH-C57BL6J-638850](https://alleninstitute.github.io/abc_atlas_access/descriptions/MERFISH-C57BL6J-638850.html), Yao et al., [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). DG and D7 use the same mouse. Uses published reconstructed XYZ, in mm.
- **Source B.** Zhuang laboratory and collaborators, via the Allen Brain Cell Atlas, [Zhuang-ABCA-1](https://alleninstitute.github.io/abc_atlas_access/descriptions/Zhuang-ABCA-1.html), Zhang et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Uses aligned XY and the publisher's estimated section positions in mm.
- **Annotations.** Allen Institute for Brain Science, [Allen CCF and WMB taxonomy](https://alleninstitute.github.io/abc_atlas_access/intro.html), retrieved through the [20241115 ABC Atlas manifest](https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/releases/20241115/manifest.json). Source-specific terms continue to apply to annotations. [release.json](release.json) lists the nine pinned source objects with version, URL, byte size and original MD5. Individual objects have different release dates.

Changes to the sources include region and hemisphere filtering, metadata joins, panel selection, VISC subsampling, and lossless conversion to CSV and NPZ. The attribution above applies to data, separate from the project code. Preserve attribution, changes and the source terms when sharing. No endorsement by the original authors or institutions is implied.

## Reading a snapshot

```python
import numpy as np
import pandas as pd
df = pd.read_csv("data/D7.csv.gz", dtype={"cell_label": str}, float_precision="round_trip")
with np.load("data/D7.npz", allow_pickle=False) as a:
    assert np.array_equal(df.cell_label, a["ids"])
    counts, gene_ids, symbols = a["Y"], a["genes"], a["names"]
```

- `Y` contains measured nonnegative integer counts, cells by genes. The two sources have different gene panels. Each group is trained and scored separately.
- `cell_label` and `ids` are strings. `row` is the zero-based observation index in the source H5AD. `section` is a label, never a coordinate. `x,y,z` are the coordinates used in the comparison. CCF coordinates, layer and cluster metadata are not network inputs.
- DG uses CCF ML < 5.7 mm and the DG structure only. Keep all 16 sections and remove 50 blank probes. D7 uses the same probe rule. D8 uses the previously frozen 500-gene mask in [panel.csv](panel.csv) from 1,122 genes. The column `use` determines the panel in source order. The panel is an input to this study and is never reselected based on these folds.
- VISC uses the same hemisphere rule. Choose the seven most populated sections containing all six annotated layers, breaking ties by ascending Z. Exclude cells with zero panel total, then allocate 3,000 cells across section × layer strata and 4 × 4 XY bins by largest remainder. Sample without replacement with seed 20261218 and restore source row order. Nonuniform selection occurs only after these snapshots are formed.

## Optional reconstruction

The bundled inputs are sufficient for the primary study. To repeat extraction from the original atlas, allow about 11 GB of downloads and additional working space. Run from the project root.

```bash
python -m pip install h5py==3.15.1
python tools/rebuild.py atlas --download
```

To use a local cache, put the files in `atlas/sources/` under the names in the manifest and omit `--download`. The script verifies each object, reconstructs all three cohorts, compares cell IDs, coordinates, annotations, gene order and counts to the distributed inputs, then writes `atlas/rebuilt/`. It refuses to overwrite a previous reconstruction. Reuse the verified cache with a fresh output location if repeating the check. The selection of nonuniform sections is part of [the main pipeline](../src/design.py).
