# ATLAS-15k with a reading direction for every patch

[ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) holds 14,678 traced patches of the written surface from 28 Herculaneum scrolls. It places the surface, but its grids point both ways: half have their normal towards the outside of the scroll and half towards the centre, and the dataset has no field that says which. An ink reader wants its layers in one order, so about half the patches reach it back to front.

`orientation.csv` gives the direction for 14,489 patches in 27 scrolls. Applying it takes one line. The documented reader-v3 command reads both directions (`--direction both`) and leaves you to judge which is right; with the table, one reading is enough. The tools here also export the oriented patches as tifxyz surfaces and read them on a CPU.

![Four patches: scan, published ink map, reading with the table, reading the opposite way](pp_examples.png)

*Four of the 42 test patches. White is predicted ink, with the same contrast in both readings. Blue marks places the published map does not cover. The opposite reading is mirrored back so that the places line up. The published maps for 0841 and 0814 come from separate 2.4 µm scans; those for 0800 and 1447 come from reader-v3 itself.*

## Does it help?

I read 42 patches in both directions with reader-v3 and compared them with ink maps already published for the same places (99,139 points, 14.5% ink). Pooled AUC, where 0.5 is chance:

| Compared with | Patches | With the table | As stored | Opposite to the table |
|---|---|---|---|---|
| Maps from independent 2.4 µm scans (0814, 0841) | 20 | **0.732** | 0.622 | 0.560 |
| Published reader-v3 maps (0800, 1447, 0306B) | 22 | **0.925** | 0.902 | 0.612 |
| All | 42 | **0.844** | 0.795 | 0.589 |

The table's direction won in 41 of the 42. The first row is the fairer test. The second compares reader-v3 with its own published output, so it checks direction and rendering, not ink.

**Why not read both ways and keep the one with more ink?** Because more ink does not mean the right direction. I read 184 patches from four scrolls (0211, 0343, 0358 and 0800) both ways. Choosing the direction with more ink above 0.6 was right in only 39 of the 105 patches where the two amounts differed (37%). It ranged from 10 of 41 in 0358 to 16 of 28 in 0343.

## Is the direction right?

I compared the patches with published segments that cover the same surface. The rule was right for 507 of 518 patches (97.9%) in 7 scrolls, and for 492 of the 494 where `|facing|` is above 0.3 (99.6%). As stored, 336 of the 518 (64.9%) pointed the right way; across the whole set it is 7,188 of 14,489 (49.6%).

I also recomputed the table with centre lines drawn by someone else, Alexey Drobkov, which exist for 10 of the scrolls. The direction was the same for 6,469 of 6,535 patches (99.0%), and for 99.6% of those with `|facing|` above 0.3. So the result does not depend on one set of lines. That second table is here too, as `orientation_mit.csv`.

The first check caught an error of mine. The centre lines for 0139 and 1451 are drawn on a finer scan than the one ATLAS uses, and before I rescaled them only 69% of 0139 came out right.

## Use it

```python
from atlas_orient import find_patches, load_table, orient

table = load_table("orientation.csv")
patch = next(find_patches("ATLAS_DIR", ["PHerc0841-x03871-y03270-z14362"]))
patch = orient(patch, table)      # now in the reading direction
```

To write patches as tifxyz surfaces, already in the reading direction:

```
python atlas_orient.py export ATLAS_DIR orientation.csv out/ PHerc0841-x03871-y03270-z14362
```

I checked that `vc_reader.tifxyz` opens the result.

To read a patch in both directions on a CPU, you also need a [reader-v3](https://huggingface.co/domenicor046/reader-v3) checkpoint:

```
python read_patch.py --atlas ATLAS_DIR --model reader-v3.pth --id PHerc0841-x03871-y03270-z14362 --both
```

It fetches only the scan chunks the patch touches. On 4 CPU cores the whole command took 37 seconds, most of it start-up; in bulk a patch takes about 1.3 seconds. `ATLAS_DIR` can hold any subset of the ATLAS-15k parquet files.

### Install

The table and the export need only `numpy`, `pyarrow` and `tifffile`. Reading also needs Python 3.14 and villa's `vesuvius` package, which compiles `vc-reader`. I tested these steps in an empty environment on Ubuntu 24.04 with villa commit `ecd2c46`. Compiling took about ten minutes on 4 cores.

```
sudo apt-get install libblosc-dev libblosc2-dev libboost-dev libconcurrentqueue-dev libzstd-dev liblz4-dev \
    libsqlite3-dev nlohmann-json3-dev libcurl4-openssl-dev zlib1g-dev libtiff-dev libpng-dev libjpeg-dev pkg-config
pip install "vc-reader @ git+https://github.com/ScrollPrize/villa.git@ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce#subdirectory=vc_reader" \
    --config-settings=cmake.define.VC_READER_ENABLE_CUDA=OFF
pip install "vesuvius[volume-only] @ git+https://github.com/ScrollPrize/villa.git@ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce#subdirectory=vesuvius"
pip install -r requirements.txt
```

| Column | Meaning |
|---|---|
| `facing` | Median of (grid normal · outward direction) over the patch, from -1 to 1. Outward is measured from the scroll's centre line. |
| `consistency` | Share of the patch with the same sign. |
| `flip_columns` | True: reverse the columns of `x`, `y` and `z`. Empty: unknown. |

`python atlas_orient.py build ATLAS_DIR CENTRE_LINE_DIR orientation.csv` makes the table again. `CENTRE_LINE_DIR` holds one file per scroll, named like `PHerc0841.json`. `centre_lines.csv` lists which line was used for each scroll, with its checksum.

## Limits

- 426 of the 518 checked patches are in one scroll, 0139. The other six scrolls have 92 between them.
- The check assumes that the published segments face the written side.
- PHerc. 9B (189 patches) has no centre line, so it has no direction.
- Be careful below `|facing|` 0.3. That is 1,234 patches, mostly where the papyrus is folded or crushed.
- `orient` sets which face comes first. It does not say which end of the scroll is up.
- The accuracy test uses one reader and five scrolls: 15 patches in 0814, 11 in 1447, 10 in 0800, 5 in 0841 and 1 in 0306B.

## Credits

ATLAS-15k by Qualzz20 (MIT). Reader-v3 by Domenico Russo (MIT). Scans, published segments, ink maps and the `vesuvius` package from the Vesuvius Challenge. Centre lines from version 2.9 of the [center lines collection](https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines): 26 from Chase Hendrick's Scrolls Center Finder (CC BY-NC 4.0) and one, for 0139, from the Vesuvius Challenge open data (CC BY-NC 4.0). Cross-check lines from [Alexey Drobkov's repository](https://github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici) (MIT). Made with substantial help from Claude.

## Licence

- **Code and `orientation_mit.csv`: MIT.** The second table covers 6,535 patches in 10 scrolls and uses only the MIT centre lines.
- **`orientation.csv` and `centre_lines.csv`: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**, with the credit above, because they come from centre lines under that licence.
