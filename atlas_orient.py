"""Work out, and apply, the writing-side direction of ATLAS-15k patches.

A patch is a grid of nodes. The cross product of its column step and row step points either
towards the outside of the scroll or towards its centre, and in ATLAS-15k both occur. An ink
reader that expects its layers in one order needs the same choice every time.

Rule: if the grid normal points away from the scroll's centre line (facing > 0), reverse the
columns of x, y and z. After that every patch has the same direction, and the image is not
mirrored.

    python atlas_orient.py build  ATLAS_DIR  CENTRE_LINE_DIR  orientation.csv
    python atlas_orient.py stats  orientation.csv
    python atlas_orient.py export ATLAS_DIR  orientation.csv  OUT_DIR  ID [ID ...]

`export` writes patches as tifxyz surfaces, the format that VC3D and villa's tools read.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

# These two centre lines were drawn on a finer scan of the same scroll than the one ATLAS uses.
CENTRE_LINE_SCALE = {"PHerc0139": 9.362 / 2.399, "PHerc1451": 8.64 / 2.399}


def load_centre_line(folder, scroll):
    """Return the centre line as rows of (z, y, x), sorted by z, or None if there is none."""
    path = os.path.join(folder, f"{scroll}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        points = json.load(f)["control_points"]
    line = np.array([[p["z"], p["y"], p["x"]] for p in points], float)
    line = line[np.argsort(line[:, 0])] / CENTRE_LINE_SCALE.get(scroll, 1.0)
    return line


def patch_facing(row, line, step=4):
    """Return (facing, consistency) for one patch.

    facing: median over the patch of normal . outward direction, from -1 to 1.
    consistency: share of the patch that has the same sign as that median.
    """
    x, y, z = (np.stack([np.asarray(r, np.float32) for r in row[a]])[::step, ::step] for a in "xyz")
    valid = x >= 0
    grid = np.stack([z, y, x], -1)
    normal = np.cross(np.gradient(grid, axis=1), np.gradient(grid, axis=0))

    # Use only nodes away from the border whose four neighbours are all present.
    use = np.zeros_like(valid)
    use[2:-2, 2:-2] = True
    use &= valid
    use[1:] &= valid[:-1]
    use[:-1] &= valid[1:]
    use[:, 1:] &= valid[:, :-1]
    use[:, :-1] &= valid[:, 1:]
    if not use.any():
        return float("nan"), float("nan")

    normal = normal[use]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-9
    height = z[valid].mean()
    centre = [np.interp(height, line[:, 0], line[:, 1]), np.interp(height, line[:, 0], line[:, 2])]
    outward = grid[use][:, 1:] - centre
    outward /= np.linalg.norm(outward, axis=1, keepdims=True) + 1e-9
    dots = (normal[:, 1:] * outward).sum(1)
    facing = float(np.median(dots))
    return facing, float((np.sign(dots) == np.sign(facing)).mean())


def flip_columns(row):
    """Return a copy of the patch with its columns reversed."""
    row = dict(row)
    for axis in "xyz":
        row[axis] = [np.asarray(r, np.float32)[::-1] for r in row[axis]]
    return row


def load_table(path):
    with open(path) as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def orient(row, table):
    """Return the patch in the reading direction. Raises KeyError or ValueError if unknown."""
    flag = table[row["id"]]["flip_columns"]
    if flag not in ("True", "False"):
        raise ValueError(f"no direction known for {row['id']}")
    return flip_columns(row) if flag == "True" else dict(row)


def build(atlas_dir, line_dir, out):
    import pyarrow.parquet as pq

    lines = {}
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "scroll", "facing", "consistency", "flip_columns"])
        for path in sorted(glob.glob(os.path.join(atlas_dir, "**", "*.parquet"), recursive=True)):
            batches = pq.ParquetFile(path).iter_batches(64, columns=["id", "scroll", "x", "y", "z"])
            for row in (r for b in batches for r in b.to_pylist()):
                scroll = row["scroll"]
                if scroll not in lines:
                    lines[scroll] = load_centre_line(line_dir, scroll)
                if lines[scroll] is None:
                    writer.writerow([row["id"], scroll, "", "", ""])
                    continue
                facing, consistency = patch_facing(row, lines[scroll])
                writer.writerow([row["id"], scroll, facing, consistency, facing > 0])


def find_patches(atlas_dir, ids):
    """Yield the ATLAS-15k rows with these ids."""
    import pyarrow.parquet as pq

    left = set(ids)
    for path in sorted(glob.glob(os.path.join(atlas_dir, "**", "*.parquet"), recursive=True)):
        if not left:
            break
        for row in pq.read_table(path, filters=[("id", "in", list(left))]).to_pylist():
            left.discard(row["id"])
            yield row
    if left:
        raise SystemExit(f"not in {atlas_dir}: {', '.join(sorted(left))}")


def write_tifxyz(row, folder):
    """Write one patch as a tifxyz surface: x.tif, y.tif, z.tif and meta.json."""
    import tifffile

    os.makedirs(folder, exist_ok=True)
    grids = {a: np.stack([np.asarray(r, np.float32) for r in row[a]]) for a in "xyz"}
    valid = grids["x"] >= 0
    for axis, grid in grids.items():
        tifffile.imwrite(os.path.join(folder, f"{axis}.tif"), np.where(valid, grid, -1).astype(np.float32))
    meta = {
        "bbox": [[float(grids[a][valid].min()) for a in "xyz"], [float(grids[a][valid].max()) for a in "xyz"]],
        "format": "tifxyz",
        "scale": [0.5, 0.5],          # nodes per voxel: ATLAS nodes are 2 voxels apart
        "type": "seg",
        "uuid": row["id"],
    }
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def export(atlas_dir, table_path, out, ids):
    table = load_table(table_path)
    for row in find_patches(atlas_dir, ids):
        folder = os.path.join(out, f"{row['id']}.tifxyz")
        write_tifxyz(orient(row, table), folder)
        print(folder)


def stats(path):
    table = list(load_table(path).values())
    known = [r for r in table if r["flip_columns"]]
    flips = sum(r["flip_columns"] == "True" for r in known)
    sure = sum(abs(float(r["facing"])) > 0.3 for r in known)
    print(f"{len(table)} patches, {len(known)} with a direction, {flips} need flipping, {sure} with |facing| > 0.3")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "build":
        build(*sys.argv[2:])
    elif len(sys.argv) == 3 and sys.argv[1] == "stats":
        stats(sys.argv[2])
    elif len(sys.argv) > 5 and sys.argv[1] == "export":
        export(*sys.argv[2:5], sys.argv[5:])
    else:
        sys.exit(__doc__)
