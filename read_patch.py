"""Read ATLAS-15k patches on a CPU, in the direction given by orientation.csv.

    python read_patch.py --atlas ATLAS_DIR --table orientation.csv --model reader-v3.pth \
        --id PHerc0841-x03871-y03270-z14362 --both --out out/

Writes <id>.png: the scan, the reading and, with --both, the reading in the wrong direction.
Only the scan chunks that the patch touches are downloaded. The model code comes from the
`vesuvius` package in https://github.com/ScrollPrize/villa.
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests
import torch
from scipy.ndimage import distance_transform_edt, map_coordinates

from atlas_orient import find_patches, flip_columns, load_table, orient

LAYERS = 17        # layers the reader takes, one voxel apart, centred on the surface
NODE_STEP = 2      # voxels between neighbouring ATLAS nodes


class Scan:
    """Reads boxes from an uncompressed uint8 OME-Zarr level over https."""

    def __init__(self, url, threads=16):
        self.url = url.rstrip("/")
        self.session = requests.Session()
        self.session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=threads, max_retries=5))
        meta = self.session.get(f"{self.url}/.zarray", timeout=30).json()
        self.chunk = meta["chunks"][0]
        self.pool = ThreadPoolExecutor(threads)

    def _chunk(self, key):
        reply = self.session.get(f"{self.url}/{'/'.join(map(str, key))}", timeout=60)
        if reply.status_code in (403, 404):        # empty chunks are not stored
            return key, None
        reply.raise_for_status()
        return key, np.frombuffer(reply.content, np.uint8).reshape((self.chunk,) * 3)

    def sample(self, points):
        """Trilinear samples at points (..., zyx)."""
        flat = points.reshape(-1, 3)
        c = self.chunk
        low = np.maximum(np.floor(flat.min(0)).astype(int) // c, 0)
        shape = (np.floor(flat.max(0)).astype(int) + 1) // c + 1 - low
        corners = np.concatenate([np.floor(flat).astype(int) // c, (np.floor(flat).astype(int) + 1) // c])
        corners = corners[(corners >= 0).all(1)]
        keys = [tuple(int(v) for v in k) for k in np.unique(corners, axis=0)]
        box = np.zeros(shape * c, np.uint8)
        for key, data in self.pool.map(self._chunk, keys):
            if data is not None:
                z, y, x = (np.array(key) - low) * c
                box[z:z + c, y:y + c, x:x + c] = data
        return map_coordinates(box, (flat - low * c).T, order=1, output=np.float32).reshape(points.shape[:-1])


def render(scan, row):
    """Return (layers, mask): the scan on LAYERS surfaces parallel to the patch, one pixel per voxel."""
    x, y, z = (np.stack([np.asarray(r, np.float32) for r in row[a]]) for a in "xyz")
    valid = x >= 0
    nodes = np.stack([z, y, x], -1)
    if not valid.all():
        nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        nodes = nodes[tuple(nearest)]
    size = (valid.shape[1] * NODE_STEP, valid.shape[0] * NODE_STEP)
    surface = cv2.resize(nodes, size, interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(valid.astype(np.float32), size, interpolation=cv2.INTER_LINEAR) > 0.99
    smooth = cv2.GaussianBlur(surface, (0, 0), 4)
    normal = np.cross(np.gradient(smooth, axis=1), np.gradient(smooth, axis=0))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-9
    offsets = np.arange(LAYERS, dtype=np.float32) - LAYERS // 2
    points = surface[None] + offsets[:, None, None, None] * normal[None]
    return np.clip(np.rint(scan.sample(points.astype(np.float32))), 0, 255).astype(np.uint8), mask


def normalise(layers):
    """Clip to the 1st and 99th percentile, then centre on the median and scale by the MAD."""
    a = layers.astype(np.float32)
    a = np.clip(a, *np.percentile(a, [1, 99]))
    middle = np.median(a)
    spread = 1.4826 * np.median(np.abs(a - middle))
    return (a - middle) / (spread if spread > 1e-6 else max(a.std(), 1e-6))


def load_reader(path):
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.checkpoint import load_model_state
    from vesuvius.ink_detection.models.model import make_model

    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = dict(saved["config"])
    if "PU" in str(config.get("loss")):            # training-only loss, not needed for reading
        config["loss"] = {"bce_label_smoothing": 0.5, "dice_label_smoothing": 0.0}
    model = make_model(InkConfig.from_mapping(config))
    load_model_state(model, saved["model"])
    return model.eval()


def read(model, layers):
    """Ink probability per pixel."""
    h, w = layers.shape[1:]
    side = max(384, -(-max(h, w) // 64) * 64)
    padded = np.pad(normalise(layers), ((0, 0), (0, side - h), (0, side - w)), mode="reflect")
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(torch.from_numpy(padded[None, None].copy()).float())["ink"]
    return torch.sigmoid(out.float())[0, 0, :h, :w].numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--atlas", required=True)
    p.add_argument("--table", default="orientation.csv")
    p.add_argument("--model", required=True)
    p.add_argument("--id", required=True, nargs="+")
    p.add_argument("--both", action="store_true", help="also show the wrong direction, mirrored back")
    p.add_argument("--out", default="out")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    table, model = load_table(a.table), load_reader(a.model)
    for stored in find_patches(a.atlas, a.id):
        patch_id, row = stored["id"], orient(stored, table)
        scan = Scan(row["scan"])
        layers, mask = render(scan, row)
        ink = read(model, layers) * mask
        panels = [layers[LAYERS // 2] * mask, np.rint(ink * 255)]
        note = f"{patch_id}: ink > 0.6 on {(ink[mask] > 0.6).mean():.1%}"
        if a.both:
            wrong_layers, wrong_mask = render(scan, flip_columns(row))
            wrong = (read(model, wrong_layers) * wrong_mask)[:, ::-1]
            panels.append(np.rint(wrong * 255))
            note += f", wrong direction {(wrong[mask] > 0.6).mean():.1%}"
        cv2.imwrite(os.path.join(a.out, f"{patch_id}.png"), np.hstack([q.astype(np.uint8) for q in panels]))
        print(note)


if __name__ == "__main__":
    main()
