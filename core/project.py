"""Save / open a project as one .reno file (a compressed numpy archive).

Holds the photo, every region mask, materials, scale reference, rates, extras and
saved designs - enough to reopen and keep editing. No pickle, so opening a
file can't run code.
"""
import io
import json

import numpy as np
import pandas as pd

VERSION = 1


def save(img, regions, ref, ref_ft, catalog, designs, wrap=(), overrides=None, ref_kind=None, extras=None,
         corners=(), lens=None):
    meta = {
        "version": VERSION,
        "regions": [{k: r[k] for k in ("id", "part", "source", "material", "color")} for r in regions],
        "ref": [list(p) for p in ref],
        "ref_ft": ref_ft,
        "ref_kind": ref_kind,
        "corners": [list(p) for p in corners],
        "lens": lens,
        "designs": {name: {rid: list(v) for rid, v in d.items()} for name, d in designs.items()},
        "catalog": catalog.reset_index().to_csv(index=False),
        "wrap": sorted(wrap),
        "overrides": overrides or {},
        "extras": {n: {"on": x["on"], "rate": x["rate"]} for n, x in (extras or {}).items()},
    }
    masks = np.stack([r["mask"] for r in regions]) if regions else np.zeros((0, *img.shape[:2]), bool)
    buf = io.BytesIO()
    np.savez_compressed(buf, img=img, masks=np.packbits(masks, axis=-1),
                        meta=np.array(json.dumps(meta)))
    return buf.getvalue()


def load(data):
    z = np.load(io.BytesIO(data), allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    if meta.get("version") != VERSION:
        raise ValueError("Unsupported project file version.")
    img = z["img"]
    masks = np.unpackbits(z["masks"], axis=-1, count=img.shape[1]).astype(bool)
    regions = [{**r, "mask": m} for r, m in zip(meta["regions"], masks)]
    return {
        "img": img,
        "regions": regions,
        "ref": [tuple(p) for p in meta["ref"]],
        "ref_ft": meta["ref_ft"],
        "ref_kind": meta.get("ref_kind"),          # this and the next two are missing in older files
        "corners": [tuple(p) for p in meta.get("corners", [])],
        "lens": meta.get("lens"),
        "designs": {n: {rid: tuple(v) for rid, v in d.items()} for n, d in meta["designs"].items()},
        "catalog": pd.read_csv(io.StringIO(meta["catalog"])).set_index("material"),
        "wrap": set(meta.get("wrap", [])),
        "overrides": meta.get("overrides", {}),
        "extras": meta.get("extras", {}),
    }
