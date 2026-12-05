"""Ready-made design styles: one pick sets a matching material and colour on every part.

A part only gets a style's material if that material suits it (see applies_to in the
catalog); windows are always left alone.
"""
import numpy as np

STYLES = {
    "Modern grey": {
        "desc": "Light grey walls, charcoal ACP and glass",
        "Main wall": ("Weatherproof elastomeric paint", "#E4E2DD"),
        "Pillar": ("ACP panels (8x4 ft)", "#4A5258"),
        "Parapet": ("ACP panels (8x4 ft)", "#4A5258"),
        "Balcony": ("Toughened glass railing", None),
        "Railing": ("Toughened glass railing", None),
        "Door": ("HPL wood-look panels (8x4 ft)", "#3A3A3A"),
        "Gate": ("ACP panels (8x4 ft)", "#4A5258"),
        "Roof edge": ("Exterior emulsion paint", "#4A5258"),
    },
    "Warm earthy": {
        "desc": "Sand texture, stone pillars, brick and wood",
        "Main wall": ("Texture finish", "#CFA982"),
        "Pillar": ("Natural stone cladding", None),
        "Parapet": ("Brick cladding tiles", None),
        "Balcony": ("Brick cladding tiles", None),
        "Railing": ("MS metal railing", "#2F2F2F"),
        "Door": ("HPL wood-look panels (8x4 ft)", "#7A4A2A"),
        "Gate": ("MS metal railing", "#2F2F2F"),
        "Roof edge": ("Exterior emulsion paint", "#8B5A3C"),
    },
    "Classic white": {
        "desc": "Off-white walls, granite pillars and steel",
        "Main wall": ("Exterior emulsion paint", "#F4F0E8"),
        "Pillar": ("Granite slab cladding", None),
        "Parapet": ("Exterior emulsion paint", "#E3D7C1"),
        "Balcony": ("SS 304 railing", None),
        "Railing": ("SS 304 railing", None),
        "Door": ("Exterior emulsion paint", "#6B3E26"),
        "Gate": ("SS 304 railing", None),
        "Roof edge": ("Exterior emulsion paint", "#C9B79C"),
    },
    "Contemporary wood": {
        "desc": "Exposed concrete with WPC wood and louvers",
        "Main wall": ("Exposed concrete finish", None),
        "Pillar": ("Exposed concrete finish", None),
        "Parapet": ("WPC wood planks", "#7B4B2A"),
        "Balcony": ("WPC wood planks", "#7B4B2A"),
        "Railing": ("Toughened glass railing", None),
        "Door": ("WPC wood planks", "#6A3F22"),
        "Gate": ("Aluminium louvers", "#2E2E2E"),
        "Roof edge": ("Exterior emulsion paint", "#3C3C3C"),
    },
}


def picks(style, regions, catalog):
    """{region id: (material, colour)} for one style."""
    out = {}
    for r in regions:
        mat, color = STYLES[style].get(r["part"], ("Keep original", None))
        ok = mat in catalog.index and r["part"] in catalog.loc[mat, "applies_to"].split("|")
        out[r["id"]] = (mat, color) if ok else ("Keep original", None)
    return out


def half(img, masks):
    """Half-size copies so the style gallery renders quickly."""
    return img[::2, ::2], {k: np.ascontiguousarray(m[::2, ::2]) for k, m in masks.items()}
