import html
import io
import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from core import detect, estimate, facade, project, quality, render, report, smart
from core.canvas import photo_canvas, to_data_url
from core.compare import compare
from core.estimate import KEEP, MONEY, inr
from core.plane import Plane, order_corners
from core.regions import (PART_COLORS, PART_TYPES, exclusive_masks, label_counts, load_example, magic_select,
                          new_region, overlay, polygon_mask, snap_box)

ROOT = Path(__file__).parent
PHOTO_TYPES = ["jpg", "jpeg", "png", "webp"]
STEPS = ["1 · Mark parts", "2 · Design", "3 · Cost", "4 · Report"]
TOOLS = ["Draw", "Magic", "Erase", "Scale"]
SIZES = {1: ["Selected"], 2: ["Smaller", "Bigger"], 3: ["Small", "Medium", "Large"]}      # by how many there are
EXAMPLE = ROOT / "samples" / "indian-house"          # .jpg photo + .json with its parts already marked
SAMPLES = {"indian-house": "Indian house", "modern-house": "Modern house"}
REF_PRESETS = {"Main door (7 ft)": 7.0, "Window (4 ft)": 4.0, "Floor to floor (10 ft)": 10.0, "Custom": None}
REF_WORDS = {"Main door (7 ft)": "main door", "Window (4 ft)": "window", "Floor to floor (10 ft)": "floor height",
             "Custom": "length you measured"}
# How far off the reference itself can be: a door is usually 6.5 to 7.5 ft (7%); a length the user
# measured is only off by how precisely its two ends were clicked.
TOLERANCE = {"Custom": 0.03}
DEFAULT_TOLERANCE = 0.07

st.set_page_config(page_title="Exterior Renovation Planner", page_icon="🏠", layout="wide")
st.markdown(f"<style>{(ROOT / 'assets' / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# =============================== state ===============================
def with_new_materials(cat):
    """Add any catalogue materials missing from an older session or saved project,
    keeping the rates the user already edited."""
    base = estimate.load_catalog(ROOT / "data" / "materials.csv")
    missing = base.index.difference(cat.index)
    return pd.concat([cat, base.loc[missing]]) if len(missing) else cat


def with_all_extras(saved):
    """The extras from data/extras.csv, with any switches and rates the user already set."""
    base = estimate.load_extras(ROOT / "data" / "extras.csv")
    return {n: {**x, **{k: v for k, v in saved.get(n, {}).items() if k in ("on", "rate")}} for n, x in base.items()}


ss = st.session_state
for k, v in {"img": None, "regions": [], "pts": [], "ref": [], "ref_ft": 7.0, "after": None, "after_sig": None,
             "designs": {}, "step": STEPS[0], "warn": [], "wrap": set(), "overrides": {}, "history": [],
             "open_id": None, "tool": "Draw", "tol": 22, "snap": True, "ref_kind": "Main door (7 ft)", "ref_custom": 7.0,
             "view": "Slider", "angled": False, "corners": [], "lens": None, "extras": {}, "catalog": estimate.load_catalog(ROOT / "data" / "materials.csv")}.items():
    ss.setdefault(k, v)
ss.catalog = with_new_materials(ss.catalog)
ss.extras = with_all_extras(ss.extras)


def keep_choices():
    """Streamlit forgets a widget's value as soon as it isn't on screen. These have to survive a trip
    to another tool or step: forgetting them would change the scale or merge split pillars."""
    for k in [k for k in ss if k in ("tool", "tol", "snap", "angled", "ref_kind", "ref_custom", "view") or str(k).startswith("same")]:
        ss[k] = ss[k]


keep_choices()


def wall():
    """(the wall as a Plane in feet, whether its scale was measured). Without a reference the photo is
    taken to span 40 ft; without four corners the wall is taken to face the camera."""
    key = (ss.img.shape[:2], tuple(ss.corners) if ss.angled else (), ss.lens)
    if ss.get("plane_key") != key:
        ss.plane, ss.plane_key = Plane(ss.img.shape, ss.corners if ss.angled else None, ss.lens), key
    f = estimate.scale_from_reference(*ss.ref, ss.ref_ft, ss.plane) if len(ss.ref) == 2 else None
    return ss.plane.scaled(f or 40.0 / ss.img.shape[1]), f is not None


def draw_design(regions, masks):
    plane = wall()[0]
    return render.apply_design(ss.img, regions, masks, ss.catalog, 1 / plane.ft_per_unit, plane)


def reset_work():
    for k in [k for k in ss if str(k).startswith(("mat", "col", "rates", "canvas", "ov_", "meas", "same", "ex_", "facts",
                                                  "thumb", "side4", "part_", "type"))]:
        del ss[k]
    ss.update(regions=[], pts=[], ref=[], ref_ft=7.0, ref_kind="Main door (7 ft)", after=None, after_sig=None,
              designs={}, step=STEPS[0], wrap=set(), overrides={}, history=[], open_id=None, last_magic=None,
              last_box=None, seen=None, find_note=None,
              corners=[], angled=False, lens=None,
              tool="Draw", view="Slider")


def share_where_equal():
    """After opening something ready-made: parts of one kind share a picker only if they already
    have the same material and colour."""
    for part in {r["part"] for r in ss.regions}:
        ss["same" + part] = len({(r["material"], r["color"]) for r in ss.regions if r["part"] == part}) == 1


def load_photo(up, key):
    """Returns None when the photo is in use, otherwise (problems, tips)."""
    img = quality.read_photo(up)
    if img is None:
        return ["This file could not be read as a photo."], ["Try saving it again as a JPG."]
    ok, problems, tips, _ = quality.check_image(img)
    if not ok:
        return problems, tips
    reset_work()
    ss.img, ss.warn, ss.photo_key, ss.img_url, ss.lens = img, problems, key, to_data_url(img), quality.lens(up)
    return None


def open_example():
    load_photo(EXAMPLE.with_suffix(".jpg"), "example")
    ss.regions, ss.ref, ss.ref_ft = load_example(EXAMPLE.with_suffix(".json"), ss.img.shape)
    share_where_equal()
    ss.step = STEPS[1]


def open_project(f):
    try:
        p = project.load(f.getvalue())
    except Exception:
        return False
    if p["ref_kind"] not in REF_PRESETS:            # saved by an older version: work it out from the length
        p["ref_kind"] = next((k for k, ft in REF_PRESETS.items() if ft == p["ref_ft"]), "Custom")
    reset_work()
    ss.update(**p, angled=bool(p["corners"]), ref_custom=float(p["ref_ft"]), project_key=f"{f.name}-{f.size}", warn=[],
              img_url=to_data_url(p["img"]))
    ss.catalog, ss.extras = with_new_materials(ss.catalog), with_all_extras(ss.extras)
    share_where_equal()
    return True


def go(step, tool=None):
    ss.step = step
    if tool:
        ss.tool = tool


# =============================== shared pieces ===============================
def rupees(v):
    return "₹" + inr(v)


def hexcol(part):
    return "#%02x%02x%02x" % PART_COLORS[part]


def scroll_to_top(step):
    """Start each step at the top of the page; Streamlit keeps the old scroll position otherwise."""
    st.components.v2.component("reno_scroll", js="""
let last;
export default function ({ data }) {
  if (last !== undefined && last !== data.step) document.querySelector('[data-testid="stMain"]')?.scrollTo(0, 0);
  last = data.step;
}""")(data={"step": step}, key="scroll", height=0)


def muted(text):
    st.markdown(f'<div class="muted">{text}</div>', unsafe_allow_html=True)


def plural(part):
    return (part[:-1] + "ies" if part.endswith("y") else part + "s").lower()


@st.cache_data(show_spinner=False)
def swatch_url(material, color):
    return to_data_url(render.swatch(estimate.load_catalog(ROOT / "data" / "materials.csv").loc[material], color))


@st.cache_data(show_spinner=False)
def example_photos():
    """Before and after of the marked example, for the start page."""
    img = quality.read_photo(EXAMPLE.with_suffix(".jpg"))
    regions, ref, ref_ft = load_example(EXAMPLE.with_suffix(".json"), img.shape)
    after = render.apply_design(img, regions, exclusive_masks(regions),
                                estimate.load_catalog(ROOT / "data" / "materials.csv"),
                                1 / estimate.scale_from_reference(*ref, ref_ft))
    return to_data_url(img), to_data_url(after)


def html_table(df, right=(), pictures=None, sum_row=False):
    """Plain table with rupees in Indian grouping. pictures: data URLs shown in the second column."""
    esc = lambda v: html.escape(str(v))
    cls = lambda c: ' class="r"' if c in right else ""
    head = "".join(f"<th{cls(c)}>{esc(c)}</th>" for c in df.columns)
    rows = ""
    for i, row in enumerate(df.itertuples(index=False)):
        cells = "".join(f'<td{cls(c)}>' + (f'<img src="{pictures[i]}" alt="">' if pictures and j == 1 else "")
                        + esc(rupees(v) if c in MONEY else v) + "</td>"
                        for j, (c, v) in enumerate(zip(df.columns, row)))
        rows += f'<tr{" class=sum" if sum_row and i == len(df) - 1 else ""}>{cells}</tr>'
    st.markdown(f'<div class="tablewrap"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>',
                unsafe_allow_html=True)


def facts():
    """Masks, names and measurements of the marked parts; worked out again only when they change."""
    plane = wall()[0]
    sig = (tuple((r["id"], r["part"], int(r["mask"].sum())) for r in ss.regions), (plane.ft_per_unit, ss.plane_key),
           tuple(sorted(ss.wrap)), tuple(sorted(ss.overrides.items())))
    if ss.get("facts_sig") != sig:
        masks, names = exclusive_masks(ss.regions), label_counts(ss.regions)
        table, effective = estimate.measure_table(ss.regions, masks, names, plane, ss.wrap, ss.overrides)
        ss.facts_sig = sig
        ss.facts = {"masks": masks, "names": names, "table": table, "effective": effective, "sig": sig}
    return ss.facts


def priced(regions=None):
    f = facts()
    return estimate.price(ss.regions if regions is None else regions, f["names"], ss.catalog, f["effective"], ss.extras)


def cost_range():
    """(low, high) total for how far off the reference could be, or None without a scale."""
    if not wall()[1]:
        return None
    f = facts()
    return estimate.price_range(ss.regions, f["names"], ss.catalog, f["effective"], ss.extras,
                                TOLERANCE.get(ss.ref_kind, DEFAULT_TOLERANCE), ss.overrides)


def refresh_preview():
    """Re-render only when materials, colours, regions or scale changed."""
    f = facts()
    sig = (f["sig"][:2], tuple((r["material"], r["color"]) for r in ss.regions))
    if sig == ss.after_sig:
        return
    if any(r["material"] != KEEP for r in ss.regions):
        with st.spinner("Updating preview..."):
            ss.after = draw_design(ss.regions, f["masks"])
            ss.after_url = to_data_url(ss.after)
    else:
        ss.after = None
    ss.after_sig = sig


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


# =============================== start page ===============================
def choose_photo(ups):
    """Use the single good photo straight away; with several, show them and suggest the clearest."""
    cands = []
    for u in ups:
        im = quality.read_photo(u)
        if im is None:
            cands.append({"file": u, "img": None, "ok": False, "problems": ["This file could not be read as a photo."],
                          "tips": ["Try saving it again as a JPG."], "score": 0})
            continue
        ok, problems, tips, stats = quality.check_image(im)
        cands.append({"file": u, "img": im, "ok": ok, "problems": problems, "tips": tips,
                      "score": quality.score(stats, im.shape) if ok else 0})
    usable = [i for i, c in enumerate(cands) if c["ok"]]
    if not usable:
        if len(cands) == 1:
            st.error("This photo can't be used. " + " ".join(cands[0]["problems"]))
        else:
            st.error("None of these photos can be used.\n\n" + "\n".join(
                f"- **{c['file'].name}**: {' '.join(c['problems'])}" for c in cands))
        tips = dict.fromkeys(t for c in cands for t in c["tips"])              # each tip once
        muted("<br>".join(html.escape(t) for t in tips))
        return
    if len(cands) == 1:
        load_photo(ups[0], f"{ups[0].name}-{ups[0].size}")
        st.rerun()
    best = max(usable, key=lambda i: cands[i]["score"])
    cols = st.columns(min(len(cands), 4))
    for i, c in enumerate(cands):
        with cols[i % len(cols)]:
            if c["img"] is not None:
                st.image(c["img"], width="stretch")
            muted(f'Quality {c["score"]}/100{", the clearest" if i == best else ""}' if c["ok"]
                  else "Can't be used. " + html.escape(" ".join(c["problems"])))
    pick = st.radio("Photo to use", usable, index=usable.index(best), horizontal=True,
                    format_func=lambda i: cands[i]["file"].name)
    if st.button("Continue with this photo", type="primary", icon=":material/arrow_forward:"):
        f = cands[pick]["file"]
        load_photo(f, f"{f.name}-{f.size}")
        st.rerun()


def start_page():
    with st.container(key="hero"):
        left, right = st.columns([1, 1.15], gap="large", vertical_alignment="center")
        with left:
            st.markdown('<h1>See your house in new materials, and what it will cost</h1>'
                        '<p class="lead">Upload a photo of the front, mark the walls, windows and railings, and try '
                        'paint, stone, tiles or wood on them. Quantities and cost follow from the photo.</p>',
                        unsafe_allow_html=True)
            ups = st.file_uploader("Photos of the house front", type=PHOTO_TYPES, label_visibility="collapsed",
                                   key="photo_drop", accept_multiple_files=True)
            if ups:
                choose_photo(ups)
            else:
                muted("One photo is enough. Add a few and the clearest is suggested.")
        with right:
            compare(*example_photos(), key="hero_compare")
            muted("Drag the handle. This example house is an AI-generated picture.")

    a, b, c = st.columns(3, gap="large")
    with a:
        st.markdown("### Try it without a photo")
        muted("The example has every part marked already, so you can go straight to choosing materials.")
        st.button("Open the marked example", type="primary", width="stretch", on_click=open_example)
        with st.container(horizontal=True):
            for stem, label in SAMPLES.items():
                p = ROOT / "samples" / f"{stem}.jpg"
                st.button(f"{label}, unmarked", key="sample" + stem, width="stretch",
                          on_click=load_photo, args=(p, "sample-" + stem))
    with b:
        st.markdown("### Taking a good photo")
        st.markdown("- Stand straight in front of the house\n- Fit the whole front in the frame\n"
                    "- Shoot in daylight, not into the sun\n- Keep the main door visible, it sets the scale")
    with c:
        st.markdown("### Continue a saved project")
        f = st.file_uploader("Open project", type=["reno"], label_visibility="collapsed")
        if f is not None:
            if open_project(f):
                st.rerun()
            st.error("That file isn't a valid project.")


if ss.img is None:
    start_page()
    st.stop()


# =============================== top bar and steps ===============================
def on_change_photo():
    up = ss.get("change_photo")
    ss.photo_error = None
    if up is not None and f"{up.name}-{up.size}" != ss.get("photo_key"):
        bad = load_photo(up, f"{up.name}-{up.size}")
        ss.photo_error = " ".join(bad[0]) if bad else None


def on_open_project():
    f = ss.get("open_project_side")
    ss.project_error = None
    if f is not None and f"{f.name}-{f.size}" != ss.get("project_key") and not open_project(f):
        ss.project_error = "That file isn't a valid project."


def on_start_over():
    ss.img = None
    reset_work()


def on_step():
    """Clicking the current step again would deselect it; stay where we are instead."""
    if ss.step is None:
        ss.step = ss.last_step


img = ss.img
H, W = img.shape[:2]


def project_file(args=(ss.img, ss.regions, ss.ref, ss.ref_ft, ss.catalog, ss.designs, ss.wrap, ss.overrides,
                       ss.ref_kind, ss.extras, ss.corners if ss.angled else [], ss.lens)):
    return project.save(*args)          # runs when the button is clicked, outside the page's session


with st.container(key="topbar", horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
    st.markdown("<h1>Exterior Renovation Planner</h1>", unsafe_allow_html=True, width="content")
    with st.container(horizontal=True, width="content"):
        st.download_button("Save project", project_file, "renovation_project.reno", "application/octet-stream",
                           icon=":material/save:", on_click="ignore")
        with st.popover("Open or change", icon=":material/folder_open:"):
            st.markdown("**Open a saved project**")
            st.file_uploader("Open project", type=["reno"], label_visibility="collapsed",
                             key="open_project_side", on_change=on_open_project)
            if ss.get("project_error"):
                st.error(ss.project_error)
            st.markdown("**Use another photo**")
            st.file_uploader("New photo", type=PHOTO_TYPES, label_visibility="collapsed",
                             key="change_photo", on_change=on_change_photo)
            if ss.get("photo_error"):
                st.error(ss.photo_error)
            muted("All of these replace the current work. Save the project first if you want to keep it.")
            st.button("Start over", icon=":material/restart_alt:", width="stretch", on_click=on_start_over)

nav, status_col = st.columns([1.15, 1], vertical_alignment="center")
with nav:
    st.segmented_control("Step", STEPS, key="step", label_visibility="collapsed", on_change=on_step)
step = ss.last_step = ss.step or STEPS[0]
scroll_to_top(step)
status_box = status_col.empty()          # filled in at the end, when this run's choices are known


def show_status():
    n, (plane, ok) = len(ss.regions), wall()
    bits = [f"<span><b>{n}</b> part{'s' if n != 1 else ''} marked</span>" if n else '<span class="todo">No parts marked</span>',
            f"<span>Scale <b>1 ft = {1 / plane.ft_per_unit:.0f} px</b>{', angle corrected' if plane.angled else ''}</span>" if ok else '<span class="todo">Scale not set</span>']
    total = priced()["total"] if n else 0
    if total:
        bits.append(f"<span>Estimate <b>{rupees(total)}</b></span>")
    status_box.markdown(f'<div class="status">{"".join(bits)}</div>', unsafe_allow_html=True)


if ss.warn:
    st.warning(" ".join(ss.warn) + " Results may be less accurate.", icon=":material/warning:")


def nothing_marked():
    st.info("Nothing is marked yet. Mark the walls, windows and other parts first.", icon=":material/info:")
    st.button("Mark parts", type="primary", on_click=go, args=(STEPS[0],))


# --------------------------- 1. mark parts ---------------------------
def snapshot():
    """Save the current regions so the next change can be undone (last 20 steps)."""
    ss.history = (ss.history + [([{**r, "mask": r["mask"].copy()} for r in ss.regions], ss.open_id)])[-20:]


def undo():
    """Back to the parts before the last change. Materials picked since then are kept."""
    now = {r["id"]: (r["material"], r["color"]) for r in ss.regions}
    ss.regions, ss.open_id = ss.history.pop()
    for r in ss.regions:
        r["material"], r["color"] = now.get(r["id"], (r["material"], r["color"]))


def add_to_part(mask, part):
    """Clicks and boxes keep adding to the part being marked until it is finished
    (or another part type is picked); only then does the next one start, e.g. Main wall 2."""
    snapshot()
    cur = next((r for r in ss.regions if r["id"] == ss.open_id), None)
    if cur is not None and cur["part"] == part:
        cur["mask"] = cur["mask"] | mask
    else:
        r = new_region(part, mask, "manual")
        ss.regions.append(r)
        ss.open_id = r["id"]


def add_magic(p, part):
    """Magic select at p. Remembered, so changing its size or colour range redoes this selection."""
    found = ask_smart(smart.from_click, p, part)
    if found is not None and found[0]:
        masks, best = found
        add_to_part(masks[best], part)
        ss.last_magic = {"masks": masks, "part": part, "size": SIZES[len(masks)][best], "entry": ss.history[-1]}
        ss.next_size = SIZES[len(masks)][best]
        return
    m = magic_select(ss.img, p, ss.tol)
    if not m.any():
        st.toast("Nothing to select there. Click a little further inside the part.", icon=":material/info:")
        return
    if m.mean() > 0.85:
        st.toast("That selected most of the photo. Lower the colour range or use Draw.", icon=":material/warning:")
    add_to_part(m, part)
    ss.last_magic = {"p": p, "part": part, "entry": ss.history[-1]}


def last_click():
    """The last Magic click, as long as nothing else was done since."""
    last = ss.get("last_magic")
    return last if last and ss.history and ss.history[-1] is last["entry"] else None


def on_size():
    last = last_click()
    if last and ss.size is None:                 # clicking the chosen size again deselects it
        ss.size = last["size"]
    elif last:
        undo()
        add_to_part(last["masks"][SIZES[len(last["masks"])].index(ss.size)], last["part"])
        ss.last_magic = {**last, "size": ss.size, "entry": ss.history[-1]}


def on_colour_range():
    last = last_click()
    if last and "p" in last:
        undo()
        add_magic(last["p"], last["part"])


@st.cache_resource(show_spinner=False)
def smart_model():
    return smart.load()


@st.cache_data(show_spinner=False)
def smart_status():
    return smart.status()


def ask_smart(how, *what, note="Reading the photo, only needed once..."):
    """smart.from_box or smart.from_click on the current photo; None if SAM 2 can't be used here."""
    if smart_status() != "ready":
        return None
    try:
        if ss.get("seen") is None:
            with st.spinner(note):
                ss.seen = smart.read(smart_model(), ss.img)
        return how(smart_model(), ss.seen, ss.img.shape, *what)
    except Exception:                    # out of memory, damaged download...: marking must still work
        logging.exception("SAM 2 failed, using the simple tools instead")
        return None


@st.cache_resource(show_spinner=False)
def detector_model():
    return detect.load()


@st.cache_resource(show_spinner=False)
def facade_model():
    return facade.load()


@st.cache_data(show_spinner=False)
def detect_status():
    return detect.status()


def finder():
    """Which models "Find the parts for me" can use here, best first: all three, our own with SAM 2 for
    the edges, or our own alone (the hosted demo). None if it can't run at all."""
    if detect_status() == "ready":
        return "all"
    if facade.status() == "ready":
        return "edges" if smart_status() == "ready" else "alone"
    return None


def look_for_parts():
    ours = facade_model() if facade.status() == "ready" else None
    if finder() != "alone":
        found = ask_smart(lambda sam, seen, shape: detect.find(detector_model() if finder() == "all" else None, sam, seen,
                                                               ss.img, ours), note="Reading the photo...")
        if found is not None:
            return found
    return facade.find(ours, ss.img) if ours else []


def find_parts():
    """Mark the whole house automatically. The result is a draft: every part can be corrected after."""
    with st.spinner("Finding the parts...", show_time=True):
        found = look_for_parts()
    if not found:
        ss.find_note = "No parts were found in this photo. Mark them with Draw instead."
        return
    snapshot()
    ss.regions = [new_region(part, mask, "auto") for part, mask in found]
    ss.open_id = None
    ss.find_note = (f"Found {len(found)} parts. Erase what doesn't belong, and use the pencil where a part is something "
                    "else. Pillars, balcony slabs and parapets still need a box from you.")
    door = detect.door_height(found) if not ss.ref else None
    if door:
        ss.ref, ss.ref_kind, ss.ref_ft = list(door), "Main door (7 ft)", 7.0
        ss.find_note += " The scale is set from the door, taken as 7 ft."


def on_part_type(rid):
    """A part was recognised as the wrong thing."""
    r = next(x for x in ss.regions if x["id"] == rid)
    new = ss["type" + rid]
    if new == r["part"]:
        return
    snapshot()
    r["part"] = new
    if r["material"] not in estimate.suitable(ss.catalog, new):
        r["material"], r["color"] = KEEP, None
    if ss.open_id == rid:
        ss.open_id = None
    ss.whole_page = True


def get_smart(everything=False):
    try:
        with st.spinner("Downloading...", show_time=True):
            detect.download() if everything else smart.download()
    except Exception:
        ss.smart_error = "The download didn't work. Check the internet connection and try again."
    else:
        ss.smart_error = None
    smart_status.clear()
    detect_status.clear()


def add_box(box, part):
    """A box drawn over a part. With snapping on it follows the part's real edges. Remembered, so
    switching snapping on or off redoes this box."""
    x0, y0, x1, y1 = box
    m = None
    if ss.snap:
        m = ask_smart(smart.from_box, box, part)
        if m is None:
            m = snap_box(ss.img, box, part)
    if ss.snap and m is None:
        st.toast("No clear edges in that box, so the plain box is used.", icon=":material/info:")
    if m is None:
        m = polygon_mask([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], ss.img.shape)
    add_to_part(m, part)
    ss.last_box = {"box": box, "part": part, "entry": ss.history[-1]}


def on_snap():
    last = ss.get("last_box")
    if last and ss.history and ss.history[-1] is last["entry"]:      # nothing else was done since
        undo()
        add_box(last["box"], last["part"])


def on_angled():
    ss.corners = []                              # four new corners when switched on, none when off
    ss.whole_page = True


def wall_grid():
    """Lines of a flat grid on the wall, to see whether the four corners were right."""
    plane = wall()[0]
    if not plane.angled:
        return []
    (x0, y0), _, (x1, y1), _ = plane.points(order_corners(ss.corners))
    lines = [((x, y0), (x, y1)) for x in np.linspace(x0, x1, 7)] + [((x0, y), (x1, y)) for y in np.linspace(y0, y1, 5)]
    return [[*a, *b] for a, b in (plane.photo_points(line).tolist() for line in lines)]


def add_corner(p):
    ss.corners = (ss.corners if len(ss.corners) < 4 else []) + [p]
    if len(ss.corners) == 4:
        if not wall()[0].angled:
            ss.corners = []
            st.toast("Those four points don't form a rectangle seen at an angle. Try again, going around it.",
                     icon=":material/info:")
        st.rerun()


def tool_panel(tool, names):
    """Options and one line of help for the chosen tool. Returns the part type being marked."""
    part = ss.get("part_pick", PART_TYPES[0])
    if tool == "Erase":
        muted("Drag a box over anything selected by mistake. It is removed from every part.")
        return part
    if tool == "Scale":
        st.selectbox("What are you measuring?", list(REF_PRESETS), key="ref_kind")
        if REF_PRESETS[ss.ref_kind] is None:
            st.number_input("Real length (ft)", 0.5, 100.0, step=0.5, key="ref_custom")
        length = REF_PRESETS[ss.ref_kind] or ss.ref_custom
        if length != ss.ref_ft:
            ss.ref_ft = length
            st.rerun()
        st.toggle("Photo taken at an angle", key="angled", on_change=on_angled,
                  help="When one side of the house is further away, it looks smaller. Four corners show by how much, "
                       "so areas, tiles and window frames come out right.")
        if ss.angled and len(ss.corners) < 4:
            muted(f"<b>Corner {len(ss.corners) + 1} of 4.</b> Click the corners of something that is really a rectangle "
                  "and flat on the front, like the whole front wall or a big window. Larger is more exact.")
        else:
            muted("Click its two ends on the photo, such as the top and bottom of the door. Zoom in to be exact.")
        if (ss.ref or ss.corners) and st.button("Clear these points", icon=":material/close:"):
            ss.ref, ss.corners = [], []
            st.rerun()
        return part

    ss.setdefault("part_box", part)
    part = st.selectbox("Part", PART_TYPES, key="part_box")
    if part != ss.get("part_pick"):              # a new part type always starts a new part
        ss.part_pick, ss.open_id = part, None
    if tool == "Magic" and smart_status() == "ready":
        last = last_click()
        if last and len(last.get("masks", [])) > 1:
            st.segmented_control("How much to select", SIZES[len(last["masks"])], key="size", on_change=on_size,
                                 width="stretch")
        muted(f"Click the middle of the {part.lower()}. If it took too much or too little, change the size. "
              "For anything it gets wrong, a box with Draw is more exact.")
    elif tool == "Magic":
        st.slider("Colour range", 8, 40, key="tol", on_change=on_colour_range,
                  help="Moving this redoes your last click. Raise it if only a patch was selected, "
                       "lower it if it spilled over.")
        muted(f"Click inside the {part.lower()} to select the area of similar colour. Best on plain, evenly lit walls.")
    else:
        st.toggle("Snap box to edges", key="snap", on_change=on_snap,
                  help="Follows the real outline inside your box. If it got the last box wrong, switch it off "
                       "and that box is used exactly as you drew it.")
        muted((f"Drag a box a little bigger than the {part.lower()}. " if ss.snap else f"Drag a box over the {part.lower()}. ")
              + "For an odd shape, click points around it and finish on the first one.")
        if ss.pts:
            with st.container(horizontal=True):
                if st.button("Close shape", type="primary", disabled=len(ss.pts) < 3):
                    add_to_part(polygon_mask(ss.pts, img.shape), part)
                    ss.pts = []
                    st.rerun()
                if st.button("Undo point"):
                    ss.pts.pop()
                    st.rerun(scope="fragment")
    cur = next((r for r in ss.regions if r["id"] == ss.open_id), None)
    if cur is not None:
        if st.button(f"Finish {names[cur['id']]}", icon=":material/check:", width="stretch",
                     help=f"The next selection then starts a new {part.lower()}"):
            ss.open_id = None
            st.rerun()
    return part


def on_add_more(rid, part):
    """The + beside a part: the next marks go into that part again."""
    ss.part_pick, ss.part_box, ss.open_id = part, part, rid
    if ss.tool not in ("Draw", "Magic"):
        ss.tool = "Draw"


def parts_list(masks, names):
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute", key="partshead"):
        st.markdown("### Parts", width="content")
        with st.container(horizontal=True, width="content"):
            if st.button("Undo", icon=":material/undo:", type="tertiary", disabled=not ss.history):
                undo()
                st.rerun()
            if st.button("Clear all", type="tertiary", disabled=not ss.regions, help="Undo brings them back"):
                snapshot()
                ss.regions, ss.open_id = [], None
                st.rerun()
    if not ss.regions:
        muted("Nothing marked yet. Start with the main wall. Windows, doors, gates and railings are cut out of the "
              "wall by themselves, whatever order you mark them in.")
    ok, area = wall()[1], dict(zip(facts()["table"]["id"], facts()["table"]["Area (sqft)"]))
    with st.container(gap=None, key="partrows"):
        for r in list(ss.regions):
            size = f'{area[r["id"]]:,.0f} sqft' if ok else f'{masks[r["id"]].mean() * 100:.0f}%'
            adding = r["id"] == ss.open_id
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.markdown(f'<div class="part"><i style="background:{hexcol(r["part"])}"></i>{names[r["id"]]} '
                            f'{"<em>adding</em>" if adding else f"<span>{size}</span>"}</div>',
                            unsafe_allow_html=True, width="stretch")
                with st.popover("", icon=":material/edit:", type="tertiary", help=f"Change what {names[r['id']]} is"):
                    ss["type" + r["id"]] = r["part"]
                    st.selectbox("This part is a", PART_TYPES, key="type" + r["id"], on_change=on_part_type, args=(r["id"],))
                st.button("", icon=":material/add:", key="more" + r["id"], type="tertiary", disabled=adding,
                          help=f"Add more to {names[r['id']]}", on_click=on_add_more, args=(r["id"], r["part"]))
                if st.button("", icon=":material/delete:", key="del" + r["id"], type="tertiary",
                             help=f"Delete {names[r['id']]}"):
                    snapshot()
                    ss.regions = [x for x in ss.regions if x["id"] != r["id"]]
                    st.rerun()


@st.fragment
def mark_parts():
    if ss.step != STEPS[0] or ss.pop("whole_page", False):       # something outside this part of the page changed
        st.rerun()
    keep_choices()
    if ss.tool is None:                          # clicking the active tool again deselects it
        ss.tool = ss.get("last_tool") or "Draw"
    f = facts()
    masks, names = f["masks"], f["names"]
    if ss.get("next_size"):
        ss.size = ss.pop("next_size")
    canvas, side = st.columns([2.5, 1], gap="large")

    with side:
        if finder() and not ss.regions:
            # done here and not in a callback, so the progress shows under the button and not above the page
            if st.button("Find the parts for me", type="primary", icon=":material/auto_awesome:", width="stretch"):
                find_parts()
                st.rerun()
            muted({"all": "Takes about 15 seconds. ", "edges": "Takes about 10 seconds. ",
                   "alone": "Takes a few seconds and gives a rough first draft. "}[finder()] + "Or mark them yourself:")
        if ss.get("find_note"):
            (st.success if ss.regions else st.warning)(ss.find_note)
            if st.button("OK", key="find_ok"):
                ss.find_note = None
                st.rerun()
        tool = st.segmented_control("Tool", TOOLS, key="tool", label_visibility="collapsed", width="stretch")
        if ss.get("last_tool") != tool:          # switching tools drops half-drawn points
            ss.pts, ss.last_tool = [], tool
        with st.container(border=True):
            part = tool_panel(tool, names)
        if "missing" in (smart_status(), detect_status()) and tool in ("Draw", "Magic"):
            with st.container(border=True):
                muted("<b>Marking can be more exact.</b> Two free AI models follow the edges of each part, and recognise "
                      "gates, railings and roofs. They are downloaded once from Hugging Face and run on this computer.")
                if smart_status() == "missing":
                    if st.button(f"Exact edges ({smart.SIZE_MB} MB)", icon=":material/download:"):
                        get_smart()
                        st.rerun()
                more = detect.SIZE_MB + (smart.SIZE_MB if smart_status() == "missing" else 0)
                if st.button(f"Edges, gates, railings and roofs ({more} MB)", icon=":material/download:"):
                    get_smart(everything=True)
                    st.rerun()
                if ss.get("smart_error"):
                    st.error(ss.smart_error)
        parts_list(masks, names)

    with canvas.container(key="photo"):
        sig = [(r["id"], r["part"], int(r["mask"].sum())) for r in ss.regions]
        if ss.get("ov_sig") != sig or ss.get("ov_img") is None:
            ss.ov_img = to_data_url(overlay(img, ss.regions, masks, names=names))     # only re-encode when parts change
            ss.ov_sig = sig
        hint = {"Magic": "Click to select, drag to move, Ctrl+scroll to zoom",
                "Draw": "Drag a box around it, or click points", "Erase": "Drag a box to erase",
                "Scale": "Click both ends"}[tool]
        if tool == "Scale" and ss.angled and len(ss.corners) < 4:
            hint = "Click the four corners"
        click, box = photo_canvas(ss.ov_img, W, H, tool, ss.pts, ss.ref, hint, ss.corners if ss.angled else [],
                                  wall_grid() if tool == "Scale" else [])
        with st.container(horizontal=True, vertical_alignment="center"):
            st.button("Choose materials", type="primary", icon=":material/arrow_forward:", on_click=go,
                      args=(STEPS[1],), disabled=not ss.regions)
            if not wall()[1]:
                st.button("Set the scale", icon=":material/straighten:", on_click=go, args=(STEPS[0], "Scale"),
                          disabled=tool == "Scale")
                muted("Click both ends of something with a known size, like the main door, or costs are only a guess.")

        if box:
            x0, x1 = sorted((box["x0"], box["x1"]))
            y0, y1 = sorted((box["y0"], box["y1"]))
            if x1 - x0 > 3 and y1 - y0 > 3:
                if tool == "Erase":
                    rect = polygon_mask([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], img.shape)
                    snapshot()
                    for r in ss.regions:
                        r["mask"] = r["mask"] & ~rect
                    ss.regions = [r for r in ss.regions if r["mask"].sum() > 50]
                else:
                    add_box((x0, y0, x1, y1), part)
                ss.pts = []
                st.rerun()
        if click:
            p = (click["x"], click["y"])
            if tool == "Scale" and ss.angled and len(ss.corners) < 4:
                add_corner(p)
            elif tool == "Scale":
                ss.ref = (ss.ref if len(ss.ref) < 2 else []) + [p]      # a third click starts again
                if len(ss.ref) == 2:
                    if not wall()[1]:
                        ss.ref = ss.ref[:1]
                        st.toast("Those two points are almost the same. Click the other end.", icon=":material/info:")
                    st.rerun()     # full rerun so the new scale shows everywhere
            elif tool == "Magic":
                add_magic(p, part)
                st.rerun()
            elif tool == "Draw" and click.get("close") and len(ss.pts) >= 3:
                add_to_part(polygon_mask(ss.pts, img.shape), part)
                ss.pts = []
                st.rerun()
            elif tool == "Draw":
                ss.pts.append(p)
            st.rerun(scope="fragment")


# --------------------------- 2. design ---------------------------
def picker_key(group):
    return group[0]["id"] if len(group) == 1 else "grp" + group[0]["part"]


def on_material(key):
    """A new material starts in its own colour, not the last one's (no cream-coloured brick)."""
    mat = ss["mat" + key]
    if mat != KEEP:
        ss["col" + key] = ss.catalog.loc[mat, "color"]


def load_design(name):
    for r in ss.regions:
        r["material"], r["color"] = ss.designs[name].get(r["id"], (KEEP, None))
    for k in [k for k in ss if str(k).startswith(("mat", "col"))]:
        del ss[k]                                # the pickers start again from the regions
    share_where_equal()


def delete_design(name):
    ss.designs.pop(name, None)


def material_guide():
    g = ss.catalog.reset_index()
    guide = pd.DataFrame({
        "": [swatch_url(m, c) for m, c in zip(g["material"], g["color"])],
        "Material": g["material"], "Suits": g["applies_to"].str.replace("|", ", "),
        "Lasts": g["durability"], "Upkeep": g["maintenance"],
        "Rate": [f"{rupees(m)}/{u} + {rupees(lr)} labour per {'rft' if ms == 'length' else 'sqft'}"
                 for m, u, lr, ms in zip(g["material_rate"], g["unit"], g["labour_rate"], g["measure"])]})
    st.dataframe(guide, hide_index=True, width="stretch", row_height=44,
                 column_config={"": st.column_config.ImageColumn(width="small")})


def material_card(group, title):
    """One material picker that applies to every region in the group."""
    r = next((x for x in group if x["material"] != KEEP), group[0])
    key, cat = picker_key(group), ss.catalog
    options = [KEEP] + estimate.suitable(cat, r["part"])
    ss.setdefault("mat" + key, r["material"] if r["material"] in options else KEEP)
    with st.container(border=True):
        mat = ss["mat" + key]
        tinted = mat != KEEP and cat.loc[mat, "render"] != "glass_railing"
        if tinted:
            ss.setdefault("col" + key, r["color"] or cat.loc[mat, "color"])
        color = ss["col" + key] if tinted else None
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f'<div class="part"><i style="background:{hexcol(r["part"])}"></i><b>{title}</b></div>',
                        unsafe_allow_html=True, width="stretch")
            if tinted:
                st.color_picker(f"Colour of {title}", key="col" + key, label_visibility="collapsed", width="content")
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            if mat != KEEP:
                st.markdown(f'<img class="swatch" src="{swatch_url(mat, color)}" alt="Sample of {html.escape(mat)}">',
                            unsafe_allow_html=True, width=42)
            st.selectbox(f"Material for {title}", options, key="mat" + key, label_visibility="collapsed",
                         on_change=on_material, args=(key,))
        if mat != KEEP:
            muted(f'Lasts {cat.loc[mat, "durability"]}. {cat.loc[mat, "maintenance"]}.')
    for x in group:
        x["material"], x["color"] = mat, color


def design_card(name):
    """Thumbnail, total and actions for one saved design."""
    d = ss.designs[name]
    regs = [{**r, "material": d.get(r["id"], (KEEP, None))[0], "color": d.get(r["id"], (KEEP, None))[1]}
            for r in ss.regions]
    f = facts()
    sig = (f["sig"][:2], tuple((r["material"], r["color"]) for r in regs))
    cached = ss.get("thumb" + name)
    if cached is None or cached[0] != sig:
        pic = ss.after if sig == ss.after_sig and ss.after is not None else draw_design(regs, f["masks"])
        cached = ss["thumb" + name] = (sig, to_data_url(cv2.resize(pic, (480, int(480 * H / W)), interpolation=cv2.INTER_AREA)))
    with st.container(border=True):
        st.image(cached[1], width="stretch")
        st.markdown(f"**{html.escape(name)}**  \n{rupees(priced(regs)['total'])}")
        with st.container(horizontal=True):
            in_use = sig == ss.after_sig
            st.button("In use" if in_use else "Use", key="use" + name, disabled=in_use, on_click=load_design, args=(name,))
            st.button("", icon=":material/delete:", key="drop" + name, type="tertiary", help=f"Delete {name}",
                      on_click=delete_design, args=(name,))


def saved_designs():
    st.markdown("### Saved designs")
    n = len(ss.designs) + 1
    while f"Option {n}" in ss.designs:
        n += 1
    with st.form("save_design", border=False, clear_on_submit=True):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            name = st.text_input("Name this design", placeholder=f"Option {n}", width=320)
            saved = st.form_submit_button("Save this design", icon=":material/bookmark_add:", disabled=ss.after is None)
    if saved:
        ss.designs[name.strip() or f"Option {n}"] = {r["id"]: (r["material"], r["color"]) for r in ss.regions}
    if not ss.designs:
        muted("Save a combination, change the materials, save again. The options then show here side by side with their cost.")
        return
    names = list(ss.designs)
    for i in range(0, len(names), 4):
        for col, name in zip(st.columns(4), names[i:i + 4]):
            with col:
                design_card(name)


def design():
    if not ss.regions:
        nothing_marked()
        return
    names = label_counts(ss.regions)
    left, right = st.columns([1, 1.75], gap="large")

    with left:
        groups = {}
        for r in ss.regions:
            groups.setdefault(r["part"], []).append(r)
        for part, regs in groups.items():
            shared = False
            if len(regs) > 1:
                picked = {(r["material"], r["color"]) for r in regs if r["material"] != KEEP}
                ss.setdefault("same" + part, len(picked) < 2)
                shared = st.toggle(f"Same material for all {len(regs)} {plural(part)}", key="same" + part)
            for grp in ([regs] if shared else [[r] for r in regs]):
                material_card(grp, f"All {plural(part)}" if len(grp) > 1 else names[grp[0]["id"]])

    with right.container(key="preview"):
        refresh_preview()
        if ss.after is None:
            st.image(ss.img_url, width="stretch")
            muted("Pick a material and your house changes here.")
        else:
            with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
                if ss.view is None:
                    ss.view = "Slider"
                view = st.segmented_control("View", ["Slider", "Hold to compare", "Side by side"], key="view",
                                            label_visibility="collapsed")
                with st.popover("Download pictures", icon=":material/download:"):
                    after = ss.after
                    st.download_button("New design (PNG)", lambda: png_bytes(after), "new_design.png", "image/png",
                                       width="stretch", on_click="ignore")
                    st.download_button("Before and after (PNG)", lambda: png_bytes(np.hstack([img, after])),
                                       "before_after.png", "image/png", width="stretch", on_click="ignore")
            if view == "Side by side":
                a, b = st.columns(2)
                a.image(ss.img_url, caption="Current", width="stretch")
                b.image(ss.after_url, caption="New design", width="stretch")
            else:
                compare(ss.img_url, ss.after_url, "hold" if view == "Hold to compare" else "slider")
                muted("Zoom with Ctrl+scroll, a double-click or two fingers.")
        st.button("See the cost", type="primary", icon=":material/arrow_forward:", on_click=go, args=(STEPS[2],),
                  disabled=ss.after is None)
    saved_designs()
    with st.expander("Material guide: what suits where, how long it lasts, upkeep and rates", icon=":material/menu_book:"):
        material_guide()


# --------------------------- 3. cost ---------------------------
def figures(p):
    """Total, its likely range and what it is made of."""
    items = [("main", "Estimated total", p["total"]), ("", "Material", p["material"]), ("", "Labour", p["labour"])]
    if p["extra"]:
        items.append(("", "Extras", p["extra"]))
    rng = cost_range()
    note = (f"Likely between <b>{rupees(rng[0])}</b> and <b>{rupees(rng[1])}</b>, depending on the real size of the "
            f"{REF_WORDS[ss.ref_kind]}."
            if rng else "No scale is set, so the photo is assumed to be 40 ft wide. Treat this as a guess.")
    st.markdown('<div class="figures">' + "".join(
        f'<div class="{c}"><small>{label}</small><strong>{rupees(v)}</strong></div>' for c, label, v in items)
        + f"<p>{note}</p></div>", unsafe_allow_html=True)


def extras_editor():
    st.markdown("### Extras")
    muted("The estimate starts with materials and labour only. Switch on what your job needs. The amounts are rough "
          "starting figures, so change them to what your contractor quotes.")
    for name, x in ss.extras.items():
        unit = {"percent": "%", "fixed": "₹ in all"}.get(x["basis"], "₹ per sqft")
        ss.setdefault("ex_on" + name, x["on"])
        ss.setdefault("ex_rate" + name, float(x["rate"]))
        with st.container(horizontal=True, vertical_alignment="center"):
            x["on"] = st.checkbox(f"{name} :gray[{unit}]", key="ex_on" + name, help=x["note"], width="stretch")
            x["rate"] = st.number_input(f"{name}, {unit}", min_value=0.0, key="ex_rate" + name, format="%g",
                                        step=1000.0 if x["basis"] == "fixed" else 1.0, disabled=not x["on"],
                                        label_visibility="collapsed", width=130)


def measurements_editor():
    st.markdown("### Measurements")
    muted("Measured from the photo. If you have used a tape, type your own figure (sqft, or running ft for railings) "
          "and it replaces the photo's.")
    table = facts()["table"]
    ids, parts = table["id"].tolist(), {r["id"]: r["part"] for r in ss.regions}
    shown = pd.DataFrame({
        "Part": table["Region"],
        "Measured": [f"{l:,.1f} running ft" if parts[i] == "Railing" else f"{a:,.1f} sqft"
                     for i, a, l in zip(ids, table["Area (sqft)"], table["Length (ft)"])],
        "Height (ft)": table["Height (ft)"], "Your measurement": table["Your measurement"]})
    edited = st.data_editor(
        shown, hide_index=True, width="stretch", key="meas", placeholder="–", disabled=["Part", "Measured", "Height (ft)"],
        column_config={"Height (ft)": st.column_config.NumberColumn(help="Of the tallest piece", format="%.1f"),
                       "Your measurement": st.column_config.NumberColumn(
                           min_value=0.0, step=1.0, help="Optional, from a tape measure. Clear it to go back to the photo's.")})
    overrides = {i: float(v) for i, v in zip(ids, edited["Your measurement"]) if v == v and v}
    wrap = set()
    for i in (i for i in ids if parts[i] == "Pillar"):
        ss.setdefault("side4" + i, i in ss.wrap)
        if st.checkbox(f"{facts()['names'][i]} stands free: count all 4 sides", key="side4" + i,
                       disabled=i in overrides, help="A photo shows one face of a square pillar, so this counts it 4 times."):
            wrap.add(i)
    if wrap != ss.wrap or overrides != ss.overrides:
        ss.wrap, ss.overrides = wrap, overrides
        st.rerun()


def rates_editor():
    with st.expander("Change rates, coverage and wastage", icon=":material/tune:"):
        cols = ["unit", "material_rate", "labour_rate", "coverage_per_unit", "coats", "wastage_pct"]
        num = st.column_config.NumberColumn
        edited = st.data_editor(
            ss.catalog[cols], width="stretch", key="rates", disabled=["_index", "unit"],
            column_config={"_index": "Material", "unit": "Sold by",
                           "coverage_per_unit": num("Covers per unit", min_value=1, required=True),
                           "coats": num("Coats", min_value=1, required=True),
                           "wastage_pct": num("Wastage %", min_value=0, max_value=100, required=True),
                           "material_rate": num("Material rate (₹)", min_value=0, required=True),
                           "labour_rate": num("Labour rate (₹)", min_value=0, required=True)})
        changed = (edited[cols[1:]] != ss.catalog[cols[1:]]) & edited[cols[1:]].notna()
        if changed.to_numpy().any():
            ss.catalog.update(edited[cols[1:]])
            st.rerun()       # hand the table its new values at once, otherwise the next edit is lost


def cost():
    if not ss.regions:
        nothing_marked()
        return
    plane, measured = wall()
    if not measured:
        st.warning("No scale is set. Click both ends of something with a known size, like the main door, to get real numbers.", icon=":material/straighten:")
        st.button("Set the scale", type="primary", on_click=go, args=(STEPS[0], "Scale"))
    elif bad := estimate.scale_problem(ss.regions, plane):
        st.warning(f"The scale looks off: {bad[0]} come out about {bad[1]:.1f} ft tall. Set it again, and if the door is "
                   "partly hidden (behind a gate, say) use a window (4 ft) or the floor height (10 ft) instead.",
                   icon=":material/straighten:")
        st.button("Set the scale again", on_click=go, args=(STEPS[0], "Scale"))

    top = st.container()           # filled last: it depends on the choices below it
    a, b = st.columns([1.75, 1], gap="large")
    with a:
        measurements_editor()
    with b:
        extras_editor()
    rates_editor()
    bottom = st.container()

    p = priced()
    with top:
        if p["est"].empty:
            st.info("Pick materials in the design step to see the estimate.", icon=":material/info:")
            st.button("Choose materials", type="primary", on_click=go, args=(STEPS[1],))
            return
        figures(p)
        line_items(p)
    with bottom:
        category_bars(estimate.summary(p["est"]))
        st.button("Get the report", type="primary", icon=":material/arrow_forward:", on_click=go, args=(STEPS[3],))


def line_items(p):
    est = p["est"]
    st.markdown("### What it is made of")
    t = est.copy()
    t["Measured"] = [f"{m:,.1f} {u}" for m, u in zip(est["Measured"], est["Measure unit"])]
    t["To buy"] = [estimate.qty_text(q, u) for q, u in zip(est["Qty to buy"], est["Unit"])]
    t["Wastage"] = [f"{w}%" for w in est["Wastage %"]]
    names = facts()["names"]
    colors = {names[r["id"]]: r["color"] for r in ss.regions}
    html_table(t[["Region", "Material", "Measured", "Wastage", "To buy", "Covers", *MONEY]],
               right=("Measured", "Wastage", "To buy", *MONEY),
               pictures=[swatch_url(m, colors.get(n)) for n, m in zip(est["Region"], est["Material"])])
    if p["extras"]:
        html_table(pd.DataFrame([(n, how.replace("Rs. ", "₹"), c) for n, how, c in p["extras"]],
                                columns=["Extra", "Worked out as", "Total"]), right=("Total",))


def category_bars(summ):
    """Material and labour per category, biggest first, with the total written at the end of each bar."""
    if len(summ) < 3:              # only useful with 2+ categories
        return
    rows = summ.iloc[:-1].sort_values("Total", ascending=False)
    top = rows["Total"].max()
    bars = "".join(
        f'<span>{html.escape(c)}</span><div title="Material {rupees(m)}, labour {rupees(l)}">'
        f'<i style="width:{m / top * 100:.1f}%"></i><i class="l" style="width:{l / top * 100:.1f}%"></i></div>'
        f"<b>{rupees(t)}</b>" for c, m, l, t in rows[["Category", *MONEY]].itertuples(index=False))
    st.markdown("### Where the money goes")
    st.markdown(f'<div class="bars">{bars}</div><div class="key"><i></i> Material <i class="l"></i> Labour</div>',
                unsafe_allow_html=True)


# --------------------------- 4. report ---------------------------
def report_step():
    if not ss.regions:
        nothing_marked()
        return
    refresh_preview()
    p = priced()
    est = p["est"]
    if ss.after is None or est.empty:
        st.info("The report needs at least one part with a new material.", icon=":material/info:")
        st.button("Choose materials", type="primary", on_click=go, args=(STEPS[1],))
        return
    summ, measured = estimate.summary(est), wall()[1]
    a, b = st.columns([1.75, 1], gap="large")
    with a:
        x, y = st.columns(2)
        x.image(ss.img_url, caption="Current", width="stretch")
        y.image(ss.after_url, caption="New design", width="stretch")
        figures(p)
        html_table(summ, right=MONEY, sum_row=True)
    with b:
        st.markdown("### Download")
        title = st.text_input("Report title", "Exterior renovation estimate", max_chars=80)
        if not report.prints_fully(title):
            st.warning("The PDF can only print English letters. Others will show as question marks.",
                       icon=":material/translate:")
        note = (f"reference of {ss.ref_ft:g} ft marked on the photo" if measured
                else "assumed photo width of 40 ft (no reference marked)")
        if wall()[0].angled:
            note += "; sizes corrected for the angle the photo was taken at"
        now = {r["id"]: (r["material"], r["color"]) for r in ss.regions}
        others = []
        for name, d in ss.designs.items():
            regs = [{**r, "material": d.get(r["id"], (KEEP, None))[0], "color": d.get(r["id"], (KEEP, None))[1]}
                    for r in ss.regions]
            if {r["id"]: (r["material"], r["color"]) for r in regs} != now:
                others.append((name, priced(regs)["total"]))
        args = (img, ss.after, p, summ, note, title.strip() or "Exterior renovation estimate",
                facts()["table"].drop(columns=["id"]), cost_range(), others)
        st.download_button("PDF report", lambda: report.build_pdf(*args), "renovation_estimate.pdf", "application/pdf",
                           type="primary", icon=":material/picture_as_pdf:", width="stretch", on_click="ignore")
        st.download_button("Quantities for a contractor (CSV)", est.to_csv(index=False).encode("utf-8-sig"),
                           "renovation_quantities.csv", "text/csv", icon=":material/table_view:", width="stretch",
                           on_click="ignore")
        muted("The PDF has both pictures, quantities, costs, measurements and the assumptions behind them"
              + (", and the totals of your other saved designs." if others else "."))


{STEPS[0]: mark_parts, STEPS[1]: design, STEPS[2]: cost, STEPS[3]: report_step}[step]()
show_status()
