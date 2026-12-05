import base64
import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from core import estimate, project, quality, render, report, styles
from core.canvas import photo_canvas, to_data_url
from core.regions import (PART_COLORS, magic_select, PART_TYPES, exclusive_masks, label_counts,
                          new_region, overlay, polygon_mask)

ROOT = Path(__file__).parent
PHOTO_TYPES = ["jpg", "jpeg", "png", "webp"]
DISPLAY_W = 760
STEPS = ["1 · Mark parts", "2 · Design", "3 · Cost", "4 · Report"]
SAMPLE_LABELS = {"brick-house": "Brick house (photo)", "indian-house": "Indian house (AI-generated)"}
REF_PRESETS = {"Main door (7 ft)": 7.0, "Window (4 ft)": 4.0, "Floor to floor (10 ft)": 10.0, "Custom": None}

st.set_page_config(page_title="Exterior Renovation Planner", page_icon="🏠", layout="wide")
st.markdown("""
<style>
#MainMenu, footer, [data-testid="stAppDeployButton"] {display: none;}
.block-container {padding-top: 2.2rem; max-width: 1280px;}
h1 {font-size: 1.8rem !important; font-weight: 700 !important;}
.sub {color: #6B6862; margin-top: -0.6rem; margin-bottom: 1.2rem;}
[data-testid="stFileUploaderDropzone"] {padding: 1.4rem 1rem; border: 2px dashed #D6D1C6; background: #FFFFFF;}
.st-key-photo_drop [data-testid="stFileUploaderDropzone"] {min-height: 230px; display: flex;
    align-items: center; justify-content: center; gap: 1rem;}
.dot {display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 7px; vertical-align: middle;}
.muted {color: #6B6862; font-size: 0.88rem;}
</style>""", unsafe_allow_html=True)

ss = st.session_state
for k, v in {"img": None, "regions": [], "pts": [], "ref": [], "ref_ft": 7.0, "last_click": None,
             "after": None, "after_sig": None, "designs": {}, "step": STEPS[0], "warn": [],
             "wrap": set(), "overrides": {},
             "catalog": estimate.load_catalog(ROOT / "data" / "materials.csv")}.items():
    ss.setdefault(k, v)




def hexcol(part):
    return "#%02x%02x%02x" % PART_COLORS[part]


MONEY = ["Material cost", "Labour cost", "Total"]


def money(df):
    out = df.copy()
    for c in MONEY:
        out[c] = out[c].map(lambda v: f"₹{v:,.0f}")
    return out


def refresh_preview():
    """Re-render only when materials, colours, regions or scale changed."""
    sig = (tuple((r["id"], r["material"], r["color"], int(r["mask"].sum())) for r in ss.regions),
           round(ft_per_px()[0], 6))
    if sig == ss.after_sig:
        return
    if any(r["material"] != "Keep original" for r in ss.regions):
        with st.spinner("Updating preview..."):
            ss.after = render.apply_design(ss.img, ss.regions, exclusive_masks(ss.regions), ss.catalog,
                                           1 / ft_per_px()[0])
    else:
        ss.after = None
    ss.after_sig = sig


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def hold_compare(before, after):
    """Shows the current photo; pressing and holding swaps in the new design. Scroll to zoom, drag to pan."""
    def b64(a):
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode()
    h = int(580 * before.shape[0] / before.shape[1])
    page = f"""
<div id="w" style="position:relative;overflow:hidden;border-radius:10px;cursor:pointer;user-select:none;
     -webkit-user-select:none;touch-action:none;font-family:sans-serif">
  <div id="stage" style="transform-origin:0 0;position:relative;height:{h}px">
    <img src="data:image/jpeg;base64,{b64(before)}" draggable="false"
         style="width:100%;height:100%;object-fit:contain;display:block">
    <img id="a" src="data:image/jpeg;base64,{b64(after)}" draggable="false"
         style="width:100%;height:100%;object-fit:contain;position:absolute;top:0;left:0;opacity:0;transition:opacity .12s">
  </div>
  <div id="t" style="position:absolute;left:12px;top:12px;background:rgba(0,0,0,.62);color:#fff;
       font-size:13px;padding:5px 11px;border-radius:14px">Current · press and hold to see the new design</div>
  <div style="position:absolute;right:12px;bottom:12px;background:rgba(0,0,0,.5);color:#fff;font-size:12px;
       padding:4px 9px;border-radius:12px">Scroll to zoom · double-click to reset</div>
</div>
<script>
const w=document.getElementById('w'), a=document.getElementById('a'), t=document.getElementById('t'),
      st=document.getElementById('stage');
let z=1, x=0, y=0, down=false, moved=false, sx=0, sy=0;
const draw=()=>st.style.transform=`translate(${{x}}px,${{y}}px) scale(${{z}})`;
const show=v=>{{a.style.opacity=v?1:0; t.textContent=v?'New design':'Current · press and hold to see the new design';}};
w.addEventListener('pointerdown',e=>{{down=true;moved=false;sx=e.clientX;sy=e.clientY;show(true);}});
w.addEventListener('pointermove',e=>{{ if(!down||z==1) return; x+=e.clientX-sx; y+=e.clientY-sy;
  sx=e.clientX; sy=e.clientY; draw(); }});
['pointerup','pointerleave','pointercancel'].forEach(ev=>w.addEventListener(ev,()=>{{down=false;show(false);}}));
w.addEventListener('wheel',e=>{{e.preventDefault(); const r=w.getBoundingClientRect(), mx=e.clientX-r.left, my=e.clientY-r.top;
  const nz=Math.min(5,Math.max(1,z*(e.deltaY<0?1.15:1/1.15))); x=mx-(mx-x)*nz/z; y=my-(my-y)*nz/z; z=nz;
  if(z==1){{x=0;y=0;}} draw(); }},{{passive:false}});
w.addEventListener('dblclick',()=>{{z=1;x=0;y=0;draw();}});
</script>"""
    if hasattr(st, "iframe"):          # newer Streamlit
        st.iframe(page, height=h + 8)
    else:
        components.html(page, height=h + 8)


def measurements():
    masks = exclusive_masks(ss.regions)
    return estimate.measure_table(ss.regions, masks, label_counts(ss.regions), ft_per_px()[0],
                                  ss.wrap, ss.overrides)


def go(step):
    ss.step = step


def ft_per_px():
    """Real-world scale. Falls back to assuming the photo spans 40 ft."""
    if len(ss.ref) == 2 and ss.ref_ft:
        return estimate.scale_from_reference(*ss.ref, ss.ref_ft), True
    return 40.0 / ss.img.shape[1], False


def reset_work():
    for k in [k for k in ss if str(k).startswith(("mat", "col", "rates", "canvas", "ov_", "meas"))]:
        del ss[k]
    ss.update(regions=[], pts=[], ref=[], last_click=None, after=None, after_sig=None,
              designs={}, step=STEPS[0], wrap=set(), overrides={}, history=[], open_id=None)


def load_photo(up, key):
    img = quality.resize_max(np.array(Image.open(up).convert("RGB")))
    ok, problems, tips, _ = quality.check_image(img)
    if not ok:
        return problems, tips
    reset_work()
    ss.img, ss.warn, ss.photo_key = img, problems, key
    return None, None


def open_project(f):
    try:
        p = project.load(f.getvalue())
    except Exception:
        return False
    reset_work()
    ss.update(**p, project_key=f"{f.name}-{f.size}", warn=[])
    return True


# =============================== landing ===============================
if ss.img is None:
    st.title("🏠 Exterior Renovation Planner")
    st.markdown('<p class="sub">Try new materials on a photo of your own house and get a quantity and cost '
                'estimate before any work starts.</p>', unsafe_allow_html=True)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**Upload photos of the front of your house**")
        ups = st.file_uploader("Photos of the house front", type=PHOTO_TYPES, label_visibility="collapsed",
                               key="photo_drop", accept_multiple_files=True)
        st.markdown('<span class="muted">One photo is enough. Upload a few and the clearest one is picked '
                    'for you.</span>', unsafe_allow_html=True)
        if ups:
            cands = []
            for u in ups:
                im = quality.resize_max(np.array(Image.open(u).convert("RGB")))
                ok, problems, tips, stats = quality.check_image(im)
                cands.append({"file": u, "img": im, "ok": ok, "problems": problems, "tips": tips,
                              "score": quality.score(stats, im.shape) if ok else 0})
            usable = [c for c in cands if c["ok"]]
            if len(cands) == 1 and usable:
                load_photo(ups[0], f"{ups[0].name}-{ups[0].size}")
                st.rerun()
            elif not usable:
                st.error("None of these photos can be used. " + " ".join(cands[0]["problems"]))
                st.markdown("\n".join("- " + t for t in cands[0]["tips"]))
            else:
                best = max(usable, key=lambda c: c["score"])
                cols = st.columns(min(len(cands), 4))
                for i, c in enumerate(cands):
                    with cols[i % len(cols)]:
                        st.image(c["img"], width="stretch")
                        if not c["ok"]:
                            st.markdown(f'<span class="muted">✗ {" ".join(c["problems"])}</span>',
                                        unsafe_allow_html=True)
                        else:
                            tag = " · <b>clearest</b>" if c is best else ""
                            st.markdown(f'<span class="muted">✓ Quality {c["score"]}/100{tag}</span>',
                                        unsafe_allow_html=True)
                names = [c["file"].name for c in usable]
                pick = st.radio("Photo to use", names, index=names.index(best["file"].name), horizontal=True)
                if st.button("Continue with this photo →", type="primary"):
                    f = next(c["file"] for c in usable if c["file"].name == pick)
                    load_photo(f, f"{f.name}-{f.size}")
                    st.rerun()
        samples = sorted(p for p in (ROOT / "samples").glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
        if samples:
            st.markdown('<span class="muted">No photo handy? Try a sample:</span>', unsafe_allow_html=True)
            cols = st.columns(len(samples[:3]))
            for col, p in zip(cols, samples[:3]):
                if col.button("🏡 " + SAMPLE_LABELS.get(p.stem, p.stem.replace("-", " ").capitalize()),
                              key="sample" + p.stem, width="stretch"):
                    load_photo(p, "sample-" + p.stem)
                    st.rerun()
    with right:
        with st.container(border=True):
            st.markdown("**For a good result**")
            st.markdown("- Stand straight in front of the house\n- Fit the whole front in the frame\n"
                        "- Shoot in daylight, not into the sun\n- Main door visible (used for scale)")
        with st.container(border=True):
            st.markdown("**Continue a saved project**")
            f = st.file_uploader("Open project", type=["reno"], label_visibility="collapsed")
            if f is not None:
                if open_project(f):
                    st.rerun()
                st.error("That file isn't a valid project.")
    st.stop()

# =============================== workspace ===============================
img = ss.img
H, W = img.shape[:2]
surfaces = [r for r in ss.regions if r["part"] != "Window"]   # windows stay as they are
fpp, measured = ft_per_px()
refresh_preview()

st.title("🏠 Exterior Renovation Planner")
if ss.warn:
    st.caption("⚠️ " + " ".join(ss.warn) + " Results may be less accurate.")
step = st.segmented_control("Step", STEPS, key="step", label_visibility="collapsed") or STEPS[0]
st.write("")


# --------------------------- 1. mark parts ---------------------------
TOOLS = ["Magic", "Draw", "Erase", "Scale"]


def snapshot():
    """Save the current regions so the next change can be undone (last 20 steps)."""
    ss.history = (ss.get("history", []) + [([{**r, "mask": r["mask"].copy()} for r in ss.regions],
                                             ss.get("open_id"))])[-20:]


def add_to_part(mask, part):
    """Clicks and boxes keep adding to the part being marked until it is marked done
    (or another part type is picked); only then does the next one start, e.g. Main wall 2."""
    snapshot()
    cur = next((r for r in ss.regions if r["id"] == ss.get("open_id")), None)
    if cur is not None and cur["part"] == part:
        cur["mask"] = cur["mask"] | mask
    else:
        r = new_region(part, mask, "manual")
        ss.regions.append(r)
        ss.open_id = r["id"]


@st.fragment
def mark_parts():
    masks = exclusive_masks(ss.regions)
    names = label_counts(ss.regions)
    canvas, tools = st.columns([3, 1.35], gap="medium")
    part = ss.get("part_pick", PART_TYPES[0])

    with tools:
        tool = st.segmented_control("Tool", TOOLS, default=TOOLS[0], key="tool", width="stretch") or TOOLS[0]
        if ss.get("last_tool") != tool:      # switching tools drops half-drawn points
            ss.pts, ss.last_tool = [], tool
        with st.container(border=True):
            if tool == "Erase":
                st.markdown('<span class="muted"><b>Drag</b> a box over anything that was selected by mistake - '
                            'it is removed from every part. A part that is fully erased disappears from the '
                            'list.</span>', unsafe_allow_html=True)
            elif tool != "Scale":
                part = st.selectbox("Part", PART_TYPES, index=PART_TYPES.index(part))
                if part != ss.get("part_pick"):          # a new part type always starts a new part
                    ss.part_pick, ss.open_id = part, None
                cur = next((r for r in ss.regions if r["id"] == ss.get("open_id")), None)
                if tool == "Magic":
                    st.slider("Colour range", 8, 40, 22, key="tol",
                              help="Lower = stricter. Raise it if only a patch got selected, lower it if it spilled over.")
                    st.markdown(f'<span class="muted">Click inside the {part.lower()}. More clicks add more '
                                f'areas to the same {part.lower()}.</span>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<span class="muted"><b>Drag</b> a box over the {part.lower()}, or <b>click</b> '
                                f'points around an odd shape and press Close shape. {len(ss.pts)} point(s) so far.'
                                f'</span>', unsafe_allow_html=True)
                    a, b = st.columns(2)
                    if a.button("Close shape", type="primary", disabled=len(ss.pts) < 3, width="stretch"):
                        add_to_part(polygon_mask(ss.pts, img.shape), part)
                        ss.pts = []
                        st.rerun()
                    if b.button("Undo point", disabled=not ss.pts, width="stretch"):
                        ss.pts.pop()
                        st.rerun(scope="fragment")
                if cur is not None:
                    if st.button(f"✔ Done with {names[cur['id']]}", width="stretch",
                                 help=f"The next selection starts a new {part.lower()}"):
                        ss.open_id = None
                        st.rerun()
                st.markdown('<span class="muted">Windows, doors, gates and railings always stay on top of '
                            'walls, so they are cut out of the wall automatically.</span>', unsafe_allow_html=True)
            else:
                preset = st.selectbox("Reference object", list(REF_PRESETS), key="ref_preset")
                ss.ref_ft = REF_PRESETS[preset] or st.number_input("Real length (ft)", 0.5, 100.0, 7.0, 0.5)
                st.markdown('<span class="muted">Click its two ends on the photo, e.g. top and bottom of '
                            'the main door. Zoom in for accuracy.</span>', unsafe_allow_html=True)
                if st.button("Clear reference", disabled=not ss.ref, width="stretch"):
                    ss.ref = []
                    st.rerun()

        h1, h2, h3 = st.columns([1.3, 1.6, 1.7], vertical_alignment="center")
        h1.markdown("**Parts**")
        if h2.button("↶ Undo", disabled=not ss.get("history"), help="Undo the last change", width="stretch"):
            ss.regions, ss.open_id = ss.history.pop()
            st.rerun()
        if h3.button("Clear all", disabled=not ss.regions, help="Remove every part (Undo brings them back)",
                     width="stretch"):
            snapshot()
            ss.regions, ss.open_id = [], None
            st.rerun()
        if not ss.regions:
            st.markdown('<span class="muted">Nothing marked yet.</span>', unsafe_allow_html=True)
        for r in list(ss.regions):
            a, b = st.columns([5, 1], vertical_alignment="center")
            editing = " · <i>adding</i>" if r["id"] == ss.get("open_id") else ""
            a.markdown(f'<span class="dot" style="background:{hexcol(r["part"])}"></span>{names[r["id"]]}'
                       f' <span class="muted">· {masks[r["id"]].mean() * 100:.0f}%{editing}</span>',
                       unsafe_allow_html=True)
            if b.button("✕", key="del" + r["id"], help="Delete this part"):
                snapshot()
                ss.regions = [x for x in ss.regions if x["id"] != r["id"]]
                st.rerun()

    with canvas:
        sig = [(r["id"], int(r["mask"].sum())) for r in ss.regions]
        if ss.get("ov_sig") != sig or ss.get("ov_img") is None:
            ss.ov_img = to_data_url(overlay(img, ss.regions, masks, names=names))     # only re-encode when parts change
            ss.ov_sig = sig
        hint = {"Magic": "Click inside a part · drag to move · Ctrl+scroll to zoom",
                "Draw": "Drag for a box · click points for a shape",
                "Erase": "Drag a box over what to remove",
                "Scale": "Click both ends of the door · drag to move"}[tool]
        click, box = photo_canvas(ss.ov_img, W, H, tool, ss.pts, ss.ref, hint)

        if box:
            x0, x1 = sorted((box["x0"], box["x1"]))
            y0, y1 = sorted((box["y0"], box["y1"]))
            if x1 - x0 > 3 and y1 - y0 > 3:
                rect = polygon_mask([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], img.shape)
                if tool == "Erase":
                    snapshot()
                    for r in ss.regions:
                        r["mask"] = r["mask"] & ~rect
                    ss.regions = [r for r in ss.regions if r["mask"].sum() > 50]
                else:
                    add_to_part(rect, part)
                ss.pts = []
                st.rerun()
        if click:
            p = (click["x"], click["y"])
            if tool == "Scale":
                ss.ref = (ss.ref + [p])[-2:]
                if len(ss.ref) == 2:
                    st.rerun()     # full rerun so the new scale shows everywhere
            elif tool == "Magic":
                m = magic_select(img, p, ss.tol)
                if m.mean() > 0.85:
                    st.toast("That selected most of the photo - try a lower colour range or the Draw tool.", icon="⚠️")
                add_to_part(m, part)
                st.rerun()
            elif tool == "Draw":
                ss.pts.append(p)
            st.rerun(scope="fragment")

        f, ok = ft_per_px()
        if ok:
            st.success(f"Scale set · 1 ft ≈ {1 / f:.0f} px on this photo", icon="📏")
        else:
            st.info("No scale yet. Pick the **Scale** tool and click the top and bottom of the main door.", icon="📏")


def mark_step():
    mark_parts()   # the fragment - clicks on the photo only rerun this part
    st.button("Next: choose materials →", type="primary", on_click=go, args=(STEPS[1],), disabled=not ss.regions)


# --------------------------- 2. design ---------------------------
def sync_widgets():
    """Push each region's material/colour into its picker widgets, so the pickers show
    what was just applied (Streamlit keeps a widget's old value otherwise)."""
    for k in [k for k in ss if str(k).startswith(("mat", "col"))]:
        del ss[k]
    for r in ss.regions:
        for key in (r["id"], "grp" + r["part"]):
            ss["mat" + key] = r["material"]
            if r["material"] != "Keep original" and ss.catalog.loc[r["material"], "render"] != "glass_railing":
                ss["col" + key] = r["color"] or ss.catalog.loc[r["material"], "color"]


def load_design(name):
    for r in ss.regions:
        r["material"], r["color"] = ss.designs[name].get(r["id"], ("Keep original", None))
    sync_widgets()


def apply_style(style=None):
    style = style or ss.get("style_pick")
    if not style:
        return
    ss.style_pick = style
    p = styles.picks(style, ss.regions, ss.catalog)
    for r in ss.regions:
        if r["part"] != "Window":
            r["material"], r["color"] = p[r["id"]]
            if r["material"] != "Keep original" and not r["color"]:
                r["color"] = ss.catalog.loc[r["material"], "color"]
    sync_widgets()


def style_gallery():
    """Renders every style on the user's own house, with its total cost (brief 1.2 / 5.3)."""
    masks = exclusive_masks(ss.regions)
    names = label_counts(ss.regions)
    _, effective = measurements()
    sig = (tuple(r["id"] for r in ss.regions), round(fpp, 6),
           ss.catalog[["material_rate", "labour_rate"]].to_numpy().tobytes(), tuple(sorted(effective.items())))
    if ss.get("gal_sig") != sig:
        small, smasks = styles.half(img, masks)
        gal = {}
        with st.spinner("Rendering your house in each style..."):
            for name in styles.STYLES:
                p = styles.picks(name, ss.regions, ss.catalog)
                regs = [{**r, "material": p[r["id"]][0], "color": p[r["id"]][1]} for r in ss.regions]
                pic = render.apply_design(small, regs, smasks, ss.catalog, 0.5 / fpp)
                est = estimate.build_estimate(regs, masks, names, ss.catalog, fpp, effective)
                gal[name] = (pic, 0 if est.empty else est["Total"].sum())
        ss.gallery, ss.gal_sig = gal, sig
    cols = st.columns(2)
    for i, (name, (pic, total)) in enumerate(ss.gallery.items()):
        with cols[i % 2].container(border=True):
            st.image(pic, width="stretch")
            a, b = st.columns([3, 2], vertical_alignment="center")
            a.markdown(f"**{name}** · ₹{total:,.0f}<br><span class='muted'>{styles.STYLES[name]['desc']}</span>",
                       unsafe_allow_html=True)
            b.button("Use this style", key="use" + name, on_click=apply_style, args=(name,), width="stretch")


def material_guide():
    g = ss.catalog.reset_index()
    guide = pd.DataFrame({
        "Material": g["material"], "Type": g["category"],
        "Suits": g["applies_to"].str.replace("|", ", "),
        "Lasts": g["durability"], "Upkeep": g["maintenance"],
        "Rate": [f"₹{m:,.0f}/{u} + ₹{lr:,.0f} labour per {'rft' if ms == 'length' else 'sqft'}"
                 for m, u, lr, ms in zip(g["material_rate"], g["unit"], g["labour_rate"], g["measure"])]})
    st.dataframe(guide, hide_index=True, width="stretch")


def material_card(group, title, cat):
    """One material picker that applies to every region in the group."""
    r = group[0]
    key = r["id"] if len(group) == 1 else "grp" + r["part"]
    with st.container(border=True):
        st.markdown(f'<span class="dot" style="background:{hexcol(r["part"])}"></span>**{title}**',
                    unsafe_allow_html=True)
        options = ["Keep original"] + estimate.suitable(cat, r["part"])
        cur = r["material"] if r["material"] in options else "Keep original"
        mat = st.selectbox("Material", options, index=options.index(cur), key="mat" + key,
                           label_visibility="collapsed")
        color = None
        if mat != "Keep original":
            row = cat.loc[mat]
            if row["render"] != "glass_railing":
                color = st.color_picker("Colour", r["color"] or row["color"], key="col" + key)
            st.markdown(f'<span class="muted">Lasts {row["durability"]} · {row["maintenance"]}</span>',
                        unsafe_allow_html=True)
        for x in group:
            x["material"], x["color"] = mat, color


def design():
    cat = ss.catalog
    if not surfaces:
        st.info("Mark at least one wall, door, pillar, balcony or railing first. Windows are kept as they are.")
        st.button("← Back to marking", on_click=go, args=(STEPS[0],))
        return
    names = label_counts(ss.regions)

    st.markdown("**Pick a design style**")
    st.markdown('<span class="muted">Each style fills every part with a matching set of materials and colours. '
                'Change anything you like afterwards.</span>', unsafe_allow_html=True)
    st.pills("Design style", list(styles.STYLES), key="style_pick", on_change=apply_style,
             label_visibility="collapsed")
    show = st.toggle("Compare all styles on my house", key="show_gallery")
    with st.expander("📘 Material guide - which material suits where, how long it lasts, upkeep and rates"):
        material_guide()
    if show:
        style_gallery()
    st.divider()

    left, right = st.columns([1.1, 2], gap="large")

    with left:
        groups = {}
        for r in surfaces:
            groups.setdefault(r["part"], []).append(r)
        for part, regs in groups.items():
            plural = (part[:-1] + "ies" if part.endswith("y") else part + "s").lower()
            same = len(regs) > 1 and st.toggle(f"Same material for all {len(regs)} {plural}", value=True,
                                               key="same" + part)
            for grp in ([regs] if same else [[r] for r in regs]):
                material_card(grp, f"All {plural}" if len(grp) > 1 else names[grp[0]["id"]], cat)

        with st.expander("Saved designs"):
            name = st.text_input("Name", value=f"Option {len(ss.designs) + 1}")
            if st.button("Save current design", width="stretch"):
                ss.designs[name] = {r["id"]: (r["material"], r["color"]) for r in ss.regions}
                st.toast(f"Saved '{name}'")
            if ss.designs:
                pick = st.selectbox("Saved", list(ss.designs))
                st.button("Load", width="stretch", on_click=load_design, args=(pick,))

    with right:
        refresh_preview()

        if ss.after is None:
            st.image(img, width="stretch")
            st.caption("Pick a material on the left to see your house change.")
        else:
            view = st.segmented_control("View", ["Hold to compare", "Side by side"], default="Hold to compare",
                                        key="view", label_visibility="collapsed") or "Hold to compare"
            if view == "Hold to compare":
                hold_compare(img, ss.after)
            else:
                a, b = st.columns(2)
                a.image(img, caption="Current", width="stretch")
                b.image(ss.after, caption="Proposed", width="stretch")
                st.caption("Hover an image and use the ⛶ button to see it full screen.")
            d1, d2 = st.columns(2)
            d1.download_button("⬇ New design (PNG)", png_bytes(ss.after), "new_design.png", "image/png",
                               width="stretch")
            d2.download_button("⬇ Before & after (PNG)", png_bytes(np.hstack([img, ss.after])),
                               "before_after.png", "image/png", width="stretch")
        st.button("Next: see the cost →", type="primary", on_click=go, args=(STEPS[2],),
                  disabled=ss.after is None)


# --------------------------- 3. cost ---------------------------
def cost():
    if not measured:
        st.warning("No scale reference marked, so the photo is assumed to be 40 ft wide. "
                   "Mark the door in step 1 for real numbers.", icon="📏")

    with st.expander("Adjust rates (₹)"):
        edited = st.data_editor(
            ss.catalog[["unit", "coverage_per_unit", "coats", "wastage_pct", "material_rate", "labour_rate"]],
            width="stretch", key="rates", disabled=["unit"],
            column_config={"coverage_per_unit": "Covers / unit", "wastage_pct": "Wastage %",
                           "material_rate": "Material rate", "labour_rate": "Labour rate"})
        ss.catalog.update(edited)

    # sanity check: doors and windows have a known size range, so they show a wrong scale at once
    names_ = label_counts(ss.regions)
    odd = []
    for r in ss.regions:
        rng = {"Door": (5.5, 9), "Window": (2, 8)}.get(r["part"])
        rows = np.where(r["mask"].any(axis=1))[0]
        if rng and len(rows) and measured:
            h = (rows.max() - rows.min() + 1) * fpp
            if not rng[0] <= h <= rng[1]:
                odd.append(f"{names_[r['id']]} comes out {h:.1f} ft tall")
    if odd:
        st.warning("The scale looks off: " + "; ".join(odd) + ". Re-mark the reference in step 1 - if the door "
                   "is partly hidden (e.g. behind a gate), use a window (4 ft) or floor height (10 ft) instead.",
                   icon="📏")

    st.markdown("**Measurements**")
    st.markdown('<span class="muted">Every marked part, measured from the photo. Tick <b>All 4 sides</b> for a '
                'free-standing pillar, or type your own measurement if you have one (sqft, or running ft for '
                'railings) - it replaces the photo estimate.</span>', unsafe_allow_html=True)
    table, effective = measurements()
    ids = table["id"].tolist()
    parts = {r["id"]: r["part"] for r in ss.regions}
    shown = table.drop(columns=["id"])
    if "Railing" not in parts.values():
        shown = shown.drop(columns=["Length (ft)"])
    if "Pillar" not in parts.values():
        shown = shown.drop(columns=["All 4 sides"])
    edited = st.data_editor(
        shown, hide_index=True, width="stretch", key="meas",
        disabled=["Region", "Area (sqft)", "Length (ft)", "Height (ft)"],
        column_config={"All 4 sides": st.column_config.CheckboxColumn(help="Pillars only"),
                       "Length (ft)": st.column_config.NumberColumn(help="Railings only"),
                       "Your measurement": st.column_config.NumberColumn(min_value=0.0, step=1.0,
                                                                         help="Optional, from a tape measure")})
    wrap = ({i for i, v in zip(ids, edited["All 4 sides"]) if bool(v) and parts.get(i) == "Pillar"}
            if "All 4 sides" in edited else set())
    overrides = {i: float(v) for i, v in zip(ids, edited["Your measurement"]) if v == v and v}
    if wrap != ss.wrap or overrides != ss.overrides:
        ss.wrap, ss.overrides = wrap, overrides
        st.rerun()

    est = estimate.build_estimate(ss.regions, exclusive_masks(ss.regions), label_counts(ss.regions),
                                  ss.catalog, fpp, effective)
    if est.empty:
        st.info("Pick materials in step 2 to see the estimate.")
        return
    summ = estimate.summary(est)
    total = summ.iloc[-1]

    cols = st.columns(3)
    for c, (label, key) in zip(cols, [("Material", "Material cost"), ("Labour", "Labour cost"), ("Total", "Total")]):
        with c.container(border=True):
            st.metric(label, f"₹{total[key]:,.0f}")

    st.markdown("**Line items**")
    view = money(est)
    view["Measured"] = est["Measured"].map("{:,.1f}".format) + " " + est["Measure unit"]
    view["To buy"] = est["Qty to buy"].map("{:,}".format) + " " + est["Unit"]
    st.dataframe(view[["Region", "Material", "Measured", "Wastage %", "To buy", "Covers", *MONEY]],
                 hide_index=True, width="stretch")
    if len(summ) > 2:   # a chart is only useful with 2+ categories
        st.markdown("**By category**")
        st.bar_chart(summ.iloc[:-1].set_index("Category")[["Material cost", "Labour cost"]],
                     color=["#B4532A", "#E3B59A"], horizontal=True, height=60 + 45 * (len(summ) - 1))
    st.button("Next: get the report →", type="primary", on_click=go, args=(STEPS[3],))


# --------------------------- 4. report ---------------------------
def report_step():
    table, effective = measurements()
    est = estimate.build_estimate(ss.regions, exclusive_masks(ss.regions), label_counts(ss.regions),
                                  ss.catalog, fpp, effective)
    if ss.after is None or est.empty:
        st.info("Finish the design (step 2) first - the report needs a preview and an estimate.")
        return
    with st.container(border=True):
        title = st.text_input("Report title", "Exterior renovation - pre-construction estimate")
        a, b = st.columns(2)
        a.image(img, caption="Current", width="stretch")
        b.image(ss.after, caption="Proposed", width="stretch")
        st.dataframe(money(estimate.summary(est)), hide_index=True, width="stretch")
        note = (f"reference of {ss.ref_ft} ft marked by the user" if measured
                else "assumed photo width of 40 ft (no reference marked)")
        pdf = report.build_pdf(img, ss.after, est, estimate.summary(est), note, title,
                               measurements=table.drop(columns=["id"]))
        st.download_button("📄 Download PDF report", pdf, "renovation_estimate.pdf", "application/pdf",
                           type="primary")
        st.caption("Includes both images, the materials, quantities, cost breakdown and assumptions.")


{STEPS[0]: mark_step, STEPS[1]: design, STEPS[2]: cost, STEPS[3]: report_step}[step]()


def sidebar():   # drawn last, so the progress reflects this run's choices
    with st.sidebar:
        st.image(img, width="stretch")
        with st.expander("Change photo"):
            up = st.file_uploader("New photo", type=PHOTO_TYPES, label_visibility="collapsed")
            if up is not None and f"{up.name}-{up.size}" != ss.get("photo_key"):
                problems, tips = load_photo(up, f"{up.name}-{up.size}")
                if problems:
                    st.error(" ".join(problems))
                else:
                    st.rerun()

        st.markdown("**Progress**")
        chosen = any(r["material"] != "Keep original" for r in ss.regions)
        measured = ft_per_px()[1]
        for done, label in [(bool(ss.regions), "Parts marked"), (measured, "Scale set"),
                            (chosen, "Materials chosen"), (ss.after is not None, "Preview ready")]:
            st.markdown(f"{'✅' if done else '⬜'} {label}")

        st.divider()
        st.download_button("💾 Save project", project.save(img, ss.regions, ss.ref, ss.ref_ft, ss.catalog, ss.designs,
                                                        ss.wrap, ss.overrides),
                           "renovation_project.reno", "application/octet-stream", width="stretch")
        with st.expander("Open another project"):
            f = st.file_uploader("Open project", type=["reno"], label_visibility="collapsed")
            if f is not None and f"{f.name}-{f.size}" != ss.get("project_key"):
                if open_project(f):
                    st.rerun()
                st.error("That file isn't a valid project.")
        if st.button("Start over", width="stretch"):
            ss.img = None
            reset_work()
            st.rerun()


sidebar()
