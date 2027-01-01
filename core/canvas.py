"""Photo viewer used for marking: zoom like a PDF viewer (- 100% +, Ctrl+scroll),
drag to pan, a magnifier next to the cursor, and click / drag events sent back
to Python in photo pixel coordinates. On a touch screen one finger marks and two
fingers zoom and move the photo.

While drawing a shape, a line follows the cursor and clicking the first point closes it.

Built on st.components.v2, so the JS runs directly on the page (no iframe).
"""
import base64
import io

import streamlit as st
from PIL import Image

CSS = """
.pc-root { font-family: inherit; user-select: none; -webkit-user-select: none; }
.pc-bar { display: flex; align-items: center; gap: 6px; margin-bottom: 8px; flex-wrap: wrap; }
.pc-bar button { font-family: inherit; border: 1px solid var(--st-border-color, #D8DFE8); background: #fff; border-radius: 8px;
  height: 36px; min-width: 36px; padding: 0 10px; cursor: pointer; font-size: 14px; color: #16202C; }
.pc-bar button:hover { border-color: var(--st-primary-color, #1B4B9B); color: var(--st-primary-color, #1B4B9B); }
.pc-bar button.on { background: rgba(27,75,155,.1); border-color: var(--st-primary-color, #1B4B9B);
  color: var(--st-primary-color, #1B4B9B); }
.pc-zoom { min-width: 52px; text-align: center; font-size: 14px; font-variant-numeric: tabular-nums; }
.pc-bar svg { width: 16px; height: 16px; vertical-align: -3px; }
.pc-hint { margin-left: auto; font-size: 14px; color: #5A6776; }
.pc-view { overflow: auto; max-height: 72vh; border-radius: 8px; border: 1px solid var(--st-border-color, #D8DFE8);
  background: #E6EBF1; touch-action: none; }
.pc-stage { position: relative; line-height: 0; }
.pc-img { width: 100%; display: block; pointer-events: none; }
.pc-svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; }
.pc-loupe { position: fixed; width: 150px; height: 150px; border-radius: 50%; border: 3px solid #fff;
  box-shadow: 0 4px 18px rgba(0,0,0,.35); background-repeat: no-repeat; pointer-events: none;
  display: none; z-index: 1000; }
.pc-loupe::before, .pc-loupe::after { content: ""; position: absolute; background: rgba(255,0,0,.8); }
.pc-loupe::before { left: 50%; top: 30%; bottom: 30%; width: 1px; }
.pc-loupe::after { top: 50%; left: 30%; right: 30%; height: 1px; }
"""

JS = """
const STEPS = [1, 1.25, 1.5, 2, 3, 4, 6];
const MAG = 3;

function build(parent) {
  const root = document.createElement('div');
  root.className = 'pc-root';
  root.innerHTML = `
    <div class="pc-bar">
      <button data-a="out" title="Zoom out">&minus;</button>
      <span class="pc-zoom">100%</span>
      <button data-a="in" title="Zoom in">+</button>
      <button data-a="fit" title="Fit to width">Fit</button>
      <button data-a="mag" class="on" title="Magnifier next to the cursor"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5L21 21"/></svg> Magnifier</button>
      <span class="pc-hint"></span>
    </div>
    <div class="pc-view"><div class="pc-stage">
      <img class="pc-img" draggable="false"/>
      <svg class="pc-svg" preserveAspectRatio="none"></svg>
    </div></div>
    <div class="pc-loupe"></div>`;
  parent.appendChild(root);
  const q = s => root.querySelector(s);
  const st = { z: 1, mag: true, down: null, fingers: new Map(), pinch: null, reach: 12, view: q('.pc-view'), stage: q('.pc-stage'), img: q('.pc-img'),
               svg: q('.pc-svg'), loupe: q('.pc-loupe'), zl: q('.pc-zoom') };
  root._st = st;

  const toPhoto = e => {
    const r = st.img.getBoundingClientRect(), d = root._data;
    return { x: (e.clientX - r.left) / r.width * d.w, y: (e.clientY - r.top) / r.height * d.h,
             inside: e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom };
  };

  // the spot of the photo under a screen position, and zooming so that a spot ends up under one
  const spot = (cx, cy) => {
    const v = st.view, r = v.getBoundingClientRect();
    return { x: (v.scrollLeft + cx - r.left) / st.z, y: (v.scrollTop + cy - r.top) / st.z };
  };
  const place = (z, p, cx, cy) => {
    const v = st.view, r = v.getBoundingClientRect();
    st.z = z = Math.min(6, Math.max(1, z)); st.stage.style.width = (z * 100) + '%';
    v.scrollLeft = p.x * z - (cx - r.left); v.scrollTop = p.y * z - (cy - r.top);
    st.zl.textContent = Math.round(z * 100) + '%';
    draw(root);
  };
  const setZoom = (z, cx, cy) => {
    const v = st.view, r = v.getBoundingClientRect();
    cx = cx ?? r.left + v.clientWidth / 2; cy = cy ?? r.top + v.clientHeight / 2;
    place(z, spot(cx, cy), cx, cy);
  };
  root._setZoom = setZoom;

  root.querySelector('.pc-bar').addEventListener('click', e => {
    const a = e.target.closest('button')?.dataset.a; if (!a) return;
    if (a === 'in') setZoom(STEPS.find(s => s > st.z + 0.01) ?? 6);
    if (a === 'out') setZoom([...STEPS].reverse().find(s => s < st.z - 0.01) ?? 1);
    if (a === 'fit') setZoom(1);
    if (a === 'mag') { st.mag = !st.mag; e.target.closest('button').classList.toggle('on', st.mag); }
  });

  st.view.addEventListener('wheel', e => {
    if (!e.ctrlKey && !e.metaKey) return;          // plain wheel scrolls, Ctrl+wheel zooms
    e.preventDefault();
    setZoom(st.z * (e.deltaY < 0 ? 1.15 : 1 / 1.15), e.clientX, e.clientY);
  }, { passive: false });

  const between = () => {                          // distance and middle of the first two fingers
    const [a, b] = [...st.fingers.values()];
    return { d: Math.max(Math.hypot(a.x - b.x, a.y - b.y), 1), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
  };
  const lift = e => {                              // true if this finger was part of a two-finger move
    st.fingers.delete(e.pointerId);
    const two = !!st.pinch;
    if (!st.fingers.size) st.pinch = null;         // the last finger to leave must not mark anything either
    return two;
  };

  st.view.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    st.reach = e.pointerType === 'touch' ? 22 : 12;
    if (e.pointerType === 'touch') {
      st.fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (st.fingers.size > 1) {
        if (!st.pinch) { const m = between(); st.pinch = { d: m.d, z: st.z, p: spot(m.x, m.y) }; }
        st.down = st.box = st.cur = null; st.loupe.style.display = 'none'; draw(root);
        return;
      }
    }
    st.down = { cx: e.clientX, cy: e.clientY, sl: st.view.scrollLeft, stp: st.view.scrollTop, p: toPhoto(e), moved: false };
    st.view.setPointerCapture(e.pointerId);
  });
  st.view.addEventListener('pointermove', e => {
    if (st.fingers.has(e.pointerId)) st.fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (st.pinch) {
      if (st.fingers.size > 1) { const m = between(); place(st.pinch.z * m.d / st.pinch.d, st.pinch.p, m.x, m.y); }
      return;
    }
    const p = toPhoto(e);
    loupe(root, e, p);
    if (root._data.tool === 'Draw' && root._data.pts.length) { st.cur = p; draw(root); }
    const d = st.down; if (!d) return;
    const dx = e.clientX - d.cx, dy = e.clientY - d.cy;
    if (Math.hypot(dx, dy) > 6) d.moved = true;
    if (!d.moved) return;
    if (root._data.tool === 'Draw' || root._data.tool === 'Erase') { st.box = [d.p, p]; draw(root); }
    else { st.view.scrollLeft = d.sl - dx; st.view.scrollTop = d.stp - dy; }   // drag = pan
  });
  st.view.addEventListener('pointercancel', e => { lift(e); st.down = st.box = null; draw(root); });
  st.view.addEventListener('pointerup', e => {
    if (lift(e)) return;
    const d = st.down; st.down = null; if (!d) return;
    const p = toPhoto(e), api = root._api;
    if (!d.moved) { if (d.p.inside) api.setTriggerValue('click', { x: d.p.x, y: d.p.y, close: nearStart(root, d.p) }); }
    else if (root._data.tool === 'Draw' || root._data.tool === 'Erase') {
      st.box = null; draw(root);
      api.setTriggerValue('box', { x0: d.p.x, y0: d.p.y, x1: p.x, y1: p.y });
    }
  });
  st.view.addEventListener('pointerleave', () => { st.loupe.style.display = 'none'; st.cur = null; draw(root); });
  return root;
}

// true when a shape has 3+ points and p is on top of its first one
function nearStart(root, p) {
  const d = root._data, st = root._st;
  if (d.tool !== 'Draw' || d.pts.length < 3 || !p) return false;
  const unit = d.w / Math.max(st.img.getBoundingClientRect().width, 1);
  return Math.hypot(p.x - d.pts[0][0], p.y - d.pts[0][1]) < st.reach * unit;
}

function loupe(root, e, p) {
  const st = root._st, L = st.loupe;
  if (!st.mag || !p.inside) { L.style.display = 'none'; return; }
  const r = st.img.getBoundingClientRect();
  L.style.display = 'block';
  const size = L.offsetWidth, right = e.clientX + 24;                  // on the other side where there is no room
  L.style.left = (right + size > innerWidth ? Math.max(0, e.clientX - 24 - size) : right) + 'px';
  L.style.top = Math.max(0, e.clientY - 18 - size) + 'px';
  L.style.backgroundImage = `url(${st.img.src})`;
  L.style.backgroundSize = `${r.width * MAG}px ${r.height * MAG}px`;
  L.style.backgroundPosition = `${-((e.clientX - r.left) * MAG - 75)}px ${-((e.clientY - r.top) * MAG - 75)}px`;
}

function draw(root) {
  const st = root._st, d = root._data; if (!d) return;
  const unit = d.w / Math.max(st.img.getBoundingClientRect().width, 1);   // photo px per screen px
  const dot = (p, c, r) => `<circle cx="${p[0]}" cy="${p[1]}" r="${r * unit}" fill="${c}" stroke="#000" stroke-width="1" vector-effect="non-scaling-stroke"/>`;
  let s = '';
  if (d.pts.length > 1) {
    const pts = d.pts.map(p => p.join(',')).join(' ');
    s += `<polyline points="${pts}" fill="none" stroke="#FFD600" stroke-width="2" vector-effect="non-scaling-stroke"/>`;
  }
  const closing = nearStart(root, st.cur);
  if (d.pts.length && st.cur && !st.box) {
    const a = d.pts[d.pts.length - 1], b = closing ? d.pts[0] : [st.cur.x, st.cur.y];
    s += `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="#FFD600" stroke-width="2" stroke-dasharray="5 4" vector-effect="non-scaling-stroke"/>`;
  }
  (d.grid || []).forEach(l => s += `<line x1="${l[0]}" y1="${l[1]}" x2="${l[2]}" y2="${l[3]}" stroke="#FFC928" stroke-width="1.5" vector-effect="non-scaling-stroke"/>`);
  (d.corners || []).forEach(p => s += dot(p, '#FFC928', 5.5));
  d.pts.forEach((p, i) => s += dot(p, '#FFD600', i === 0 && d.pts.length > 2 ? (closing ? 10 : 7) : 4.5));
  if (d.ref.length === 2) s += `<line x1="${d.ref[0][0]}" y1="${d.ref[0][1]}" x2="${d.ref[1][0]}" y2="${d.ref[1][1]}" stroke="#E61E1E" stroke-width="3" vector-effect="non-scaling-stroke"/>`;
  d.ref.forEach(p => s += dot(p, '#E61E1E', 5.5));
  if (st.box) {
    const [a, b] = st.box, er = d.tool === 'Erase';
    s += `<rect x="${Math.min(a.x, b.x)}" y="${Math.min(a.y, b.y)}" width="${Math.abs(a.x - b.x)}" height="${Math.abs(a.y - b.y)}"
           fill="${er ? 'rgba(230,30,30,.15)' : 'rgba(255,214,0,.18)'}" stroke="${er ? '#E61E1E' : '#FFD600'}"
           stroke-width="2" stroke-dasharray="6 4" vector-effect="non-scaling-stroke"/>`;
  }
  st.svg.innerHTML = s;
}

export default function (component) {
  const { data, parentElement } = component;
  const root = parentElement.querySelector('.pc-root') || build(parentElement);
  root._api = component;
  root._data = data;
  const st = root._st;
  if (st.img.getAttribute('src') !== data.src) st.img.setAttribute('src', data.src);
  st.svg.setAttribute('viewBox', `0 0 ${data.w} ${data.h}`);
  st.view.style.cursor = 'crosshair';
  const touch = matchMedia('(pointer: coarse)').matches, hint = data.hint || '';
  root.querySelector('.pc-hint').textContent = touch ? hint.replace(', Ctrl+scroll to zoom', '') + '. Two fingers zoom' : hint;
  if (st.img.complete) draw(root); else st.img.onload = () => draw(root);
}
"""


def to_data_url(arr, quality=88):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def photo_canvas(src, w, h, tool, pts, ref, hint, corners=(), grid=(), key="canvas"):
    """Returns (click, box): click = {x, y, close} for a single click (close = it landed on the first
    point of the shape being drawn), box = {x0, y0, x1, y1} for a drag with the Draw or Erase tool.
    Both are in photo pixels and are None when nothing happened this run."""
    component = st.components.v2.component("reno_canvas", css=CSS, js=JS)
    res = component(data={"src": src, "w": w, "h": h, "tool": tool, "hint": hint,
                          "pts": [list(p) for p in pts], "ref": [list(p) for p in ref],
                          "corners": [list(p) for p in corners], "grid": [list(g) for g in grid]},
                    key=key, on_click_change=lambda: None, on_box_change=lambda: None)
    return getattr(res, "click", None), getattr(res, "box", None)
