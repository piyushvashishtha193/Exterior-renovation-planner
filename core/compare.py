"""Before / after viewer. "Slider" shows both photos with a divider to drag; "Hold" shows the
current photo and swaps in the new design while it is pressed. Ctrl+scroll, double-click or two
fingers zoom."""
import streamlit as st

CSS = """
.cmp { position: relative; overflow: hidden; border-radius: 8px; user-select: none; -webkit-user-select: none;
  touch-action: pan-y; outline: none; line-height: 0; background: #E6EBF1; font-family: inherit; }
.cmp:focus-visible { box-shadow: 0 0 0 3px var(--st-primary-color, #1B4B9B); }
.cmp.slider { cursor: ew-resize; } .cmp.hold { cursor: pointer; }
.cmp-stage { position: relative; transform-origin: 0 0; }
.cmp img { width: 100%; display: block; pointer-events: none; }
.cmp-b { position: absolute; inset: 0; height: 100%; }
.cmp.hold .cmp-b { opacity: 0; transition: opacity .12s; } .cmp.hold.down .cmp-b { opacity: 1; }
.cmp-line { position: absolute; top: 0; bottom: 0; width: 3px; margin-left: -1.5px; background: #fff;
  box-shadow: 0 0 6px rgba(0,0,0,.45); pointer-events: none; }
.cmp-knob { position: absolute; top: 50%; left: 50%; width: 40px; height: 40px; margin: -20px 0 0 -20px; border-radius: 50%;
  background: #FFC928; box-shadow: 0 2px 8px rgba(0,0,0,.35); display: flex; align-items: center; justify-content: center; }
.cmp-knob svg { width: 22px; height: 22px; }
.cmp.hold .cmp-line { display: none; }
.cmp-tag { position: absolute; top: 12px; background: rgba(14,24,38,.78); color: #fff; font-size: 14px; line-height: 1;
  padding: 7px 11px; border-radius: 6px; pointer-events: none; }
.cmp-l { left: 12px; } .cmp-r { right: 12px; } .cmp.hold .cmp-r { display: none; }
@media (prefers-reduced-motion: reduce) { .cmp.hold .cmp-b { transition: none; } }
"""

JS = """
function build(parent) {
  const el = document.createElement('div');
  el.className = 'cmp'; el.tabIndex = 0;
  el.innerHTML = `<div class="cmp-stage"><img class="cmp-a" alt="Current house" draggable="false"/>
      <img class="cmp-b" alt="New design" draggable="false"/></div>
    <div class="cmp-line"><div class="cmp-knob"><svg viewBox="0 0 24 24" fill="none" stroke="#16202C" stroke-width="2.4"
      stroke-linecap="round" stroke-linejoin="round"><path d="M9 6l-6 6 6 6M15 6l6 6-6 6"/></svg></div></div>
    <span class="cmp-tag cmp-l"></span><span class="cmp-tag cmp-r">New design</span>`;
  parent.appendChild(el);
  const q = s => el.querySelector(s);
  const s = el._s = { f: .5, z: 1, x: 0, y: 0, a: q('.cmp-a'), b: q('.cmp-b'), stage: q('.cmp-stage'),
                      line: q('.cmp-line'), l: q('.cmp-l'), r: q('.cmp-r'), down: null, fingers: new Map(), pinch: null };
  const draw = el._draw = () => {
    const w = el.clientWidth, h = el.clientHeight;
    s.x = Math.min(0, Math.max(w - w * s.z, s.x)); s.y = Math.min(0, Math.max(h - h * s.z, s.y));
    el.style.touchAction = s.z > 1 ? 'none' : 'pan-y';                 // a finger scrolls the page until zoomed in
    s.stage.style.transform = `translate(${s.x}px,${s.y}px) scale(${s.z})`;
    if (s.mode === 'slider') {
      const cut = (s.f * w - s.x) / s.z / Math.max(w, 1) * 100;       // divider position on the photo, in %
      s.b.style.clipPath = `inset(0 0 0 ${Math.min(100, Math.max(0, cut))}%)`;
      s.line.style.left = s.f * 100 + '%';
      s.l.textContent = 'Current';
      s.l.style.opacity = s.f < .14 ? 0 : 1; s.r.style.opacity = s.f > .86 ? 0 : 1;
      el.setAttribute('aria-valuenow', Math.round(s.f * 100));
    } else {
      s.b.style.clipPath = 'none'; s.r.style.opacity = 1;
      s.l.textContent = s.down ? 'New design' : 'Current. Press and hold to see the new design'; s.l.style.opacity = 1;
    }
  };
  const zoom = (z, cx, cy) => {
    const r = el.getBoundingClientRect(), mx = cx - r.left, my = cy - r.top;
    z = Math.min(5, Math.max(1, z));
    s.x = mx - (mx - s.x) * z / s.z; s.y = my - (my - s.y) * z / s.z; s.z = z; draw();
  };
  const at = e => { const r = el.getBoundingClientRect(); return Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)); };
  const between = () => {                                              // distance and middle of two fingers
    const [a, b] = [...s.fingers.values()], r = el.getBoundingClientRect();
    return { d: Math.max(Math.hypot(a.x - b.x, a.y - b.y), 1), x: (a.x + b.x) / 2 - r.left, y: (a.y + b.y) / 2 - r.top };
  };
  el.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    el.setPointerCapture(e.pointerId);
    if (e.pointerType === 'touch') s.fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (s.fingers.size > 1) {
      if (!s.pinch) {
        const m = between(); s.pinch = { d: m.d, z: s.z, x: (m.x - s.x) / s.z, y: (m.y - s.y) / s.z };
        if (s.down) s.f = s.down.f;                                    // the first finger had moved the divider
      }
      s.down = null; el.classList.remove('down'); draw(); return;
    }
    const near = Math.abs(at(e) - s.f) * el.clientWidth < 28;
    s.down = { x: e.clientX, y: e.clientY, f: s.f, pan: s.z > 1 && !(s.mode === 'slider' && near) };
    if (s.mode === 'slider' && !s.down.pan) s.f = at(e);
    el.classList.add('down'); draw();
  });
  el.addEventListener('pointermove', e => {
    if (s.fingers.has(e.pointerId)) s.fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (s.pinch) {
      if (s.fingers.size < 2) return;
      const m = between(); s.z = Math.min(5, Math.max(1, s.pinch.z * m.d / s.pinch.d));
      s.x = m.x - s.pinch.x * s.z; s.y = m.y - s.pinch.y * s.z; draw(); return;
    }
    const d = s.down; if (!d) return;
    if (d.pan) { s.x += e.clientX - d.x; s.y += e.clientY - d.y; d.x = e.clientX; d.y = e.clientY; }
    else if (s.mode === 'slider') s.f = at(e);
    draw();
  });
  ['pointerup', 'pointercancel', 'lostpointercapture'].forEach(n => el.addEventListener(n, e => {
    s.fingers.delete(e.pointerId); if (!s.fingers.size) s.pinch = null;
    if (n === 'pointercancel' && s.down) s.f = s.down.f;               // the finger was scrolling the page
    s.down = null; el.classList.remove('down'); draw(); }));
  el.addEventListener('wheel', e => {
    if (!e.ctrlKey && !e.metaKey) return;                              // plain wheel scrolls the page
    e.preventDefault(); zoom(s.z * (e.deltaY < 0 ? 1.15 : 1 / 1.15), e.clientX, e.clientY);
  }, { passive: false });
  el.addEventListener('dblclick', e => { if (s.z > 1) { s.z = 1; s.x = s.y = 0; draw(); } else zoom(2.5, e.clientX, e.clientY); });
  el.addEventListener('keydown', e => {
    if (s.mode === 'slider' && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
      s.f = Math.min(1, Math.max(0, s.f + (e.key === 'ArrowLeft' ? -.04 : .04))); e.preventDefault(); draw(); }
    if (s.mode === 'hold' && e.key === ' ') { s.down = {}; el.classList.add('down'); e.preventDefault(); draw(); }
  });
  el.addEventListener('keyup', e => { if (e.key === ' ') { s.down = null; el.classList.remove('down'); draw(); } });
  new ResizeObserver(draw).observe(el);
  return el;
}

export default function ({ data, parentElement }) {
  const el = parentElement.querySelector('.cmp') || build(parentElement), s = el._s;
  s.mode = data.mode;
  el.classList.toggle('slider', data.mode === 'slider'); el.classList.toggle('hold', data.mode === 'hold');
  if (data.mode === 'slider') {
    el.setAttribute('role', 'slider'); el.setAttribute('aria-valuemin', 0); el.setAttribute('aria-valuemax', 100);
    el.setAttribute('aria-label', 'Compare the current house with the new design');
  } else { el.setAttribute('role', 'button'); el.setAttribute('aria-label', 'Hold to see the new design'); }
  if (s.a.getAttribute('src') !== data.before) s.a.setAttribute('src', data.before);
  if (s.b.getAttribute('src') !== data.after) s.b.setAttribute('src', data.after);
  s.a.onload = el._draw; el._draw();
}
"""


def compare(before, after, mode="slider", key="compare"):
    """before / after: data URLs of two photos of the same size."""
    component = st.components.v2.component("reno_compare", css=CSS, js=JS)
    component(data={"before": before, "after": after, "mode": mode}, key=key)
