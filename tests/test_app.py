"""Runs the real app without a browser and repeats things that used to go wrong."""
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from core import quality
from core.regions import new_region

ROOT = Path(__file__).parent.parent
MARK, DESIGN, COST, REPORT = "1 · Mark parts", "2 · Design", "3 · Cost", "4 · Report"
IMG = quality.read_photo(ROOT / "samples" / "modern-house.jpg")


def rect(x0, y0, x1, y1):
    m = np.zeros(IMG.shape[:2], bool)
    m[y0:y1, x0:x1] = True
    return m


def go(at, step):
    at.session_state["step"] = step
    at.run()
    assert not at.exception
    return at


def start(step=MARK):
    """A photo with one wall and two pillars marked."""
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.session_state["img"] = IMG
    at.session_state["img_url"] = "data:,"
    at.session_state["regions"] = [new_region("Main wall", rect(100, 100, 1100, 600), "manual"),
                                   new_region("Pillar", rect(120, 200, 160, 500), "manual"),
                                   new_region("Pillar", rect(600, 200, 640, 500), "manual")]
    return go(at, step)


def materials(at):
    return [r["material"] for r in at.session_state["regions"]]


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_marked_example_works_in_every_step():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    button(at, "Open the marked example").click().run()
    assert at.session_state["step"] == DESIGN
    assert len({m for m in materials(at)[:3]}) == 3        # three walls, each with its own material
    for step in (MARK, DESIGN, COST, REPORT):
        go(at, step)
        assert not at.error and not at.warning


@pytest.mark.parametrize("step", [MARK, DESIGN, COST, REPORT])
def test_nothing_marked_is_not_an_error(step):
    at = start()
    at.session_state["regions"] = []
    go(at, step)


def test_two_scale_clicks_on_the_same_spot():
    at = start()
    at.session_state["ref"] = [(50.0, 50.0), (50.0, 50.0)]
    go(at, COST)


def test_scale_length_survives_switching_tools_and_steps():
    at = start()
    at.session_state["ref"] = [(50.0, 50.0), (50.0, 150.0)]
    at.session_state["tool"] = "Scale"
    at.run()
    at.selectbox(key="ref_kind").set_value("Window (4 ft)").run()
    assert at.session_state["ref_ft"] == 4.0
    for tool in ("Draw", "Scale"):
        at.session_state["tool"] = tool
        at.run()
    go(at, COST)
    go(at, MARK)
    assert at.session_state["ref_ft"] == 4.0


def test_split_pillars_keep_their_own_materials():
    at = start(DESIGN)
    pillars = [r["id"] for r in at.session_state["regions"][1:]]
    at.toggle(key="samePillar").set_value(False).run()
    at.selectbox(key="mat" + pillars[0]).set_value("Brick cladding tiles").run()
    at.selectbox(key="mat" + pillars[1]).set_value("Granite slab cladding").run()
    for step in (COST, MARK, DESIGN):
        go(at, step)
    assert materials(at)[1:] == ["Brick cladding tiles", "Granite slab cladding"]


def test_new_material_starts_in_its_own_colour():
    at = start(DESIGN)
    wall = at.session_state["regions"][0]["id"]
    at.selectbox(key="mat" + wall).set_value("Exterior emulsion paint").run()
    at.selectbox(key="mat" + wall).set_value("Brick cladding tiles").run()
    assert at.session_state["regions"][0]["color"] == "#A0522D"


def test_undo_keeps_materials_picked_since():
    at = start()
    last = at.session_state["regions"][2]["id"]
    at.button(key="del" + last).click().run()
    for r in at.session_state["regions"]:
        r["material"] = "Texture finish"
    go(at, DESIGN)
    go(at, MARK)
    button(at, "Undo").click().run()
    assert materials(at) == ["Texture finish", "Texture finish", "Keep original"]


def test_saved_design_can_be_used_again():
    at = start(DESIGN)
    wall = at.session_state["regions"][0]["id"]
    at.selectbox(key="mat" + wall).set_value("Texture finish").run()
    at.text_input[0].set_value("First")            # a form: the name goes in with the button
    button(at, "Save this design").click().run()
    at.selectbox(key="mat" + wall).set_value("Natural stone cladding").run()
    at.button(key="useFirst").click().run()
    assert not at.exception
    assert materials(at)[0] == "Texture finish" and at.selectbox(key="mat" + wall).value == "Texture finish"


def test_clicking_the_current_step_stays_there():
    at = start(COST)
    at.session_state["last_step"] = COST
    at.segmented_control(key="step").set_value(None).run()
    assert at.session_state["step"] == COST


def test_pillar_on_four_sides_and_extras_raise_the_total():
    at = start(DESIGN)
    at.selectbox(key="matgrpPillar").set_value("Natural stone cladding").run()
    go(at, COST)
    total = lambda: next(m.value for m in at.markdown if 'class="figures"' in m.value)
    first = total()
    pillar = at.session_state["regions"][1]["id"]
    at.checkbox(key="side4" + pillar).check().run()
    assert at.session_state["wrap"] == {pillar} and total() != first
    second = total()
    at.checkbox(key="ex_onGST").check().run()
    assert "Extras" in total() and total() != second
    go(at, REPORT)
    go(at, COST)
    assert at.checkbox(key="ex_onGST").value and at.checkbox(key="side4" + pillar).value


@pytest.fixture
def models(monkeypatch):
    """Pretend the AI models are in a given state."""
    import streamlit as st
    from core import detect, smart

    def set_to(edges, parts):
        monkeypatch.setattr(smart, "status", lambda *a: edges)
        monkeypatch.setattr(detect, "status", lambda: parts)
        st.cache_data.clear()
        st.cache_resource.clear()                          # or a model faked by another test stays
    yield set_to
    st.cache_data.clear()
    st.cache_resource.clear()


@pytest.mark.parametrize("edges, parts, offers", [
    ("off", "off", 0), ("missing", "missing", 2), ("ready", "missing", 1), ("ready", "ready", 0)])
def test_models_are_only_offered_when_they_can_be_downloaded(models, edges, parts, offers):
    models(edges, parts)
    at = start()
    assert sum(b.label.startswith(("Exact edges", "Edges, gates")) for b in at.button) == offers
    at.session_state["tool"] = "Magic"
    at.run()
    assert not at.exception
    assert bool(at.slider) is (edges != "ready")           # the colour range is for the simple Magic only


def test_found_parts_become_regions_and_undo_removes_them(models, monkeypatch):
    from core import detect, smart
    models("ready", "ready")
    monkeypatch.setattr(smart, "load", lambda: None)
    monkeypatch.setattr(smart, "read", lambda model, img: "seen")
    monkeypatch.setattr(detect, "load", lambda: None)
    monkeypatch.setattr(detect, "find", lambda *a: [("Main wall", rect(100, 100, 1100, 600)), ("Door", rect(300, 300, 360, 500))])
    at = start()
    at.session_state["regions"] = []
    at.run()
    button(at, "Find the parts for me").click().run()
    assert not at.exception
    assert [r["part"] for r in at.session_state["regions"]] == ["Main wall", "Door"]
    button(at, "Undo").click().run()
    assert at.session_state["regions"] == []


def test_finding_nothing_says_so(models, monkeypatch):
    from core import detect, smart
    models("ready", "ready")
    monkeypatch.setattr(smart, "load", lambda: None)
    monkeypatch.setattr(smart, "read", lambda model, img: "seen")
    monkeypatch.setattr(detect, "load", lambda: None)
    monkeypatch.setattr(detect, "find", lambda *a: [])
    at = start()
    at.session_state["regions"] = []
    at.run()
    button(at, "Find the parts for me").click().run()
    assert at.session_state["regions"] == [] and at.warning and not at.exception


def test_wrongly_recognised_part_can_be_renamed():
    at = start()
    wall = at.session_state["regions"][0]
    wall["material"], wall["color"] = "Granite slab cladding", "#8F8A85"
    at.run()
    at.selectbox(key="type" + wall["id"]).set_value("Pillar").run()
    assert at.session_state["regions"][0]["part"] == "Pillar" and materials(at)[0] == "Granite slab cladding"
    at.selectbox(key="type" + wall["id"]).set_value("Window").run()          # granite doesn't suit a window
    assert at.session_state["regions"][0]["part"] == "Window" and materials(at)[0] == "Keep original"


def test_corners_change_the_sizes_and_survive_every_step():
    at = start()
    at.session_state["ref"] = [(200.0, 150.0), (200.0, 400.0)]
    at.run()
    wall = at.session_state["regions"][0]["id"]
    area = lambda: dict(zip(at.session_state["facts"]["table"]["id"], at.session_state["facts"]["table"]["Area (sqft)"]))[wall]
    flat = area()
    at.session_state["angled"] = True
    at.session_state["corners"] = [(100.0, 60.0), (1100.0, 180.0), (1100.0, 520.0), (100.0, 640.0)]
    at.session_state["tool"] = "Scale"
    at.run()
    assert not at.exception and area() > 1.2 * flat                    # the far side is bigger than it looks
    at.session_state["regions"][0]["material"] = "Exterior wall tiles (2x1 ft)"
    for step in (DESIGN, COST, REPORT, MARK):
        go(at, step)
    assert at.session_state["angled"] and area() > 1.2 * flat
    at.toggle(key="angled").set_value(False).run()
    assert at.session_state["corners"] == [] and area() == flat


@pytest.mark.parametrize("edges, parts, ours, how", [
    ("ready", "ready", "ready", "all"), ("ready", "missing", "ready", "edges"), ("off", "off", "ready", "alone"),
    ("off", "off", "off", None)])
def test_finding_parts_uses_what_is_installed(models, monkeypatch, edges, parts, ours, how):
    from core import detect, facade, smart
    used = []
    monkeypatch.setattr(facade, "status", lambda: ours)
    monkeypatch.setattr(facade, "load", lambda: "our model")
    monkeypatch.setattr(smart, "load", lambda: "sam")
    monkeypatch.setattr(smart, "read", lambda model, img: "seen")
    monkeypatch.setattr(detect, "load", lambda: "clipseg")
    monkeypatch.setattr(detect, "find", lambda d, *a: used.append("all" if d else "edges") or [("Door", rect(300, 300, 360, 500))])
    monkeypatch.setattr(facade, "find", lambda *a: used.append("alone") or [("Door", rect(300, 300, 360, 500))])
    models(edges, parts)
    at = start()
    at.session_state["regions"] = []
    at.run()
    offered = [b for b in at.button if b.label == "Find the parts for me"]
    assert bool(offered) is (how is not None)
    if offered:
        offered[0].click().run()
        assert not at.exception and used == [how]
        assert [r["part"] for r in at.session_state["regions"]] == ["Door"]


def test_big_models_failing_falls_back_to_the_small_one(models, monkeypatch):
    from core import detect, facade, smart
    models("ready", "ready")
    monkeypatch.setattr(smart, "load", lambda: "sam")
    monkeypatch.setattr(smart, "read", lambda model, img: (_ for _ in ()).throw(MemoryError("no room")))
    monkeypatch.setattr(facade, "status", lambda: "ready")
    monkeypatch.setattr(facade, "load", lambda: "our model")
    monkeypatch.setattr(facade, "find", lambda *a: [("Window", rect(300, 300, 360, 500))])
    at = start()
    at.session_state["regions"] = []
    at.run()
    button(at, "Find the parts for me").click().run()
    assert not at.exception and [r["part"] for r in at.session_state["regions"]] == ["Window"]
