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


@pytest.mark.parametrize("status, offer", [("missing", True), ("off", False), ("ready", False)])
def test_smart_model_is_only_offered_when_it_can_be_downloaded(monkeypatch, status, offer):
    import streamlit as st
    from core import smart
    monkeypatch.setattr(smart, "status", lambda: status)
    st.cache_data.clear()
    at = start()
    assert any(b.label == "Download it" for b in at.button) is offer
    at.session_state["tool"] = "Magic"
    at.run()
    assert not at.exception
    assert bool(at.slider) is (status != "ready")          # the colour range is for the simple Magic only
    st.cache_data.clear()
