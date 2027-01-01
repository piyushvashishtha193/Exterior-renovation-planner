import io
from datetime import date

from fpdf import FPDF
from PIL import Image

from core.estimate import inr, qty_text

BLUE, INK, MUTED = (27, 75, 155), (22, 32, 44), (90, 103, 118)
LINE, HEAD = (216, 223, 232), (238, 242, 247)
MONEY = ("Material cost", "Labour cost", "Total", "Cost")
# the PDF's built-in font has no rupee sign, long dashes or curly quotes
SWAP = str.maketrans({"₹": "Rs. ", "–": "-", "—": "-", "‘": "'", "’": "'", "“": '"', "”": '"', "…": "...",
                      "•": "-", "\u00a0": " "})


def safe(text):
    """Text the PDF font can print; anything it can't becomes '?'."""
    return str(text).replace("₹ ", "₹").translate(SWAP).encode("latin-1", "replace").decode("latin-1")


def prints_fully(text):
    try:
        str(text).translate(SWAP).encode("latin-1")
        return True
    except UnicodeEncodeError:
        return False


class _PDF(FPDF):
    def footer(self):
        self.set_y(-10)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*MUTED)
        self.cell(0, 5, f"Advisory estimate, not a contractor quotation   |   Page {self.page_no()} of {{nb}}", align="R")
        self.set_text_color(*INK)


def _img(pdf, arr, x, y, box_w, box_h):
    """Place a photo inside a box without stretching it (tall photos are limited by height)."""
    s = min(box_w / arr.shape[1], box_h / arr.shape[0])
    w, h = arr.shape[1] * s, arr.shape[0] * s
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=88)
    pdf.image(buf, x=x, y=y, w=w, h=h)
    return h


def _heading(pdf, text):
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 9, safe(text), new_x="LMARGIN", new_y="NEXT")


def _fit(pdf, text, w):
    """Shorten text that would run into the next column."""
    text = safe(text)
    if pdf.get_string_width(text) <= w - 2.5:
        return text
    while text and pdf.get_string_width(text + "...") > w - 2.5:
        text = text[:-1]
    return text + "..."


def _table(pdf, df, widths, right=()):
    def header():
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_fill_color(*HEAD)
        pdf.set_draw_color(*LINE)
        for col, w in zip(df.columns, widths):
            pdf.cell(w, 7.5, _fit(pdf, col, w), border="B", fill=True, align="R" if col in right else "L")
        pdf.ln()

    header()
    for _, row in df.iterrows():
        if pdf.get_y() + 7 > pdf.h - 16:           # keep the column titles on every page
            pdf.add_page()
            header()
        last = str(row.iloc[0]) == "GRAND TOTAL"
        pdf.set_font("Helvetica", "B" if last else "", 9)
        for col, w in zip(df.columns, widths):
            v = row[col]
            txt = inr(v) if col in MONEY else str(v)
            pdf.cell(w, 7, _fit(pdf, txt, w), border="B", align="R" if col in right else "L")
        pdf.ln()


def build_pdf(before, after, priced, summ, scale_note, project="Exterior renovation", measurements=None,
              cost_range=None, designs=None):
    """priced: result of estimate.price. designs: [(name, total)] saved options to compare."""
    est = priced["est"]
    pdf = _PDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(True, 14)
    pdf.set_margins(14, 14)
    pdf.set_text_color(*INK)
    full = pdf.w - 28

    # ---- page 1: what it looks like and what it costs
    pdf.add_page()
    pdf.set_fill_color(*BLUE)
    pdf.rect(0, 0, pdf.w, 27, style="F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_xy(14, 7)
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 8, _fit(pdf, project, full), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Prepared on {date.today():%d %b %Y}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(*INK)

    half = (full - 8) / 2
    pdf.set_font("Helvetica", "B", 10)
    pdf.text(14, 36, "Current")
    pdf.text(14 + half + 8, 36, "Proposed")
    h = max(_img(pdf, a, x, 39, half, 104) for a, x in ((before, 14), (after, 14 + half + 8)))

    figures = [("Total estimate", priced["total"]), ("Material", priced["material"]), ("Labour", priced["labour"])]
    if priced["extra"]:
        figures.append(("Extras", priced["extra"]))
    y, w = 39 + h + 9, full / len(figures)
    for i, (label, value) in enumerate(figures):
        pdf.set_xy(14 + i * w, y)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(*MUTED)
        pdf.cell(w, 5, label, align="L")
        pdf.set_xy(14 + i * w, y + 5.5)
        pdf.set_font("Helvetica", "B", 20 if i == 0 else 15)
        pdf.set_text_color(*(BLUE if i == 0 else INK))
        pdf.cell(w, 9, f"Rs. {inr(value)}", align="L")
    pdf.set_text_color(*INK)
    if cost_range:
        pdf.set_xy(14, y + 16)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 5, f"Likely between Rs. {inr(cost_range[0])} and Rs. {inr(cost_range[1])}, "
                       "depending on the real size of the reference used for scale.")

    # ---- page 2: the numbers
    pdf.add_page()
    _heading(pdf, "Materials and quantities")
    t = est.copy()
    t["Measured"] = [f"{m:,.1f} {u}" for m, u in zip(est["Measured"], est["Measure unit"])]
    t["To buy"] = [qty_text(q, u) for q, u in zip(est["Qty to buy"], est["Unit"])]
    t["Wastage"] = [f"{w}%" for w in est["Wastage %"]]
    cols = ["Region", "Material", "Measured", "Wastage", "To buy", "Covers", "Material cost", "Labour cost", "Total"]
    _table(pdf, t[cols], [28, 63, 25, 19, 25, 35, 26, 24, 24],
           right=("Measured", "Wastage", "To buy", "Covers", "Material cost", "Labour cost", "Total"))

    pdf.ln(6)
    if pdf.get_y() + 26 + 7 * (len(summ) + len(priced["extras"])) > pdf.h - 16:      # keep it in one piece
        pdf.add_page()
    _heading(pdf, "Cost summary (Rs.)")
    summ = summ.copy()
    if priced["extras"]:
        summ.iloc[-1, 0] = "Materials and labour"
    _table(pdf, summ, [70, 40, 40, 40], right=MONEY)
    for name, how, cost in priced["extras"]:
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(70, 7, _fit(pdf, name, 70), border="B")
        pdf.cell(80, 7, _fit(pdf, how, 80), border="B", align="R")
        pdf.cell(40, 7, inr(cost), border="B", align="R", new_x="LMARGIN", new_y="NEXT")
    if priced["extras"]:
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(150, 8, "GRAND TOTAL")
        pdf.cell(40, 8, inr(priced["total"]), align="R", new_x="LMARGIN", new_y="NEXT")

    if designs:
        pdf.ln(6)
        if pdf.get_y() > pdf.h - 50:
            pdf.add_page()
        _heading(pdf, "Other saved designs")
        for name, total in designs:
            pdf.set_font("Helvetica", "", 9)
            pdf.cell(150, 7, _fit(pdf, name, 150), border="B")
            pdf.cell(40, 7, inr(total), border="B", align="R", new_x="LMARGIN", new_y="NEXT")

    # ---- page 3: where the numbers come from
    pdf.add_page()
    if measurements is not None and not measurements.empty:
        _heading(pdf, "Measured surfaces")
        m = measurements.copy()
        # leave out columns that are empty for this house (no railings, no pillars ticked, no own measurements)
        m = m.drop(columns=[c for c in ("Length (ft)", "Your measurement") if m[c].isna().all()]
                   + ([] if m["All 4 sides"].any() else ["All 4 sides"]))
        if "All 4 sides" in m:
            m["All 4 sides"] = m["All 4 sides"].map(lambda v: "yes" if v else "")
        m = m.astype(object).where(m.notna(), "").astype(str)
        widths = {"Region": 60, "Area (sqft)": 35, "Length (ft)": 30, "Height (ft)": 30, "All 4 sides": 30,
                  "Your measurement": 45}
        _table(pdf, m, [widths[c] for c in m.columns], right=[c for c in m.columns if c != "Region"])
        pdf.ln(6)

    if pdf.get_y() > pdf.h - 55:
        pdf.add_page()
    _heading(pdf, "How to read this")
    pdf.set_font("Helvetica", "", 9)
    notes = [
        f"Scale: {scale_note}.",
        "Areas are measured from a single photo; only the camera-facing surfaces are counted.",
        "Window and door openings are excluded from wall areas.",
        "Labour is charged on measured area; wastage applies to material only.",
        ("Extras included: " + ", ".join(n for n, _, _ in priced["extras"]) + ".") if priced["extras"]
        else "Scaffolding, primer, surface repair, transport and tax are not included.",
        "Rates are indicative. Confirm them, and the measurements, on site before ordering anything.",
    ]
    for n in notes:
        pdf.multi_cell(0, 5.5, "- " + safe(n), new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())
