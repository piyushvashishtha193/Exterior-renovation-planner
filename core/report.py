import tempfile
from datetime import date

from fpdf import FPDF
from PIL import Image


def _img(pdf, arr, x, y, w):
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        Image.fromarray(arr).save(f.name, quality=88)
        h = w * arr.shape[0] / arr.shape[1]
        pdf.image(f.name, x=x, y=y, w=w)
    return h


def _table(pdf, df, widths, money_cols=()):
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_fill_color(235, 235, 235)
    for col, w in zip(df.columns, widths):
        pdf.cell(w, 7, str(col), border=1, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 8)
    for _, row in df.iterrows():
        bold = str(row.iloc[0]) == "GRAND TOTAL"
        pdf.set_font("Helvetica", "B" if bold else "", 8)
        for col, w in zip(df.columns, widths):
            v = row[col]
            txt = f"{v:,.0f}" if col in money_cols else str(v)
            pdf.cell(w, 6, txt[:40], border=1)
        pdf.ln()


def build_pdf(before, after, est, summ, scale_note, project="Exterior renovation", measurements=None):
    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(True, 12)

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 9, project, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 5, f"Prepared on {date.today():%d %b %Y}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    y = pdf.get_y()
    pdf.set_font("Helvetica", "B", 10)
    pdf.text(10, y + 3, "Current")
    pdf.text(150, y + 3, "Proposed")
    h1 = _img(pdf, before, 10, y + 5, 135)
    h2 = _img(pdf, after, 150, y + 5, 135)
    pdf.set_y(y + 8 + max(h1, h2))

    if measurements is not None and not measurements.empty:
        m = measurements.copy()
        # leave out columns that are empty for this house (no railings, no pillars ticked, no own measurements)
        if m["Length (ft)"].isna().all():
            m = m.drop(columns=["Length (ft)"])
        if not m["All 4 sides"].any():
            m = m.drop(columns=["All 4 sides"])
        else:
            m["All 4 sides"] = m["All 4 sides"].map(lambda v: "yes" if v else "")
        if m["Your measurement"].isna().all():
            m = m.drop(columns=["Your measurement"])
        m = m.fillna("").astype(str).replace({"nan": "", "None": ""})
        if pdf.get_y() + 20 + 6 * len(m) > pdf.h - 12:
            pdf.add_page()
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Measured surfaces", new_x="LMARGIN", new_y="NEXT")
        widths = {"Region": 45, "Area (sqft)": 35, "Length (ft)": 30, "Height (ft)": 30,
                  "All 4 sides": 30, "Your measurement": 45}
        _table(pdf, m, [widths[c] for c in m.columns])

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Materials and quantities", new_x="LMARGIN", new_y="NEXT")
    money = ("Material cost", "Labour cost", "Total")
    cols = ["Region", "Material", "Measured", "Measure unit", "Wastage %", "Qty to buy", "Unit", "Covers", *money]
    _table(pdf, est[cols], [26, 52, 18, 24, 17, 18, 13, 27, 27, 27, 28], money)

    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Cost summary (Rs.)", new_x="LMARGIN", new_y="NEXT")
    _table(pdf, summ, [50, 40, 40, 40], money)

    pdf.ln(5)
    pdf.set_font("Helvetica", "", 8)
    notes = [
        f"Scale: {scale_note}",
        "Areas are measured from a single photo; only the camera-facing surfaces are counted.",
        "Window and door openings are excluded from wall areas.",
        "Labour is charged on measured area; wastage applies to material only.",
        "Rates are indicative and editable. This estimate is advisory, not a contractor quotation.",
    ]
    for n in notes:
        pdf.multi_cell(0, 4.5, "- " + n, new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())
