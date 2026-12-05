# Exterior Renovation Planner

My submission for the E2M AI Intern assessment (Piyush Vashishtha).

Upload a photo of a house front, mark the walls / pillars / railings (or auto-detect them), try materials on them, compare before and after, and get a quantity + cost estimate as a PDF.

Live demo: [add link]

No photo handy? The start page has two samples: a brick house (photo by Viktor Forgacs on Unsplash) and an Indian house that needs renovation (an AI-generated image, used only for the demo).

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py
pytest tests
```

`requirements.txt` installs the CPU-only build of torch, which is enough for detection and small enough for Streamlit Community Cloud. The first run downloads two models (SegFormer and CLIPSeg) from Hugging Face. If memory is tight on the host, set `RENO_LIGHT=1` to skip CLIPSeg (balconies and parapets are then marked by hand).

## How to use

1. Upload one or more photos. Each is scored on sharpness, light and resolution; unusable ones are rejected with the reason, and the clearest one is picked. Parts are then **detected automatically**: SegFormer (ADE20K) finds walls, windows, doors, railings, pillars and gates, CLIPSeg (text-prompted) finds balconies and parapets, and the roof edge is taken from the top of the building outline. Each region is labelled on the photo.
2. **Mark parts** – review what was detected and fix it, or add parts yourself:
   - **Magic** – click once inside a door, wall or pillar and the whole area with a similar colour is selected (OpenCV flood fill). Windows inside a wall stay out automatically.
   - **Draw** – drag a box, or click points around an odd shape and press Finish.
   - **Scale** – click the top and bottom of the main door.

   The photo viewer zooms like a PDF viewer (− 100% +, or Ctrl + scroll), drags to move, and shows a magnifier next to the cursor for precise clicks. A region added later sits on top, so mark walls first and windows/doors after.
3. **Materials & preview** – pick a design style (Modern grey, Warm earthy, Classic white, Contemporary wood) to fill every part with a matching set of materials and colours, or turn on *Compare all styles* to see all four on your own house with their total cost. A material guide lists where each material suits, how long it lasts, upkeep and rates. Then fine-tune: pick a material for each region (only the ones that make sense for that part are listed) and a colour. Parts of the same type (e.g. all pillars) share one material by default. The preview updates by itself: press and hold the photo to see the new design, or view side by side. Both images can be downloaded. Designs can be saved and switched.
4. **Measurements & cost** – area of every marked part (railings also get a length), whether or not it has a material yet. Pillars can be counted on all 4 sides, and any measurement can be replaced with your own tape-measured value. Then quantity, coverage and cost per region. Rates can be edited and everything updates.
5. **Report** – download a PDF with before/after, quantities and costs.

The sidebar has **Download project**, which saves everything (photo, regions, materials, scale, rates, designs) in one `.reno` file that can be opened later.

## Code layout

```
app.py               Streamlit UI
core/quality.py      resolution / blur / brightness checks
core/canvas.py       photo viewer: zoom, magnifier, click/drag events (st.components.v2)
core/segmentation.py SegFormer + CLIPSeg + roof-edge rule -> all facade parts
core/regions.py      masks, polygons, overlapping regions
core/render.py       draws the materials on the photo
core/estimate.py     area -> quantity -> cost
core/report.py       PDF
core/project.py      save / open .reno files
data/materials.csv   16 materials: rates, coverage, wastage, where each suits
core/styles.py       ready-made design styles
```

I didn't use Stable Diffusion or similar for the redesign. Those models redraw the whole image and often move windows and edges, which would also break the measurements. Instead each texture is drawn only inside its region, at real-world size, and the photo's brightness is multiplied back in so shadows stay.

## How the estimate works

- **Scale:** `ft per pixel = real length / pixel distance`, from the door (7 ft by default). If no reference is marked, the photo is assumed to be 40 ft wide.
- **Area:** `pixels × (ft per pixel)²`. Railings use length instead: region width × ft per pixel. Windows and doors are cut out of the walls.
- **Quantity:** `ceil(area × (1 + wastage) × coats / coverage)`
- **Cost:** material = qty × rate, labour = area × labour rate (labour isn't charged on wastage).

Example: 500 sqft paint, 2 coats, 50 sqft/L, 5% wastage → 21 L → ₹7,980 material + ₹9,000 labour.

Rates are rough Indian market figures in `data/materials.csv` and can be changed in the app.

## Limitations

- One photo = one scale. Surfaces further back or at an angle come out wrong; there's no perspective correction.
- Only the front is measured, not the sides or back.
- Door size is assumed, so expect roughly ±7% on lengths and ±14% on areas.
- ADE20K has no balcony or parapet class, so those are drawn by hand.
- Textures are generated in code and don't follow perspective.
- No scaffolding, primer, repair or transport costs. The estimate is advisory only.

Things I'd add next: front + side photos, perspective correction per wall, SAM 2 click-to-segment, city-wise rates, user accounts with a database.
