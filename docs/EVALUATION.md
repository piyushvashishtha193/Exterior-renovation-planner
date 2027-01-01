# Evaluation

How well the automatic marking works on photos it was not built on. Measured on 1 January 2027. Raw results are in `eval/results/`; the commands are at the end.

## What was tested

| Name | What it is | Size | Where it runs |
|---|---|---|---|
| **app** | Our model and CLIPSeg say where the parts are, SAM 2 draws the outlines | 772 MB | Own computer |
| **before** | The same without our model, as the app was before | 759 MB | Own computer |
| **demo** | Our model alone, as an ONNX file, outlines from OpenCV | 12 MB | Hosted demo, no PyTorch |

Our model is a small network (3.1 million weights, MobileNetV3 encoder with a U-Net style decoder) trained in PyTorch for this app. The code is in `train/`.

## The photos

| Dataset | Photos | Used for |
|---|---|---|
| [CMP Facade](https://cmp.felk.cvut.cz/~tylecr1/facade/) | 486 | Training |
| | 60 | Choosing the best moment of a training run |
| | 60 | Final test of our model, used once |
| [LabelMeFacade](https://github.com/cvjena/labelmefacade), its training part | 80 + 20 | Training our third version, and checking it |
| LabelMeFacade, its test part | 100, picked at random | Comparing versions |
| | **745** | **Final test of the marking, used once** |

CMP has straightened photos of whole buildings with every window labelled. LabelMeFacade has ordinary street photos, with trees and cars in front and the camera at an angle. That is closer to what people take, but its labels are incomplete (see below).

## What the numbers mean

| Number | Meaning |
|---|---|
| IoU | Area where result and label agree, divided by the area where either of them says so. 1 is perfect, 0.5 is roughly "right place, rough shape" |
| Windows / doors found | Share of the labelled window or door area that was marked as such |
| Plants, sky, cars taken for house | Share of their area that was wrongly marked as part of the house |
| (range) | The photos are drawn again at random 500 to 1000 times; 95% of the results fall in this range |

## Result on 745 street photos

| | before | app | demo |
|---|---|---|---|
| House outline, IoU | 0.75 (0.74 to 0.77) | 0.81 (0.80 to 0.82) | 0.89 (0.88 to 0.90) |
| Windows found | 45% (42 to 47) | 74% (71 to 76) | 65% (61 to 68) |
| Window IoU | 0.31 (0.29 to 0.33) | 0.29 (0.27 to 0.31) | 0.22 (0.20 to 0.24) |
| Doors found | 37% (30 to 44) | 43% (37 to 50) | 47% (41 to 53) |
| Door IoU | 0.16 (0.13 to 0.20) | 0.16 (0.14 to 0.19) | 0.12 (0.10 to 0.14) |
| Doors marked as window | 4% (2 to 6) | 12% (9 to 15) | 18% (14 to 23) |
| Plants taken for house | 11% (8 to 14) | 11% (9 to 14) | 16% (13 to 19) |
| Sky taken for house | 2% (1 to 3) | 3% (2 to 5) | 3% (2 to 5) |
| Cars taken for house | 2% (1 to 3) | 3% (2 to 4) | 5% (4 to 7) |

What got better with our model (before and app, ranges don't overlap): many more windows are found, 74% instead of 45%, and the outline of the house is closer.

What didn't: doors are about the same within the ranges, and window IoU is no higher. **Doors are marked as windows more often**, 12% instead of 4%.

Our model alone draws the best house outline of the three, probably because it learned that from 80 photos of the same collection. Its windows and doors are rougher, and it takes more plants and cars for house than the full app.

**Time per photo** on a laptop processor (8 threads, 5 photos, models already loaded): before 8 s, app 9 s, demo 1 s. The 745 photos of "app" and "before" ran on a GTX 1650.

**Why the IoU of windows looks so low.** In LabelMeFacade volunteers outlined some windows and left many out: one building in it has about 30 windows, two of them labelled. Marking the other 28 counts as 28 mistakes. To see how many of these "mistakes" are real, 60 windows that the app had marked and the dataset had not were cut out at random and looked at (by an AI, not by a person; on the 100 comparison photos):

- **47 are windows**, or a row of windows marked as one
- 4 can't be told
- 9 are wrong: signs, carved stone panels, the windows of a van and a bus

So "windows found" is the fairer number here, and CMP, where everything is labelled, the fairer test of precision.

## Our model on 60 facade photos it never saw

| Class | IoU | Range |
|---|---|---|
| Wall | 0.774 | 0.75 to 0.80 |
| Window | 0.749 | 0.72 to 0.77 |
| Background | 0.731 | 0.67 to 0.78 |
| Balcony | 0.563 | 0.44 to 0.66 |
| Door | 0.544 | 0.46 to 0.63 |
| Pillar | 0.257 | 0.19 to 0.32 |
| **Mean** | **0.603** | 0.57 to 0.63 |

12 classes were merged into 6, so this can't be compared with published results on CMP. Pillars are weak: 42% of their area is taken for wall.

## What was learned on the way

Measured on the 100 LabelMeFacade training photos, before any of them was used for training (first two rows), and on the 100 comparison photos (last two):

| Version | CMP check photos, mean IoU | House outline on street photos | Plants taken for house | Windows found |
|---|---|---|---|---|
| 1. CMP as it comes | **0.63** | 0.55 | 46% | 63% |
| 2. Labels corrected, other skies and ground | 0.62 | 0.62 | **8%** | 67% |
| 2, on the comparison photos | | 0.62 | 9% | 71% |
| 3. 80 street photos added | 0.63 | **0.87** | 9% | **85%** |

- **The labels taught a mistake.** Where a tree hides a window, CMP still says "window", so version 1 marked trees as windows. CLIPSeg found the trees and cars, and the labels were corrected (`train/occluders.py`). On CMP itself the score went slightly *down*; only the other dataset showed that the model had become much better.
- **80 ordinary photos helped more than anything else.** They show grass, roads and cars, which CMP never does. Their incomplete labels needed a loss of their own: "building" only means "not background", so the model isn't punished for seeing a window there (`train/train.py`).
- **A leak was caught.** When LabelMeFacade was added, the code first picked up all its photos for training, test photos included. Training now stops if a test photo is in the training data.

## How far to trust this

- No Indian houses were measured; the one Indian example is an AI-generated picture. The places named in the file names of the street photos are in Spain, Paris and Boston.
- The 80 street photos our model learned from belong to the same collection as the 745. No photo is in both, but some may show the same streets, so the results on another collection could be lower.
- Gates, railings, roofs, balcony slabs and parapets are not labelled in LabelMeFacade, so nothing here says how well they are found.
- The rules that combine the models were adjusted while looking at the 100 comparison photos and the two sample houses. The 745 photos played no part in it.
- Measured is how much area is marked correctly, not how long a person needs to correct the result, which matters more in use.
- It says nothing about the cost estimate. That needs houses measured with a tape.

## Run it again

```bash
# LabelMeFacade: 105 MB, for non-commercial and research use only
git clone https://github.com/cvjena/labelmefacade data/labelmefacade
pip install -r requirements.txt -r requirements-ai.txt
python eval/labelmefacade.py --data data/labelmefacade --what app --split dev      # or: before, demo; --split test takes long

# our model: get the CMP photos (57 MB) from cmp.felk.cvut.cz/~tylecr1/facade, install train/requirements.txt
python train/occluders.py --data path/to/photos
python train/train.py --data path/to/photos --out run                              # about 30 minutes on a GTX 1650
python train/evaluate.py --data path/to/photos --weights run/best.pt
python train/export.py --weights run/best.pt --out models/facade.onnx
```
