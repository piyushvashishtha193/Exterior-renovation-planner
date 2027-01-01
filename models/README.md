# facade.onnx

Gives every pixel of a photo one of six classes: background, wall, window, door, balcony, pillar. Trained for this project with the code in `train/`; results are in `docs/EVALUATION.md`.

- Input `photo`: 1 x 3 x 512 x 512, RGB, ImageNet mean and standard deviation. Output `scores`: 1 x 6 x 512 x 512.
- Started from torchvision's MobileNetV3 weights (ImageNet).
- Learned from 486 photos of the [CMP Facade Database](https://cmp.felk.cvut.cz/~tylecr1/facade/) (CC BY-SA; R. Tylecek and R. Sara, *Spatial Pattern Templates for Recognition of Objects with Regular Structure*, GCPR 2013) and 80 photos of [LabelMeFacade](https://github.com/cvjena/labelmefacade) (B. Froehlich, E. Rodner and J. Denzler, ICPR 2010).

**Non-commercial use only**, because LabelMeFacade allows its photos for non-commercial and research use only.
