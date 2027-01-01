"""Turns the trained model into an ONNX file, which runs without PyTorch.

    python train/export.py --weights path/to/best.pt --out models/facade.onnx

PyTorch is needed to train but is far too big for the web demo. ONNX is a common file format for
trained models; onnxruntime, a 17 MB package, can run it. The two are compared here on the same
input, so a mistake in the conversion can't go unnoticed.
"""
import argparse
import os

import numpy as np
import onnxruntime
import torch

from model import FacadeNet


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--weights", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--size", type=int, default=512)
    a = a.parse_args()
    net = FacadeNet(pretrained=False).eval()
    net.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True))
    x = torch.randn(1, 3, a.size, a.size)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.onnx.export(net, (x,), a.out, input_names=["photo"], output_names=["scores"], opset_version=17, dynamo=False)

    run = onnxruntime.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        want = net(x).numpy()
    got = run.run(None, {"photo": x.numpy()})[0]
    same = (want.argmax(1) == got.argmax(1)).mean()
    print(f"{a.out}: {os.path.getsize(a.out) / 1e6:.1f} MB, largest difference {np.abs(want - got).max():.5f}, same class for {same:.2%} of pixels")
    assert same > 0.999, "the ONNX model doesn't give the same answers as the PyTorch one"


if __name__ == "__main__":
    main()
