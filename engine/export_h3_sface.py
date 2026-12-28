"""Convert the pinned OpenCV SFace model to a frozen differentiable RGB encoder."""

import argparse
import hashlib
from pathlib import Path

import torch
from torch import nn


def build(path):
    import onnx

    raw = path.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
    ):
        raise ValueError("expected OpenCV SFace 2021dec")
    graph = onnx.load_from_string(raw).graph
    params = {
        a.name: torch.tensor(onnx.numpy_helper.to_array(a)) for a in graph.initializer
    }
    layers = []
    for node in graph.node:
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        args = [params[i] for i in node.input[1:]]
        op = node.op_type
        if op == "Sub":
            bias = args[0]
        elif op == "Mul":
            scale = args[0]
        elif op == "Conv":
            w = args[0]
            layer = nn.Conv2d(
                w.size(1) * attrs["group"],
                w.size(0),
                w.shape[-2:],
                stride=attrs["strides"],
                padding=attrs["pads"][:2],
                groups=attrs["group"],
                bias=False,
            )
            layer.weight.data.copy_(w)
            layers.append(layer)
        elif op == "BatchNormalization":
            layer = (
                nn.BatchNorm1d if isinstance(layers[-1], nn.Linear) else nn.BatchNorm2d
            )(args[0].numel(), eps=attrs["epsilon"])
            for t, a in zip(
                [layer.weight, layer.bias, layer.running_mean, layer.running_var],
                args,
                strict=True,
            ):
                t.data.copy_(a)
            layers.append(layer)
        elif op == "PRelu":
            layer = nn.PReLU(args[0].numel())
            layer.weight.data.copy_(args[0].flatten())
            layers.append(layer)
        elif op == "Flatten":
            layers.append(nn.Flatten())
        elif op == "Gemm":
            w, b = args
            layer = nn.Linear(w.size(1), w.size(0))
            layer.weight.data.copy_(w)
            layer.bias.data.copy_(b)
            layers.append(layer)
        elif op != "Dropout":
            raise ValueError(op)

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(*layers)
            self.register_buffer("scale", scale.reshape(()))
            self.register_buffer("bias", bias.reshape(()))

        def forward(self, x):
            return nn.functional.normalize(
                self.net((x * 255 - self.bias) * self.scale), dim=1
            )

    return Encoder().eval().requires_grad_(False)


if __name__ == "__main__":
    import cv2
    import numpy as np

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    model = build(a.source)
    example = torch.randint(
        0, 256, (2, 3, 112, 112), generator=torch.Generator().manual_seed(41)
    )
    encoder = cv2.FaceRecognizerSF.create(str(a.source), "")
    reference = torch.tensor(
        np.stack(
            [
                encoder.feature(
                    x.permute(1, 2, 0).numpy()[:, :, ::-1].copy().astype(np.uint8)
                )
                .flatten()
                .copy()
                for x in example
            ]
        )
    )
    traced = torch.jit.trace(model, example.float() / 255)
    image = (example.float() / 255).requires_grad_()
    pred = traced(image)
    similarity = nn.functional.cosine_similarity(pred, reference)
    print("cosine", similarity.detach().tolist())
    grad = torch.autograd.grad(pred[:, 0].sum(), image)[0]
    if (
        not (similarity > 0.9999).all()
        or not grad.isfinite().all()
        or not grad.abs().sum()
    ):
        raise ValueError("SFace parity or gradient check failed")
    traced.save(str(a.output))
