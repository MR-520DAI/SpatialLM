"""Compare the deployed Sonata convolution path against native CPU spconv."""
import argparse
import itertools
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import spconv.pytorch as spconv
import torch
from onnx import helper, TensorProto
from spconv.core import ConvAlgo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from convert import read_weights


def extract_conv(path, output, channels):
    # Keep the actual exported Gemm and its parameters, before the CPE linear layer.
    model = onnx.load(path)
    node = next(n for n in model.graph.node if n.op_type == "Gemm" and n.input[0] == "x")
    params = [w for w in model.graph.initializer if w.name in node.input[1:]]
    node.output[0] = "y"
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", channels])
    graph = helper.make_graph([node], "conv", [model.graph.input[0]], [y], params)
    model.graph.CopyFrom(graph)
    onnx.checker.check_model(model)
    onnx.save(model, output)


def fixture(rng):
    # Full 3x3x3 stencil, irregular sparse sites, grid limits and an isolated point.
    cube = list(itertools.product(range(3), repeat=3))
    sparse = np.argwhere(rng.random((15, 15, 15)) < 0.34) + 5
    sites = np.vstack([cube, sparse, [[1279, 1279, 1279], [1279, 1278, 1279], [600, 3, 1]]])
    return rng.permutation(sites).astype(np.int32)


def reference(weights, prefix, cells, features):
    c = features.shape[1]
    layer = spconv.SubMConv3d(c, c, 3, bias=True, algo=ConvAlgo.Native)
    layer.weight.copy_(torch.tensor(weights[prefix + ".weight"]))
    layer.bias.copy_(torch.tensor(weights[prefix + ".bias"]))
    indices = np.pad(cells, ((0, 0), (1, 0)))
    tensor = spconv.SparseConvTensor(torch.from_numpy(features), torch.from_numpy(indices),
                                    [1280, 1280, 1280], 1)
    result = layer(tensor)
    np.testing.assert_array_equal(result.indices.numpy(), indices)
    return result.features.numpy()


@torch.no_grad()
def verify(src):
    torch.set_num_threads(4)
    weights = read_weights(src)
    graphs = ROOT / "models" / src.name
    rng = np.random.default_rng(42)
    cells = fixture(rng)
    errors = []
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
        folder = Path(tmp)
        for stage, depth in enumerate([3, 3, 3, 12, 3]):
            for i in range(depth):
                prefix = f"point_backbone.enc.enc{stage}.block{i}.cpe.0"
                channels = weights[prefix + ".bias"].size
                features = rng.standard_normal((len(cells), channels), dtype=np.float32)
                expected = reference(weights, prefix, cells, features)
                graph = graphs / f"block{stage}_{i}.onnx"
                extract_conv(graph, folder / "conv.onnx", channels)
                with (folder / "input.bin").open("wb") as f:
                    f.write(struct.pack("<ii", *features.shape))
                    cells.tofile(f)
                    features.tofile(f)
                subprocess.run([ROOT / "bin/VerifyConv.exe", folder], check=True)
                actual = np.fromfile(folder / "output.bin", np.float32).reshape(expected.shape)
                if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                    raise ValueError(f"Nonfinite output at {prefix}")
                error = np.abs(actual - expected)
                errors.append(error.max())
                print(f"{graph.stem}  max_abs={error.max():.7g}  mean_abs={error.mean():.7g}", flush=True)
                np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
    print(f"PASS: {len(errors)} blocks, {len(cells)} sites each, max_abs={max(errors):.7g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path, help="Original SpatialLM 1.1 safetensors directory")
    verify(parser.parse_args().model.resolve())
