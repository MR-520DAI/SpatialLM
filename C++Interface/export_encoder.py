"""Build dynamic FP32 Sonata subgraphs. Sparse neighbourhoods are packed by C++."""
import numpy as np
import onnx
from onnx import helper as h, numpy_helper, TensorProto


class Graph:
    def __init__(self, weights, prefix):
        self.weights = weights
        self.prefix = prefix
        self.nodes = []
        self.params = []

    def constant(self, value):
        name = f"w{len(self.params)}"
        self.params.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def op(self, op, *inputs, **attrs):
        name = f"v{len(self.nodes)}"
        self.nodes.append(h.make_node(op, inputs, [name], **attrs))
        return name

    def param(self, name):
        return np.asarray(self.weights[self.prefix + name], dtype=np.float32)

    def linear(self, x, key):
        weights = self.param(key + ".weight")
        return self.op("Gemm", x, self.constant(weights.reshape(len(weights), -1)),
                       self.constant(self.param(key + ".bias")), transB=1)

    def norm(self, x, key):
        return self.op("LayerNormalization", x, self.constant(self.param(key + ".weight")),
                       self.constant(self.param(key + ".bias")), epsilon=1e-5)

    def save(self, path, y, cin, cout):
        def value(name, c):
            return h.make_tensor_value_info(name, TensorProto.FLOAT, ["N", c])
        self.nodes.append(h.make_node("Identity", [y], ["y"]))
        graph = h.make_graph(self.nodes, path.stem, [value("x", cin)], [value("y", cout)], self.params)
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 20)], ir_version=10)
        onnx.checker.check_model(model)
        onnx.save(model, path)


def block(g, channels, heads):
    # Each row is the 3x3x3 neighbourhood of an occupied voxel in KRSC order.
    c = channels
    identity = g.op("Slice", "x", g.constant([13*c]), g.constant([14*c]), g.constant([1]))
    cpe = g.linear(g.linear("x", "cpe.0"), "cpe.1")
    x = g.op("Add", identity, g.norm(cpe, "cpe.2"))
    qkv = g.linear(g.norm(x, "norm1.0"), "attn.qkv")
    qkv = g.op("Reshape", qkv, g.constant([-1, 3, heads, c//heads]))
    qkv = g.op("Transpose", qkv, perm=[1, 2, 0, 3])
    q, k, v = [g.op("Gather", qkv, g.constant(np.int64(i))) for i in range(3)]
    q = g.op("Mul", q, g.constant(np.float32((c//heads)**-.5)))
    scores = g.op("MatMul", q, g.op("Transpose", k, perm=[0, 2, 1]))
    attention = g.op("MatMul", g.op("Softmax", scores, axis=-1), v)
    features = g.op("Reshape", g.op("Transpose", attention, perm=[1, 0, 2]), g.constant([-1, c]))
    x = g.op("Add", x, g.linear(features, "attn.proj"))
    hidden = g.op("Gelu", g.linear(g.norm(x, "norm2.0"), "mlp.0.fc1"))
    return g.op("Add", x, g.linear(hidden, "mlp.0.fc2"))


def export(out, cfg, weights):
    conf = cfg["point_config"]
    if (conf["enc_channels"] != [48, 96, 192, 384, 512] or conf["enc_depths"] != [3, 3, 3, 12, 3]
            or conf["stride"] != [2]*4 or conf["enc_patch_size"] != [1024]*5
            or conf["order"] != ["z", "z-trans", "hilbert", "hilbert-trans"] or conf["num_bins"] != 1280):
        raise ValueError("Unsupported Sonata configuration")
    g = Graph(weights, "point_backbone.embedding.stem.")
    g.save(out/"stem.onnx", g.op("Gelu", g.norm(g.linear("x", "linear"), "norm")), 6, 48)
    for s, c in enumerate(conf["enc_channels"]):
        prefix = f"point_backbone.enc.enc{s}."
        if s:
            g = Graph(weights, prefix+"down.")
            g.save(out/f"down{s}.onnx", g.linear("x", "proj"), conf["enc_channels"][s-1], c)
            g = Graph(weights, prefix+"down.")
            g.save(out/f"norm{s}.onnx", g.op("Gelu", g.norm("x", "norm.0")), c, c)
        for i in range(conf["enc_depths"][s]):
            g = Graph(weights, prefix+f"block{i}.")
            y = block(g, c, conf["enc_num_head"][s])
            g.save(out/f"block{s}_{i}.onnx", y, 27*c, c)
    g = Graph(weights, "")
    x = g.linear("x", "point_backbone.input_proj")
    y = g.linear(g.op("Gelu", g.linear(x, "point_proj.0")), "point_proj.2")
    g.save(out/"project.onnx", y, 575, cfg["hidden_size"])
