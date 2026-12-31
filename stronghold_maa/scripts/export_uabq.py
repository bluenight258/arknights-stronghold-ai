"""Create weight-free FP32 graphs for the bundled 0.6 policy (build tool only)."""
import argparse
from base64 import b64encode
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


class Graph:
    def __init__(self, weights):
        self.sd = weights
        self.nodes, self.init, self.slots = [], [], []

    def constant(self, val, dtype=np.float32):
        name = f"c{len(self.init)}"
        self.init.append(numpy_helper.from_array(np.asarray(val, dtype=dtype), name))
        return name

    def tensor(self, key, part=None):
        # Only shape metadata leaves this step. Never put a trained value in the graph.
        shape = list(self.sd[key].shape)
        dims = shape.copy()
        if part is not None:
            if dims[0] % 3:
                raise ValueError(f"Cannot split QKV tensor: {key}")
            dims[0] //= 3
        # Unique placeholders prevent matching shared biases or repeated weights.
        marker = hashlib.shake_256(f"{key}:{part}".encode()).digest(math.prod(dims) * 4)
        name = self.constant(np.frombuffer(marker, dtype="<f4").reshape(dims[::-1]))
        self.slots.append((marker, key, shape, part))
        return name

    def op(self, kind, *args, **opts):
        result = f"v{len(self.nodes)}"
        self.nodes.append(helper.make_node(kind, args, [result], **opts))
        return result

    def linear(self, x, name, part=None):
        sep = '.' if part is None else '_'
        w, b = (self.tensor(name + sep + field, part) for field in ('weight', 'bias'))
        return self.op('Add', self.op('MatMul', x, w), b)

    def norm(self, x, name):
        op = self.op
        diff = op('Sub', x, op('ReduceMean', x, axes=[-1], keepdims=1))
        var = op('ReduceMean', op('Mul', diff, diff), axes=[-1], keepdims=1)
        std = op('Sqrt', op('Add', var, self.constant(1e-5)))
        return op('Add', op('Mul', op('Div', diff, std), self.tensor(name+'.weight')), self.tensor(name+'.bias'))

    def gelu(self, x):
        op = self.op
        erf = op('Erf', op('Mul', x, self.constant(2**-0.5)))
        return op('Mul', op('Mul', x, self.constant(.5)), op('Add', erf, self.constant(1)))

    def encoder(self, name):
        x = 'x'
        op = self.op
        for i in range(4):
            p = f'backbone.layers.{i}.'
            xn = self.norm(x, p+'norm1')
            q, k, v = [
                op('Transpose', op('Reshape', self.linear(xn, p+'self_attn.in_proj', part),
                                    self.constant([0,0,6,32], np.int64)),
                   perm=[0,2,3,1] if part==1 else [0,2,1,3])
                for part in range(3)]
            scores = op('Mul', op('MatMul', q, k), self.constant(32**-.5))
            attn = op('Softmax', op('Add', scores, 'bias'), axis=-1)
            h = op('Transpose', op('MatMul', attn, v), perm=[0,2,1,3])
            h = op('Reshape', h, self.constant([0,0,192], np.int64))
            x = op('Add', x, self.linear(h, p+'self_attn.out_proj'))
            ff = self.gelu(self.linear(self.norm(x, p+'norm2'), p+'linear1'))
            x = op('Add', x, self.linear(ff, p+'linear2'))
        b,t = 'B','T'
        size = [b,t,192]
        bias = [b,6,t,t] if name=='econ' else [b,1,1,t]
        return dict(x=size,bias=bias), self.norm(x,'norm'), size

    def head(self):
        b,p,t = 'B','P','T'
        inputs = dict(pu=[b,p,1,128], tv=[b,1,t,128], geo=[b,p,t,18],
                      adj=[b,1,t,128], gc=[b,1,1,128], dd=[1,1,t,128])
        z = self.op('Add', 'pu', 'tv')
        gg = self.linear('geo','geo_proj')
        for val in [gg,'dd','adj','gc']:
            z = self.op('Add', z, val)
        z = self.gelu(self.norm(z,'ph_ln'))
        z = self.gelu(self.linear(z,'ph2'))
        return inputs, self.linear(z,'ph4'), [b,p,t,1]

    def save(self, name, dest):
        inputs, y, shape = self.head() if name=='head' else self.encoder(name)
        def info(k, dims):
            return helper.make_tensor_value_info(k, TensorProto.FLOAT, dims)
        graph = helper.make_graph(self.nodes, name, [info(k, s) for k,s in inputs.items()], [info(y,shape)], self.init)
        model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid('',13)])
        blob = model.SerializeToString()
        start, chunks, check = 0, [], bytearray()
        def encode(value):
            return b64encode(value).decode("ascii")

        for marker, key, shape, part in self.slots:
            end = blob.index(marker, start)
            chunks.append([encode(blob[start:end]),key,shape,part])
            check.extend(blob[start:end])
            check.extend(bytes(len(marker)))
            start = end+len(marker)
        check.extend(blob[start:])
        onnx.checker.check_model(bytes(check), full_check=True)
        doc = json.dumps(dict(chunks=chunks,tail=encode(blob[start:])), separators=(',',':')).encode('ascii')
        (dest/(name+'.json')).write_bytes(doc)
        print(name,len(doc),hashlib.sha256(doc).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Verified uabq_gf_split model directory")
    parser.add_argument("dest", type=Path, help="Output directory for the three templates")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    for kind in ("econ", "place", "head"):
        source = "econ" if kind == "econ" else "place"
        with np.load(args.source / f"uabq_gf_{source}.npz", allow_pickle=False) as data:
            Graph(data).save(kind, args.dest)
