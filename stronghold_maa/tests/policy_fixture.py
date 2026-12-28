"""Construct tiny, dependency-free ONNX policy fixtures for CPU tests."""


def _varint(n):
    return bytes([n]) if n < 128 else bytes([(n & 127) | 128]) + _varint(n >> 7)


def _field(i, value):
    if isinstance(value, int):
        return _varint(i << 3) + _varint(value)
    if isinstance(value, str):
        value = value.encode()
    return _varint(i << 3 | 2) + _varint(len(value)) + value


def policy_bytes(obs=2119, actions=56, dtype=7, *, batch=1, columns=True):
    """ONNX opset 11. Scores = cast(mask), value = sum(state).

    Writing just the graph's protobuf fields keeps tests independent of the
    optional ONNX authoring package. Both inputs and outputs are reversed.
    """
    def tensor(name, kind, *dims):
        shape = b"".join(_field(1, _field(1, d)) for d in (batch, *dims))
        info = _field(1, kind) + _field(2, shape)
        return _field(1, name) + _field(2, _field(1, info))

    def node(op, source, dest, *attrs):
        return (_field(1, source) + _field(2, dest) + _field(4, op)
                + b"".join(_field(5, attr) for attr in attrs))

    def integer(name, value):
        return _field(1, name) + _field(3, value) + _field(20, 2)

    axes = _field(1, "axes") + _field(8, 1) + _field(20, 7)
    scores = node("Cast", "legal", "scores", integer("to", 1))
    critic = node("ReduceSum", "state", "critic", axes, integer("keepdims", int(columns)))
    graph = (_field(1, scores) + _field(1, critic) + _field(2, "test")
             + _field(11, tensor("legal", dtype, actions)) + _field(11, tensor("state", 1, obs))
             + _field(12, tensor("critic", 1, *((1,) if columns else ())))
             + _field(12, tensor("scores", 1, actions)))
    return _field(1, 7) + _field(7, graph) + _field(8, _field(2, 11))
