"""Lossless storage of RMVPE's largest 3x3 convolutions for standalone RTX."""
from zipfile import ZipFile

import numpy as np

from .front_weights import ARCHIVES

# Frozen storage indices in the verified RMVPE archive, in execution order.
# Regular 3x3 kernels with at least 128*128 channel pairs. Exclude the two
# transposed upsamplers at 449 and 505 (different normalization axis).
_KERNELS = (161, *range(169, 212, 6), *range(219, 262, 6), *range(269, 444, 6),
            455, 461, *range(469, 500, 6), 511, 517, *range(525, 556, 6))


def _unfold(graph, tensors, params):
    """Replace constant folded kernels by FP16 storage and FP32 scaling."""
    from onnx import helper, numpy_helper, TensorProto

    if len(tensors) != len(params):
        raise ValueError("Unexpected RMVPE convolution count")
    nodes = []
    for tensor, (key, kernel, scale) in zip(tensors, params, strict=True):
        if not np.array_equal(numpy_helper.to_array(tensor), kernel * scale):
            raise ValueError("RMVPE kernel reconstruction changed weight values")
        graph.input.append(helper.make_tensor_value_info(key, TensorProto.FLOAT16, kernel.shape))
        graph.initializer.append(numpy_helper.from_array(scale, key + "_scale"))
        nodes.append(helper.make_node("Cast", [key], [key + "_float"], name=key + "_cast", to=TensorProto.FLOAT))
        nodes.append(helper.make_node("Mul", [key + "_float", key + "_scale"], [tensor.name], name=key + "_mul"))
    removed = {t.name for t in tensors}
    keep = [t for t in graph.initializer if t.name not in removed]
    del graph.initializer[:]
    graph.initializer.extend(keep)
    nodes.extend(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)


def resident(path, *, build):
    """Called only after front_graph.identity has verified the checkpoint."""
    weights, params = {}, []
    with ZipFile(path) as archive:
        def tensor(index):
            return np.frombuffer(archive.read(f"{ARCHIVES['f0'][1]}/data/{index}"), "<f2")

        for i, index in enumerate(_KERNELS):
            name = f"vc_rmvpe_{i}"
            gamma = tensor(index + 1)
            kernel = tensor(index).reshape(gamma.size, -1, 3, 3)
            weights[name] = kernel
            if build:
                variance = tensor(index + 4).astype(np.float32)
                scale = gamma.astype(np.float32) / np.sqrt(variance + 1e-5)
                params.append((name, kernel, scale.reshape(-1, 1, 1, 1)))
    if not build:
        return None, weights

    import onnx
    from .front_graph import build as build_graph

    model = build_graph("f0", path)
    graph = model.graph
    init = {t.name: t for t in graph.initializer}
    kernels = [init[n.input[1]] for n in graph.node if n.op_type == "Conv" and "/unet/" in n.name]
    large = [t for t in kernels if tuple(t.dims[2:]) == (3, 3) and t.dims[0] * t.dims[1] >= 128 * 128]
    _unfold(graph, large, params)
    onnx.checker.check_model(model)
    return model.SerializeToString(), weights
