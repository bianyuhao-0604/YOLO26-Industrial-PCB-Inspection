"""Static contract for the historical Patch640 ONNX artifact."""

from pathlib import Path


def check_contract(path: Path, *, check_graph: bool = True) -> None:
    """Check static input and output names, types, and dimensions."""
    import onnx
    from onnx import TensorProto

    model = onnx.load(str(path), load_external_data=False)
    if check_graph:
        onnx.checker.check_model(model)

    def signature(values):
        return [
            (
                value.name,
                value.type.tensor_type.elem_type,
                tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim),
            )
            for value in values
        ]

    inputs = signature(model.graph.input)
    outputs = signature(model.graph.output)
    if inputs != [("images", TensorProto.FLOAT, (1, 3, 640, 640))]:
        raise ValueError(f"Unexpected ONNX inputs: {inputs}")
    if outputs != [("output0", TensorProto.UINT8, (1, 640, 640))]:
        raise ValueError(f"Unexpected ONNX outputs: {outputs}")
