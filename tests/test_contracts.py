"""Model-free checks for input handling, ONNX schema and experiment configs."""

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from PIL import Image

from pcb_inspection.experiment_config import load_experiment
from pcb_inspection.inference import read_bgr
from pcb_inspection.onnx_contract import check_contract


def test_preprocessing_channel_contract(tmp_path):
    path = tmp_path / "板 sample.png"
    original = np.array([[[11, 22, 33], [44, 55, 66]]], dtype=np.uint8)
    Image.fromarray(original).save(path)
    bgr = read_bgr(path)
    np.testing.assert_array_equal(bgr, original[..., ::-1])
    assert bgr.dtype == np.uint8 and bgr.flags.c_contiguous


@pytest.mark.parametrize("variant", ["valid", "input", "output", "dtype"])
def test_onnx_schema(tmp_path, variant):
    inputs = [
        helper.make_tensor_value_info(
            "images", TensorProto.FLOAT, [1, 3, 641 if variant == "input" else 640, 640]
        )
    ]
    dtype = TensorProto.INT64 if variant == "dtype" else TensorProto.UINT8
    name = "wrong" if variant == "output" else "output0"
    outputs = [helper.make_tensor_value_info(name, dtype, [1, 640, 640])]
    indices = helper.make_node("ArgMax", ["images"], ["indices"], axis=1, keepdims=0)
    cast = helper.make_node("Cast", ["indices"], [name], to=dtype)
    graph = helper.make_graph([indices, cast], "schema", inputs, outputs)
    path = tmp_path / "contract.onnx"
    onnx.save(helper.make_model(graph), path)
    if variant == "valid":
        check_contract(path)
    else:
        with pytest.raises(ValueError, match="Unexpected ONNX"):
            check_contract(path, check_graph=False)


def test_all_configs():
    items = sorted((Path(__file__).resolve().parents[1] / "configs/train").glob("*.yaml"))
    assert len(items) == 6
    for p in items:
        conf = load_experiment(p)
        assert isinstance(conf["train"]["imgsz"], int)


@pytest.mark.parametrize(
    "payload",
    [
        "broken:",
        "{}",
        '{"initial_weights":"a","dataset_yaml":"b","run_name":"c","train":{"epochs":1,"imgsz":640,"batch":2,"device":"cpu"}}',
    ],
)
def test_config_failures(tmp_path, payload):
    path = tmp_path / "bad.yaml"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        load_experiment(path)
