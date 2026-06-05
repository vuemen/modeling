import json
import math
import os.path

from python.zrt.hardware import HardwareSpec
from python.zrt.ir import OpNode
from python.zrt.ir import TensorMeta, DType

# 硬件信息映射
HW_INFO_MAPPING: dict[str, dict[str, str]] = {
    "Ascend 910B": {
        "soc_version": "Ascend910B3",
        "cann_version": "7.0.0",
        "pta_version": "1.11.0",
        "predict_type": "task_duration",
        "tile_sim_hw_path": "core/config/arc_config/910B1/910B1.yaml",
    },
    "Ascend 910C": {
        "soc_version": "Ascend910C1",
        "cann_version": "8.0.RC2",
        "pta_version": "1.11.0",
        "predict_type": "task_duration",
        "tile_sim_hw_path": "core/config/arc_config/910B1/910B1.yaml",
    },
    "Ascend 910C SuperPod": {
        "soc_version": "Ascend910C1",
        "cann_version": "8.0.RC2",
        "pta_version": "1.11.0",
        "predict_type": "task_duration",
        "tile_sim_hw_path": "core/config/arc_config/910B1/910B1.yaml",
    },
    "NVIDIA A100 80G SXM": {
        "tile_sim_hw_path": "core/config/arc_config/H200/H200.yaml",
    },
    "NVIDIA B300": {
        "tile_sim_hw_path": "core/config/arc_config/H200/H200.yaml",
    },
    "NVIDIA GB300 NVL576": {
        "tile_sim_hw_path": "core/config/arc_config/H200/H200.yaml",
    },
    "NVIDIA H100 SXM": {
        "tile_sim_hw_path": "core/config/arc_config/H200/H200.yaml",
    },
    "NVIDIA H800": {
        "tile_sim_hw_path": "core/config/arc_config/H200/H200.yaml",
    }
}

# dtype 映射
DTYPE_TO_TORCH_STR: dict[DType, str] = {
    DType.FP32: "torch.float32",
    DType.FP16: "torch.float16",
    DType.BF16: "torch.bfloat16",
    DType.FP8_E4M3: "torch.float8_e4m3fn",
    DType.FP8_E5M2: "torch.float8_e5m2fn",
    DType.INT8: "torch.int8",
    DType.INT32: "torch.int32",
    DType.INT64: "torch.int64",
    DType.UINT8: "torch.uint8",
    DType.BOOL: "torch.bool",
    DType.INT4: "torch.int8_quant",  # cost model supported
    DType.UNKNOWN: "torch.bfloat16",
}

OP_TYPE_MAPPING: dict[str, str] = {
    "mm": "Matmul",
    "bmm": "BatchMatMul",
    "flash_attn": "FlashAttention",
    "sdpa": "FlashAttention",
    "floor_divide": "FloorDiv",
}


# 转换成 cost model tensor 格式
def convert_cost_model_tensor(tensor: "TensorMeta") -> dict:
    return {
        "dtype": DTYPE_TO_TORCH_STR.get(tensor.dtype, "torch.bfloat16"),
        "format": "",
        "name": "",
        "origin_dtype": DTYPE_TO_TORCH_STR.get(tensor.dtype, "torch.bfloat16"),
        "origin_format": "",
        "origin_shape": list(tensor.shape),
        "shape": list(tensor.shape),
        "size": int(math.prod(tensor.shape)),
    }


def convert_op_type(node: "OpNode") -> str:
    # 特殊算子通过映射，其余算子转大驼峰风格
    op_short = node.op_short
    if not op_short:
        op_short = node.op_type
    if op_short in OP_TYPE_MAPPING:
        return OP_TYPE_MAPPING[op_short]
    return "".join(word.title() for word in op_short.split("_"))


def get_primary_dtype(node: "OpNode") -> DType:
    if node.category != "compute" or not node.inputs:
        if node.outputs:
            return node.outputs[0].dtype
        return DType.BF16
    quant_act = node.annotations.get("quant_act")
    if quant_act and quant_act not in ("bf16", "fp16", "fp32"):
        normalized = "fp8_e4m3" if quant_act == "fp8" else quant_act
        try:
            return DType(normalized)
        except ValueError:
            pass
    return node.inputs[0].dtype


def calculate_hw_util(node: "OpNode", hw: "HardwareSpec", latency_us: "float") -> float:
    dtype = get_primary_dtype(node)
    flops = node.annotations.get("flops", 0)
    peak = hw.peak_flops(dtype)  # ops/s
    hw_util = 0.0
    if peak > 0 and latency_us > 0:
        actual_rate = flops / (latency_us * 1e-6)
        hw_util = min(1.0, actual_rate / peak)
    return hw_util


# 构建算子数据唯一的 key 值
def build_op_data_key(op_type: "str", inputs: "list", outputs: "list", attrs: "dict", block_dim: "int") -> str:
    data_to_serialize = [op_type, inputs, outputs, attrs, block_dim]
    return json.dumps(data_to_serialize, sort_keys=True)


# 构建 tilesim 输入
def build_tilesim_input(node: "OpNode", hw: "HardwareSpec", tilesim_home: str) -> dict:
    return {
        "op_name": convert_op_type(node),
        "input_shapes": [list(input_tensor.shape) for input_tensor in node.inputs],
        "output_shapes": [list(output_tensor.shape) for output_tensor in node.outputs],
        "input_precision": [DTYPE_TO_TORCH_STR.get(input_tensor.dtype, "torch.bfloat16").rsplit(".", 1)[-1].upper() for
                            input_tensor in node.inputs],
        "output_precision": [DTYPE_TO_TORCH_STR.get(output_tensor.dtype, "torch.bfloat16").rsplit(".", 1)[-1].upper()
                             for output_tensor in node.outputs],
        "backend_type": "theo",
        "accelerator": str(os.path.join(tilesim_home, HW_INFO_MAPPING.get(hw.name)["tile_sim_hw_path"])),
    }
