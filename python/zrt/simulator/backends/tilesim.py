import json
import logging
from pathlib import Path

from python.zrt.hardware import HardwareSpec
from python.zrt.ir import OpNode
from python.zrt.simulator import OpSimulator, SimResult
from python.zrt.simulator.backends.utils import HW_INFO_MAPPING
from python.zrt.simulator.backends.utils import build_tilesim_input, calculate_hw_util

logger = logging.getLogger(__name__)

try:
    from tilesim.api.operator_api.op_latency_predict import op_latency_predict

    _TILE_SIM_AVAILABLE = True
except ImportError:
    _TILE_SIM_AVAILABLE = False


class TilesimSimulator(OpSimulator):
    name = "tilesim"
    priority = 1

    def __init__(self):
        super().__init__()
        self.op_data: dict[str, float] = {}

    def can_simulate(self, node: "OpNode", hw: "HardwareSpec") -> bool:
        # 不支持的场景：1、tilesim 不可用；2、不支持的硬件型号
        if not _TILE_SIM_AVAILABLE or hw.name not in HW_INFO_MAPPING:
            return False

        op_input_data = build_tilesim_input(
            node,
            hw,
            str(Path(__file__).resolve().parent.parent.parent.parent / "tilesim")
        )

        op_data_key = json.dumps(op_input_data, sort_keys=True)

        result = op_latency_predict(op_input_data)

        if isinstance(result, dict) and "error" in result:
            logger.debug(
                f"call tilesim for {node}(op_short={node.op_short}) failed, skip tilesim, "
                f"error message: {result['error']}, op_type: {op_input_data["op_name"]}.")
            return False

        # 缓存数据，@simulator 中直接获取，不再第二遍调用 tilesim
        latency_us = result["latency"]
        self.op_data[op_data_key] = latency_us
        logger.info(
            f"call tilesim for {node}(op_short={node.op_short}) success, "
            f"predict time: {latency_us}, op_type: {op_input_data["op_name"]}.")

        return True

    def simulate(self, node: "OpNode", hw: "HardwareSpec") -> SimResult:
        op_input_data = build_tilesim_input(
            node,
            hw,
            str(Path(__file__).resolve().parent.parent.parent.parent / "tilesim")
        )
        # 判断是否可以采用 tilesim 的时候，已经缓存了算子的时间，这里直接获取，不再第二次调用 tilesim
        op_data_key = json.dumps(op_input_data, sort_keys=True)
        latency_us = self.op_data[op_data_key]
        return SimResult(
            op_node_id=node.id,
            latency_us=latency_us,
            compute_us=node.annotations.get("compute_us", 0),
            memory_us=node.annotations.get("memory_us", 0),
            flops=node.annotations.get("flops", 0),
            read_bytes=node.annotations.get("read_bytes", 0),
            write_bytes=node.annotations.get("write_bytes", 0),
            arithmetic_intensity=node.annotations.get("arithmetic_intensity", 0),
            bound=node.annotations.get("bound", "memory"),
            hw_utilization=calculate_hw_util(node, hw, latency_us),
            backend=self.name,
            confidence=0.7,
        )
