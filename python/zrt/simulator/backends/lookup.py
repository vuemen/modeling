import logging
import threading

from python.zrt.hardware import HardwareSpec
from python.zrt.ir import OpNode
from python.zrt.simulator import OpSimulator, SimResult
from python.zrt.simulator.backends.utils import HW_INFO_MAPPING, convert_cost_model_tensor, convert_op_type, \
    build_op_data_key, \
    calculate_hw_util

_DEFAULT_BLOCK_DIM = 64

logger = logging.getLogger(__name__)

try:
    from cost_model.infer.performance_predict import PerformancePredict
    from sim_common.constant import STAGE_NUM_CACHE, OP_STATE_DYNAMIC, COMMON_STATUS_NO, InferDataFromEnum

    _COST_MODEL_AVAILABLE = True
except ImportError:
    PerformancePredict = None
    _COST_MODEL_AVAILABLE = False


class LookupSimulator(OpSimulator):
    name = "lookup"
    priority = 2

    def __init__(self):
        super().__init__()
        self.initialized = False
        self.lock = threading.Lock()
        self.caller = None
        self.op_data: dict[str, float] = {}

    def init_once(self, hw: "HardwareSpec"):
        # 双重锁检测，保证 cost model 调用器只被初始化一次
        if self.initialized:
            return
        with self.lock:
            if self.initialized:
                return
            try:
                if PerformancePredict is not None:
                    self.caller = PerformancePredict(HW_INFO_MAPPING.get(hw.name, {}))
                    self.initialized = True
            except Exception as e:
                self.caller = None
                logger.warning(f"init cost model caller failed: {e}.")

    def can_simulate(self, node: "OpNode", hw: "HardwareSpec") -> bool:
        # 不支持的场景：1、cost model 不可用；2、cost model 不支持的硬件型号；3、通信算子不支持
        if not _COST_MODEL_AVAILABLE or hw.name not in HW_INFO_MAPPING or node.category == "communication":
            return False

        # 初始化 cost model 调用器，必须知道硬件型号
        self.init_once(hw)

        return self.lookup_cost_model_db(node, hw)

    def simulate(self, node: "OpNode", hw: "HardwareSpec") -> SimResult:
        inputs = [convert_cost_model_tensor(input_tensor) for input_tensor in node.inputs]
        outputs = [convert_cost_model_tensor(output_tensor) for output_tensor in node.outputs]
        cost_model_type = convert_op_type(node)

        # 判断是否可以采用 lookup simulator 的时候，已经缓存了算子的时间，这里直接获取，不再第二次调用 cost model
        op_data_key = build_op_data_key(cost_model_type, inputs, outputs, node.attrs, _DEFAULT_BLOCK_DIM)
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
            confidence=0.9,
        )

    def lookup_cost_model_db(self, node: "OpNode", hw: "HardwareSpec") -> bool:
        """
        调用 cost model，查看结果是否来源 DB
            1、数据不来源于 DB，返回 False
            2、数据来源于 DB，返回 True，并缓存数据，在 @simulate 中直接获取，不再第二遍调用 cost model
        """
        if self.caller is None:
            logger.warning(
                f"call cost model for {node}(op_short={node.op_short}) failed, cost model caller is none, skip lookup.")
            return False

        try:
            inputs = [convert_cost_model_tensor(input_tensor) for input_tensor in node.inputs]
            outputs = [convert_cost_model_tensor(output_tensor) for output_tensor in node.outputs]
            attrs, block_dim = node.attrs, _DEFAULT_BLOCK_DIM

            input_param = (inputs, outputs, attrs, block_dim)

            # 张量某一维度为 0 是空张量，不会进行 npu 运算
            if self.caller.has_zero_dim(inputs) or self.caller.has_zero_dim(outputs):
                logger.debug(
                    f"call cost model for {node}(op_short={node.op_short}) failed, "
                    f"a dimension of the tensor is zero, skip lookup.")
                return False

            search_param = (STAGE_NUM_CACHE, OP_STATE_DYNAMIC, COMMON_STATUS_NO, None)

            for key, value in attrs.items():
                attrs[key] = self.caller.convert_attr_type(value)

            cost_model_op_type = convert_op_type(node)
            result_code, msg, predict_time, op_data_from, details = self.caller.model_manager.predict_single_op_perf(
                cost_model_op_type, input_param, search_param
            )

            # cost model 推理失败，有可能返回值不为零，也有可能 msg 不为空
            if result_code != 0 or msg:
                logger.debug(
                    f"call cost model for {node}(op_short={node.op_short}) failed, skip lookup,  "
                    f"result code: {result_code}, msg: {msg}, result: {predict_time}, op_type: {cost_model_op_type}.")
                return False

            if op_data_from not in [InferDataFromEnum.DATA_FROM_DB_BLOCK_DIM,
                                    InferDataFromEnum.DATA_FROM_DB_BLOCK_DIM.value,
                                    InferDataFromEnum.DATA_FROM_DB,
                                    InferDataFromEnum.DATA_FROM_DB.value]:
                # 使用其他非 DB 方式（如 xgboost 拟合）推理的数据，不采纳
                logger.debug(
                    f"call cost model for {node}(op_short={node.op_short}) failed, "
                    f"predict result is not from lookup database, "
                    f"data from {InferDataFromEnum(op_data_from).name}, skip lookup.")
                return False

            # 缓存数据，返回 True
            self.op_data[build_op_data_key(cost_model_op_type, inputs, outputs, attrs, block_dim)] = predict_time
            logger.info(
                f"call cost model for {node}(op_short={node.op_short}) success, "
                f"result code: {result_code}, msg: {msg}, result: {predict_time}, op_type: {cost_model_op_type}.")
            return True
        except Exception as e:
            logger.warning(
                f"call cost model for {node}(op_short={node.op_short}) failed, skip lookup, error message: {e}.")
            return False
