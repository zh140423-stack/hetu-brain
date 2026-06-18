"""
变易引擎 (Change Engine)

周易的核心是"变易"——万事万物都在变化之中。
这个引擎捕捉变化的三个原理：
1. 简易 (Simple) - 复杂现象背后的简单原理
2. 变易 (Changing) - 事物不断变化的动态本质
3. 不易 (Constant) - 变化中不变的规律
"""

from enum import Enum
from typing import Any, Optional
import time


class ChangePrinciple(Enum):
    """周易三易原理"""
    SIMPLE = "简易"
    CHANGING = "变易"
    CONSTANT = "不易"


class ChangeEngine:
    """
    变易引擎
    
    捕捉推理过程中的动态变化：
    - 状态变化检测
    - 趋势分析
    - 周期性模式识别
    - 突变检测
    """
    
    def __init__(self):
        self.state_history: list[dict] = []
        self.change_points: list[dict] = []
        self.iteration = 0
        
    def register_state(self, state: dict, tag: str = ""):
        """注册一个状态到历史记录"""
        self.iteration += 1
        entry = {
            "iteration": self.iteration,
            "timestamp": time.time(),
            "tag": tag,
            "state": state
        }
        self.state_history.append(entry)
        
        if len(self.state_history) >= 2:
            prev = self.state_history[-2]
            delta = self._compute_delta(prev["state"], state)
            if abs(delta) > 0.2:
                self.change_points.append({
                    "iteration": self.iteration,
                    "delta": delta,
                    "direction": "increasing" if delta > 0 else "decreasing"
                })
    
    def _compute_delta(self, prev: dict, curr: dict) -> float:
        """计算两个状态之间的变化量"""
        total_delta = 0.0
        count = 0
        for key in set(list(prev.keys()) + list(curr.keys())):
            if isinstance(prev.get(key), (int, float)) and \
               isinstance(curr.get(key), (int, float)):
                if prev[key] != 0:
                    total_delta += (curr[key] - prev[key]) / abs(prev[key])
                    count += 1
        return total_delta / max(count, 1)
    
    def detect_cycles(self) -> list[dict]:
        """检测推理过程中的循环模式"""
        if len(self.state_history) < 3:
            return []
        
        cycles = []
        values = [h["state"].get("value", 0) 
                 for h in self.state_history]
        
        for period in range(2, min(len(values) // 2 + 1, 8)):
            matches = 0
            for i in range(len(values) - period):
                if abs(values[i] - values[i + period]) < 0.1:
                    matches += 1
            if matches > len(values) * 0.5:
                cycles.append({
                    "period": period,
                    "confidence": matches / max(len(values) - period, 1)
                })
        
        return cycles
    
    def get_change_summary(self) -> dict:
        """获取变化总结"""
        return {
            "total_iterations": self.iteration,
            "total_states": len(self.state_history),
            "change_points": len(self.change_points),
            "change_rate": len(self.change_points) / max(self.iteration, 1),
            "cycles": self.detect_cycles(),
            "has_significant_change": len(self.change_points) > 0
        }
    
    def apply_simple(self, complex_state: dict) -> dict:
        """简易原理：从复杂状态中提取简单规律"""
        simple = {}
        for key, value in complex_state.items():
            if isinstance(value, (int, float)):
                simple[key] = round(value, 2)
            elif isinstance(value, dict):
                for k, v in value.items():
                    if isinstance(v, (int, float)):
                        simple[f"{key}.{k}"] = round(v, 2)
        return simple
    
    def apply_changing(self, state: dict, 
                       change_vector: dict[str, float]) -> dict:
        """变易原理：应用变化到当前状态"""
        new_state = dict(state)
        for key, delta in change_vector.items():
            if key in new_state and isinstance(new_state[key], (int, float)):
                new_state[key] = new_state[key] + delta
        self.register_state(new_state, "change_applied")
        return new_state
    
    def apply_constant(self, state: dict, 
                       invariant_keys: list[str]) -> dict:
        """不易原理：维持不变的核心要素"""
        constants = {}
        for key in invariant_keys:
            if key in state:
                constants[key] = state[key]
        return constants
    
    def get_metrics(self) -> dict:
        return {
            "states_tracked": len(self.state_history),
            "changes_detected": len(self.change_points),
            "current_iteration": self.iteration
        }


default_change = ChangeEngine()
