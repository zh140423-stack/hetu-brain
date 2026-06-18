"""
阴阳双系统推理引擎 (Yin-Yang Dual System Reasoning Engine)

基于周易阴阳哲学的核心推理架构。
阳系统：主动推理引擎 - 生成假设、探索可能性、主动分析
阴系统：反思推理引擎 - 评估验证、综合整合、批判反思
"""

from enum import Enum
from typing import Any, Callable, Optional
import time


class YangQuality(Enum):
    """阳的性能品质"""
    CREATIVE = "creative"       # 创造性 - 乾
    ACTIVE = "active"           # 主动性
    ANALYTICAL = "analytical"   # 分析性
    EXPANSIVE = "expansive"     # 扩张性
    ASSERTIVE = "assertive"     # 确定性


class YinQuality(Enum):
    """阴的性能品质"""
    RECEPTIVE = "receptive"     # 接受性 - 坤
    REFLECTIVE = "reflective"   # 反思性
    SYNTHETIC = "synthetic"     # 综合性
    CONTRACTIVE = "contractive" # 收敛性
    CRITICAL = "critical"       # 批判性


class YinYangState:
    """阴阳状态的动态表示"""
    
    def __init__(self, yang_ratio: float = 0.5, yin_ratio: float = 0.5):
        self.yang_ratio = yang_ratio
        self.yin_ratio = yin_ratio
        self.history: list[dict] = []
        self.cycle_count = 0
        
    @property
    def balance(self) -> float:
        """返回平衡度 (0=纯阴, 0.5=太和, 1=纯阳)"""
        return self.yang_ratio
    
    @property
    def is_harmony(self) -> bool:
        """是否处于阴阳平衡的太和状态"""
        return abs(self.yang_ratio - self.yin_ratio) < 0.1
    
    def transform(self, delta_yang: float, delta_yin: float, 
                  reason: str = "") -> "YinYangState":
        """动态阴阳转化"""
        self.yang_ratio = max(0.0, min(1.0, self.yang_ratio + delta_yang))
        self.yin_ratio = max(0.0, min(1.0, self.yin_ratio + delta_yin))
        self.cycle_count += 1
        self.history.append({
            "step": self.cycle_count,
            "yang": self.yang_ratio,
            "yin": self.yin_ratio,
            "reason": reason
        })
        return self
    
    def clone(self) -> "YinYangState":
        return YinYangState(self.yang_ratio, self.yin_ratio)


class YangEngine:
    """
    阳系统 - 主动推理引擎
    
    对应周易：乾卦 - 天行健，君子以自强不息
    功能：生成假设、提出问题、探索路径、主动分析
    """
    
    def __init__(self):
        self.quality_weights = {q: 1.0 for q in YangQuality}
        self.generation_count = 0
        
    def generate_hypothesis(self, context: dict, 
                            state: YinYangState) -> dict:
        """生成推理假设 (对应乾卦'自强不息')"""
        self.generation_count += 1
        
        strengths = [
            f"actively_exploring_{['possibilities','patterns','relations','causes','effects'][self.generation_count % 5]}",
            f"generating_{['new_connections','alternative_paths','creative_insights','novel_frameworks'][self.generation_count % 4]}",
            f"asserting_{['hypotheses','theses','proposals','directions'][self.generation_count % 4]}"
        ]
        
        insight_deep = min(1.0, 0.3 + 0.1 * self.generation_count)
        
        return {
            "engine": "yang",
            "strengths": strengths,
            "insight_depth": insight_deep,
            "active_quality": YangQuality.CREATIVE.value 
                if state.yang_ratio > 0.6 
                else YangQuality.ANALYTICAL.value,
            "generation_id": self.generation_count
        }
    
    def refine(self, hypothesis: dict, feedback: dict) -> dict:
        """根据阴系统的反馈精化假设"""
        hypothesis["refined"] = True
        hypothesis["confidence"] = min(1.0, 
            hypothesis.get("insight_depth", 0.5) * 1.1)
        return hypothesis
    
    def get_metrics(self) -> dict:
        return {
            "generations": self.generation_count,
            "active_quality": max(self.quality_weights, 
                key=self.quality_weights.get).value
        }


class YinEngine:
    """
    阴系统 - 反思推理引擎
    
    对应周易：坤卦 - 地势坤，君子以厚德载物
    功能：评估校验、综合整合、批判反思、深度理解
    """
    
    def __init__(self):
        self.quality_weights = {q: 1.0 for q in YinQuality}
        self.evaluation_count = 0
        
    def evaluate_hypothesis(self, hypothesis: dict, 
                            context: dict) -> dict:
        """评估推理假设 (对应坤卦'厚德载物')"""
        self.evaluation_count += 1
        
        assessment = {
            "engine": "yin",
            "evaluation_id": self.evaluation_count,
            "active_quality": YinQuality.REFLECTIVE.value
        }
        
        depths = {YinQuality.REFLECTIVE: 0.7, YinQuality.SYNTHETIC: 0.6,
                  YinQuality.CRITICAL: 0.65, YinQuality.RECEPTIVE: 0.5}
        
        # 综合分析
        synthesis = {
            "completeness": min(1.0, 0.5 + 0.08 * self.evaluation_count),
            "coherence": hyp.get("insight_depth", 0.5) if isinstance(hyp := hypothesis, dict) else 0.5,
            "falsifiability": 0.6 + 0.05 * self.evaluation_count
        }
        
        assessment["synthesis"] = synthesis
        
        return assessment
    
    def synthesize(self, evaluations: list[dict]) -> dict:
        """综合多次评估结果"""
        avg_completeness = sum(
            e.get("synthesis", {}).get("completeness", 0) 
            for e in evaluations
        ) / max(len(evaluations), 1)
        
        return {
            "synthesis_count": len(evaluations),
            "avg_completeness": avg_completeness,
            "integrated_understanding": avg_completeness * 0.85
        }
    
    def get_metrics(self) -> dict:
        return {
            "evaluations": self.evaluation_count,
            "active_quality": max(self.quality_weights, 
                key=self.quality_weights.get).value
        }


class YinYangCycle:
    """
    阴阳辩证推理循环
    
    推理循环：阳生 → 阴评 → 阴阳转化 → 新阳生
    对应周易：一阴一阳之谓道
    """
    
    def __init__(self, max_cycles: int = 9):
        self.yang = YangEngine()
        self.yin = YinEngine()
        self.state = YinYangState()
        self.max_cycles = max_cycles
        self.cycle_log: list[dict] = []
        
    def run_iteration(self, context: dict, 
                      yang_quality: Optional[YangQuality] = None,
                      yin_quality: Optional[YinQuality] = None) -> dict:
        """
        执行一个完整的阴阳推理迭代
        """
        # 1. 阳生 - 生成假设
        hypothesis = self.yang.generate_hypothesis(context, self.state)
        self.state.transform(0.1, -0.05, "yang_active")
        
        # 2. 阴评 - 评估假设
        evaluation = self.yin.evaluate_hypothesis(hypothesis, context)
        self.state.transform(-0.05, 0.1, "yin_reflective")
        
        # 3. 太和 - 阴阳平衡态
        if self.state.is_harmony:
            refined = self.yang.refine(hypothesis, evaluation)
            synthesis = self.yin.synthesize([evaluation])
            self.state.transform(-0.03, -0.03, "harmony_achieved")
        else:
            refined = hypothesis
            synthesis = {}
        
        iteration_result = {
            "cycle": self.state.cycle_count,
            "state": {
                "yang": self.state.yang_ratio,
                "yin": self.state.yin_ratio,
                "balance": self.state.balance,
                "is_harmony": self.state.is_harmony
            },
            "hypothesis": refined,
            "evaluation": evaluation,
            "synthesis": synthesis
        }
        
        self.cycle_log.append(iteration_result)
        return iteration_result
    
    def run(self, context: dict) -> list[dict]:
        """运行完整的多周期阴阳辩证推理"""
        results = []
        for _ in range(self.max_cycles):
            result = self.run_iteration(context)
            results.append(result)
        return results
    
    def get_dialectical_synthesis(self) -> dict:
        """获取整个辩证推理的综合结论"""
        if not self.cycle_log:
            return {"conclusion": "no_reasoning_performed"}
        
        final = self.cycle_log[-1]
        synthesis = final.get("synthesis", {})
        
        return {
            "method": "yin_yang_dialectics",
            "total_cycles": len(self.cycle_log),
            "final_balance": final["state"]["balance"],
            "harmony_achieved": any(
                c["state"]["is_harmony"] for c in self.cycle_log
            ),
            "synthesis_quality": synthesis.get("integrated_understanding", 0),
            "cycle_trace": self.cycle_log
        }
    
    def get_metrics(self) -> dict:
        return {
            "yang": self.yang.get_metrics(),
            "yin": self.yin.get_metrics(),
            "total_iterations": self.state.cycle_count
        }


# 全局实例
default_cycle = YinYangCycle()
