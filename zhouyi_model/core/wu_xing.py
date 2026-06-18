"""
五行闭环推理校验系统 (Wu Xing Cyclical Reasoning & Validation System)

五行：木、火、土、金、水
相生：木→火→土→金→水→木（生成循环）
相克：木→土→水→火→金→木（控制循环）
"""

from enum import Enum
from typing import Optional


class Element(Enum):
    """五行元素"""
    WOOD = ("木", 0, "生发", "spring", "东", "green", "仁")
    FIRE = ("火", 1, "炎上", "summer", "南", "red", "礼")
    EARTH = ("土", 2, "稼穑", "late_summer", "中", "yellow", "信")
    METAL = ("金", 3, "从革", "autumn", "西", "white", "义")
    WATER = ("水", 4, "润下", "winter", "北", "black", "智")
    
    def __init__(self, chinese: str, order: int, quality: str,
                 season: str, direction: str, color: str, virtue: str):
        self.chinese = chinese
        self.order = order
        self.quality = quality
        self.season = season
        self.direction = direction
        self.color = color
        self.virtue = virtue


# 相生循环
GENERATING_CYCLE = {
    Element.WOOD: Element.FIRE,
    Element.FIRE: Element.EARTH,
    Element.EARTH: Element.METAL,
    Element.METAL: Element.WATER,
    Element.WATER: Element.WOOD
}

# 相克循环
CONTROLLING_CYCLE = {
    Element.WOOD: Element.EARTH,
    Element.EARTH: Element.WATER,
    Element.WATER: Element.FIRE,
    Element.FIRE: Element.METAL,
    Element.METAL: Element.WOOD
}

# 反克（相乘）
OVERWHELMING = {
    Element.WOOD: Element.METAL,
    Element.FIRE: Element.WATER,
    Element.EARTH: Element.WOOD,
    Element.METAL: Element.FIRE,
    Element.WATER: Element.EARTH
}


class WuXingCycle:
    """
    五行循环推理校验系统
    
    用于校验推理过程的完整性、平衡性和正确性。
    相生保证推理的流畅通顺，相克保证推理的约束合理。
    """
    
    def __init__(self):
        self.element_scores = {e: 1.0 for e in Element}
        self.cycle_log: list[dict] = []
        
    def apply_generating(self) -> dict:
        """
        应用相生循环：(相邻元素推动)
        木→火→土→金→水→木
        返回各元素的增强值
        """
        enhancements = {}
        for source, target in GENERATING_CYCLE.items():
            transfer = self.element_scores[source] * 0.15
            self.element_scores[target] += transfer
            enhancements[f"{source.chinese}→{target.chinese}"] = transfer
        
        # 归一化
        self._normalize()
        return enhancements
    
    def apply_controlling(self) -> dict:
        """
        应用相克循环：(控制约束)
        木→土→水→火→金→木
        返回各元素的削弱值
        """
        constraints = {}
        for controller, controlled in CONTROLLING_CYCLE.items():
            reduction = self.element_scores[controller] * 0.1
            self.element_scores[controlled] -= reduction
            constraints[f"{controller.chinese}克{controlled.chinese}"] = reduction
        
        self._normalize()
        return constraints
    
    def _normalize(self):
        """归一化使各元素在 [0, 1] 范围"""
        for e in Element:
            self.element_scores[e] = max(0.0, min(1.0, self.element_scores[e]))
    
    def validate_reasoning(self, reasoning_state: dict) -> dict:
        """
        校验推理状态的五行平衡
        
        返回：
        - balance: 各元素得分
        - harmony_score: 综合和谐度
        - weakness: 最弱元素
        - excess: 最强元素
        - recommendations: 建议
        """
        # 计算五行值
        element_values = {}
        for e in Element:
            element_values[e.chinese] = self.element_scores[e]
        
        # 综合和谐度 (熵越小越和谐)
        total = sum(self.element_scores.values())
        avg = total / 5
        variance = sum((s - avg) ** 2 for s in self.element_scores.values()) / 5
        harmony = max(0, 1 - variance * 5)
        
        # 找出最弱和最强
        scores = list(self.element_scores.values())
        elements_list = list(Element)
        idx_weak = scores.index(min(scores))
        idx_strong = scores.index(max(scores))
        weakest = elements_list[idx_weak]
        strongest = elements_list[idx_strong]
        
        # 生成建议
        recommendations = []
        if harmony < 0.6:
            # 最弱元素的相生元素需要加强
            for source, target in GENERATING_CYCLE.items():
                if target == weakest:
                    recommendations.append(
                        f"增强{source.chinese}以生{weakest.chinese}"
                    )
            # 最强元素需要被克制
            for controller, controlled in CONTROLLING_CYCLE.items():
                if controlled == strongest:
                    recommendations.append(
                        f"增强{controller.chinese}以克{strongest.chinese}"
                    )
        
        result = {
            "element_values": element_values,
            "harmony_score": harmony,
            "weakest": weakest.chinese,
            "strongest": strongest.chinese,
            "recommendations": recommendations,
            "is_balanced": harmony >= 0.7
        }
        
        self.cycle_log.append(result)
        return result
    
    def full_cycle(self) -> dict:
        """
        执行完整的五行循环：
        先相生，再相克，最后校验平衡
        """
        generation = self.apply_generating()
        control = self.apply_controlling()
        validation = self.validate_reasoning({})
        
        return {
            "generation": generation,
            "control": control,
            "validation": validation
        }
    
    def set_element_score(self, element: Element, score: float):
        """手动设置元素值"""
        self.element_scores[element] = max(0.0, min(1.0, score))
    
    def get_metrics(self) -> dict:
        scores = {e.chinese: s for e, s in self.element_scores.items()}
        return {
            "elements": scores,
            "cycle_count": len(self.cycle_log)
        }


# 全局默认
default_wu_xing = WuXingCycle()
default_elements = Element
