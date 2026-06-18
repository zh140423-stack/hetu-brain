"""
八卦推理模式系统 (Bagua Reasoning Modes)

八卦是周易的八种基本状态/力量，作为八种核心推理模式：
乾(天) - 创造推理   兑(泽) - 愉悦推理
离(火) - 明辨推理   震(雷) - 行动推理
巽(风) - 渗透推理   坎(水) - 深度推理
艮(山) - 止定推理   坤(地) - 承载推理

先天八卦次序：乾兑离震 巽坎艮坤
"""

from enum import Enum
from typing import Any, Optional


class Bagua(Enum):
    """八卦枚举"""
    QIAN = ("乾", "天", "健", "创造", "☰", 0, "creative_reasoning")
    DUI = ("兑", "泽", "悦", "交流", "☱", 1, "communicative_reasoning")
    LI = ("离", "火", "丽", "明辨", "☲", 2, "discernment_reasoning")
    ZHEN = ("震", "雷", "动", "行动", "☳", 3, "action_reasoning")
    XUN = ("巽", "风", "入", "渗透", "☴", 4, "penetrative_reasoning")
    KAN = ("坎", "水", "陷", "深度", "☵", 5, "deep_reasoning")
    GEN = ("艮", "山", "止", "止定", "☶", 6, "stillness_reasoning")
    KUN = ("坤", "地", "顺", "承载", "☷", 7, "receptive_reasoning")
    
    def __init__(self, chinese: str, element: str, quality: str,
                 mode: str, trigram: str, order: int,
                 reasoning_fn: str):
        self.chinese = chinese
        self.element = element
        self.quality = quality
        self.mode = mode
        self.trigram = trigram
        self.order = order
        self.reasoning_fn = reasoning_fn


# 八卦相生关系 (五行相生映射)
BAGUA_GENERATING = {
    Bagua.QIAN: Bagua.DUI,    # 金生水 / 天→泽
    Bagua.DUI: Bagua.LI,      # 泽生火 
    Bagua.LI: Bagua.KUN,      # 火生土
    Bagua.KUN: Bagua.DUI,     # 土生金
    Bagua.ZHEN: Bagua.LI,     # 木生火 / 雷→火
    Bagua.XUN: Bagua.ZHEN,    # 风生雷
    Bagua.KAN: Bagua.ZHEN,    # 水生木
    Bagua.GEN: Bagua.KAN,     # 山生水
}

# 八卦相克关系
BAGUA_CONTROLLING = {
    Bagua.QIAN: Bagua.ZHEN,   # 金克木
    Bagua.DUI: Bagua.LI,      # 
    Bagua.LI: Bagua.QIAN,     # 火克金
    Bagua.ZHEN: Bagua.KUN,    # 木克土
    Bagua.XUN: Bagua.GEN,     # 风克山
    Bagua.KAN: Bagua.LI,      # 水克火
    Bagua.GEN: Bagua.KAN,     # 
    Bagua.KUN: Bagua.KAN,     # 土克水
}


class BaguaReasoningModes:
    """
    八卦推理模式注册中心
    将推理上下文映射到最适合的八卦推理模式
    """
    
    def __init__(self):
        self.mode_profiles = {
            Bagua.QIAN: {
                "best_for": ["strategy", "leadership", "creation", "vision", "initiation"],
                "weight": 1.0,
                "description": "天行健：创造性推理 - 战略远见、开创新局"
            },
            Bagua.DUI: {
                "best_for": ["communication", "collaboration", "negotiation", "teaching"],
                "weight": 1.0,
                "description": "丽泽悦：交流推理 - 沟通协作、表达分享"
            },
            Bagua.LI: {
                "best_for": ["analysis", "clarity", "discrimination", "truth", "logic"],
                "weight": 1.0,
                "description": "明两作：明辨推理 - 分析辨别、寻求真相"
            },
            Bagua.ZHEN: {
                "best_for": ["action", "change", "crisis", "breakthrough", "emergency"],
                "weight": 1.0,
                "description": "洊雷震：行动推理 - 果断决策、危机处理"
            },
            Bagua.XUN: {
                "best_for": ["influence", "adaptation", "subtlety", "strategy", "growth"],
                "weight": 1.0,
                "description": "随风巽：渗透推理 - 柔性影响、渐进适应"
            },
            Bagua.KAN: {
                "best_for": ["risk", "depth", "research", "exploration", "psychology"],
                "weight": 1.0,
                "description": "习坎：深度推理 - 风险评估、深层探索"
            },
            Bagua.GEN: {
                "best_for": ["reflection", "meditation", "planning", "stability", "focus"],
                "weight": 1.0,
                "description": "兼山艮：止定推理 - 反思静观、专注定力"
            },
            Bagua.KUN: {
                "best_for": ["support", "nurturing", "implementation", "sustainability"],
                "weight": 1.0,
                "description": "地势坤：承载推理 - 包容承载、踏实执行"
            }
        }
    
    def select_mode(self, context: dict) -> Bagua:
        """
        根据上下文选择最合适的推理模式
        """
        context_tags = context.get("tags", []) + [context.get("domain", "")]
        context_tags = [t.lower() for t in context_tags if t]
        
        best_score = -1
        best_mode = Bagua.QIAN
        
        for bagua, profile in self.mode_profiles.items():
            score = 0
            for tag in context_tags:
                for keyword in profile["best_for"]:
                    if keyword in tag:
                        score += 1
            score *= profile["weight"]
            
            if score > best_score:
                best_score = score
                best_mode = bagua
        
        return best_mode
    
    def select_optimal_sequence(self, context: dict) -> list[Bagua]:
        """
        选择最优的八卦推理模式序列
        按照先天八卦次序调整，从最合适的模式开始
        """
        scored = []
        context_tags = [context.get("domain", "").lower()] + \
                       [t.lower() for t in context.get("tags", [])]
        
        for bagua, profile in self.mode_profiles.items():
            score = sum(1 for t in context_tags 
                       for kw in profile["best_for"] 
                       if kw in t)
            score *= profile["weight"]
            if score == 0:
                score = 0.1  # 保底值
            scored.append((score, bagua))
        
        scored.sort(key=lambda x: -x[0])
        return [b for _, b in scored]
    
    def get_profile(self, bagua: Bagua) -> dict:
        return self.mode_profiles.get(bagua, {})


class BaguaReasoning:
    """
    八卦推理执行器
    在选定的八卦模式下执行推理
    """
    
    def __init__(self):
        self.modes = BaguaReasoningModes()
        self.current_mode: Optional[Bagua] = None
        self.reasoning_log: list[dict] = []
        
    def reason(self, context: dict, mode: Optional[Bagua] = None) -> dict:
        """
        在指定(或自动选择)的八卦模式下推理
        """
        if mode is None:
            mode = self.modes.select_mode(context)
        
        self.current_mode = mode
        profile = self.modes.get_profile(mode)
        
        reasoning_approach = self._execute_reasoning(mode, context)
        
        result = {
            "bagua": mode.chinese,
            "trigram": mode.trigram,
            "element": mode.element,
            "reasoning_mode": mode.mode,
            "quality": mode.quality,
            "reasoning_fn": mode.reasoning_fn,
            "profile": profile,
            "result": reasoning_approach
        }
        
        self.reasoning_log.append(result)
        return result
    
    def reason_sequence(self, context: dict, 
                        bagua_sequence: Optional[list[Bagua]] = None) -> list[dict]:
        """
        按八卦序列执行多模态推理
        """
        if bagua_sequence is None:
            bagua_sequence = self.modes.select_optimal_sequence(context)
        
        results = []
        for bagua in bagua_sequence:
            result = self.reason(context, bagua)
            results.append(result)
        return results
    
    def _execute_reasoning(self, mode: Bagua, context: dict) -> dict:
        """执行具体推理逻辑"""
        problem = context.get("problem", "")
        
        reasoning_approaches = {
            Bagua.QIAN: {
                "approach": "creative_synthesis",
                "strategy": "从整体愿景出发，构建创造性解决方案",
                "key_question": "这个问题的最高可能性是什么？",
                "output": "visionary_framework"
            },
            Bagua.DUI: {
                "approach": "dialogical_reasoning",
                "strategy": "通过对话和交流来厘清问题",
                "key_question": "不同视角如何看待这个问题？",
                "output": "shared_understanding"
            },
            Bagua.LI: {
                "approach": "analytical_discernment",
                "strategy": "细致分析，分辨真伪、主次",
                "key_question": "这个问题的本质是什么？",
                "output": "clear_analysis"
            },
            Bagua.ZHEN: {
                "approach": "decisive_action",
                "strategy": "快速评估形势，果断行动",
                "key_question": "现在最需要改变的是什么？",
                "output": "action_plan"
            },
            Bagua.XUN: {
                "approach": "penetrative_influence",
                "strategy": "从细微处入手，逐步渗透影响",
                "key_question": "如何以柔克刚地推进？",
                "output": "influence_strategy"
            },
            Bagua.KAN: {
                "approach": "deep_exploration",
                "strategy": "深入风险核心，探索隐藏维度",
                "key_question": "这个问题的深层风险/机会是什么？",
                "output": "deep_insight"
            },
            Bagua.GEN: {
                "approach": "reflective_stillness",
                "strategy": "静观其变，在不动中找到答案",
                "key_question": "如果什么都不做，情况会如何演变？",
                "output": "strategic_patience"
            },
            Bagua.KUN: {
                "approach": "receptive_implementation",
                "strategy": "顺应规律，扎实执行",
                "key_question": "如何将方案转化为可持续的行动？",
                "output": "implementation_roadmap"
            }
        }
        
        return reasoning_approaches.get(mode, {})
    
    def get_log(self) -> list[dict]:
        return self.reasoning_log


# 全局默认
default_bagua = BaguaReasoning()
default_bagua_modes = BaguaReasoningModes()
