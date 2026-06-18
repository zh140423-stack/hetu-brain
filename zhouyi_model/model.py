# -*- coding: utf-8 -*-
"""
周易推理模型 (Zhouyi Reasoning Model) - 模型主文件

基于《周易》哲学蒸馏的前沿推理模型架构。
整合阴阳、河图、洛书、八卦、五行、六十四卦为统一推理引擎。
"""

from dataclasses import dataclass, field
from typing import Optional
import json
import time

from .core.yin_yang import YinYangCycle
from .core.he_tu import HeTuSpace
from .core.luo_shu import LuoShuMatrix
from .core.bagua import BaguaReasoning, BaguaReasoningModes, Bagua
from .core.wu_xing import Element
from .core.hexagram import HexagramSpace
from .core.wu_xing import WuXingCycle
from .core.change import ChangeEngine


@dataclass
class ZhouyiConfig:
    """模型配置"""
    reasoning_depth: int = 3       # 推理深度 (1-9)
    max_iterations: int = 9        # 最大迭代次数
    output_detail: str = "full"    # 输出程度 basic/normal/full
    use_wuxing_validation: bool = True
    use_change_tracking: bool = True
    model_name: str = "zhouyi-reasoning-v1"
    
    def __post_init__(self):
        self.reasoning_depth = max(1, min(9, self.reasoning_depth))


class ZhouyiReasoningResult:
    """推理结果"""
    def __init__(self):
        self.query: str = ""
        self.timestamp: float = 0.0
        self.hexagram_result: dict = {}
        self.bagua_reasoning: list[dict] = []
        self.yin_yang_synthesis: dict = {}
        self.he_tu_state: dict = {}
        self.luo_shu_features: dict = {}
        self.wu_xing_validation: dict = {}
        self.change_summary: dict = {}
        self.final_insight: dict = {}
        self.metrics: dict = {}
        self.iterations: int = 0
    
    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "timestamp": self.timestamp,
            "hexagram": self.hexagram_result,
            "bagua_reasoning": self.bagua_reasoning,
            "yin_yang_synthesis": self.yin_yang_synthesis,
            "he_tu_state": self.he_tu_state,
            "luo_shu_features": self.luo_shu_features,
            "wu_xing_validation": self.wu_xing_validation,
            "change_summary": self.change_summary,
            "final_insight": self.final_insight,
            "metrics": self.metrics,
            "iterations": self.iterations
        }
    
    def __str__(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str)


class ZhouyiModel:
    """
    周易推理模型 (Zhouyi Reasoning Model)
    
    前沿推理模型，核心推理引擎基于周易哲学体系。
    
    架构层次：
    Layer 1 - 阴阳辩证推理 (Yin-Yang Dialectics)
    Layer 2 - 河图五维状态嵌入 (He Tu 5D Embedding)
    Layer 3 - 洛书九宫变换 (Luo Shu Transformation)
    Layer 4 - 八卦推理模式切换 (Bagua Reasoning Modes)
    Layer 5 - 六十四卦状态空间 (64 Hexagram States)
    Layer 6 - 五行循环校验 (Wu Xing Cycle Validation)
    Layer 7 - 变易动态追踪 (Change Engine)
    """
    
    def __init__(self, config: Optional[ZhouyiConfig] = None):
        self.config = config or ZhouyiConfig()
        
        # 核心推理引擎
        self.yin_yang = YinYangCycle(max_cycles=self.config.max_iterations)
        self.he_tu = HeTuSpace()
        self.luo_shu = LuoShuMatrix()
        self.bagua = BaguaReasoning()
        self.bagua_modes = BaguaReasoningModes()
        self.hexagram_space = HexagramSpace()
        self.wu_xing = WuXingCycle()
        self.change = ChangeEngine()
        
        self._initialized = True
    
    def reason(self, query: str, context: Optional[dict] = None,
               config_override: Optional[ZhouyiConfig] = None) -> ZhouyiReasoningResult:
        """
        模型推理主入口
        
        Parameters:
        - query: 推理问题/查询
        - context: 上下文参数 (tags, domain, complexity 等)
        - config_override: 可选运行时配置覆盖
        
        Returns:
        - ZhouyiReasoningResult 包含完整的推理链和结论
        """
        cfg = config_override or self.config
        
        # 初始化推理上下文
        ctx = context or {}
        ctx["problem"] = query
        ctx.setdefault("tags", [])
        
        result = ZhouyiReasoningResult()
        result.query = query
        result.timestamp = time.time()
        
        # ===================== 推理流程 =====================
        
        # Phase 1: 起卦 (Hexagram Casting)
        # 将输入映射到六十四卦空间
        input_embedding = self._create_initial_embedding(query, ctx)
        hexagram = self.hexagram_space.cast(input_embedding)
        if hexagram:
            result.hexagram_result = self.hexagram_space.interpret_state(hexagram)
        else:
            result.hexagram_result = {"name": "unknown", "number": 0}
        
        self.change.register_state({"hexagram": hexagram.name if hexagram else "unknown"}, "hexagram_cast")
        
        # Phase 2: 八卦推理 (Bagua Multi-Modal Reasoning)
        # 根据上下文选择最优推理模式序列
        bagua_sequence = self.bagua_modes.select_optimal_sequence(ctx)
        # 按推理深度截取
        bagua_sequence = bagua_sequence[:cfg.reasoning_depth * 2]
        
        reasoning_results = []
        for bagua_mode in bagua_sequence:
            br = self.bagua.reason(ctx, bagua_mode)
            reasoning_results.append(br)
        result.bagua_reasoning = reasoning_results
        
        self.change.register_state({"bagua_modes": [b.chinese for b in bagua_sequence[:3]]}, "bagua_reasoning")
        
        # Phase 3: 阴阳辩证推理 (Yin-Yang Dialectical Reasoning)
        yin_yang_ctx = {
            **ctx,
            "hexagram_info": result.hexagram_result,
            "bagua_results": reasoning_results
        }
        yy_results = self.yin_yang.run(yin_yang_ctx)
        yy_synthesis = self.yin_yang.get_dialectical_synthesis()
        result.yin_yang_synthesis = yy_synthesis
        result.iterations = self.yin_yang.state.cycle_count
        
        # Phase 4: 河图状态编码 (He Tu State Encoding)
        # 从初始嵌入特征和八卦推理结果共同编码到河图五维空间
        he_tu_vector = {}
        
        # 1) 从初始查询特征映射到河图五维
        init_features = self._create_initial_embedding(query, ctx)
        he_tu_vector["中"] = 5.0 + (init_features.get("f0", 0.5) * 5.0)
        he_tu_vector["北"] = 1.0 + (init_features.get("f3", 0.5) * 5.0)
        he_tu_vector["南"] = 2.0 + (init_features.get("f2", 0.5) * 5.0)
        he_tu_vector["东"] = 3.0 + (init_features.get("f4", 0.5) * 5.0)
        he_tu_vector["西"] = 4.0 + (init_features.get("f1", 0.5) * 5.0)
        
        # 2) 从八卦推理结果增强
        if reasoning_results:
            for i, bagua_res in enumerate(reasoning_results[:5]):
                dim_name = bagua_res.get("bagua", "")
                bagua_to_hetu = {"坎": "北", "离": "南", "震": "东", "巽": "东",
                                 "兑": "西", "乾": "西", "艮": "中", "坤": "中"}
                ht_dim = bagua_to_hetu.get(dim_name)
                if ht_dim and ht_dim in he_tu_vector:
                    boost = (1.0 - (i / len(reasoning_results))) * 1.5
                    he_tu_vector[ht_dim] += boost
        
        self.he_tu.embed(he_tu_vector if he_tu_vector else None)
        result.he_tu_state = self.he_tu.get_state_vector()
        
        # Phase 5: 洛书变换 (Luo Shu Transformation)
        # 将河图状态投影到八卦，再编码到洛书
        bagua_projection = self.he_tu.project_to_bagua()
        self.luo_shu.encode_state(bagua_projection)
        # 执行多次变换
        for _ in range(cfg.reasoning_depth):
            self.luo_shu.transform(mode="magic")
        result.luo_shu_features = self.luo_shu.extract_features()
        
        # Phase 6: 五行校验 (Wu Xing Validation)
        if cfg.use_wuxing_validation:
            wu_xing_ctx = {}
            # 从初始嵌入特征直接获取五行值，而非从河图状态
            elem_scores = {
                "木": init_features.get("f4", 0.5),
                "火": init_features.get("f2", 0.5),
                "土": 0.5 + (init_features.get("f0", 0.5) * 0.3),
                "金": init_features.get("f1", 0.5),
                "水": init_features.get("f3", 0.5),
            }
            for elem_name, score in elem_scores.items():
                for element_enum in Element:
                    if element_enum.chinese == elem_name:
                        self.wu_xing.set_element_score(element_enum, score)
                        break
            # 执行完整的五行循环
            wu_xing_result = self.wu_xing.full_cycle()
            result.wu_xing_validation = wu_xing_result

        
        # Phase 7: 变易追踪 (Change Tracking)
        if cfg.use_change_tracking:
            self.change.register_state({"he_tu": he_tu_vector, "luo_shu": bagua_projection}, "model_state")
            result.change_summary = self.change.get_change_summary()
        
        # Phase 8: 综合洞察 (Final Synthesis)
        result.final_insight = self._synthesize_insight(result, ctx, cfg)
        
        # 性能指标
        result.metrics = self._compute_metrics(result)
        
        return result
    
    def _create_initial_embedding(self, query: str, context: dict) -> dict:
        """从查询创建初始嵌入向量（六位阳爻映射）"""
        import hashlib
        
        query_lower = query.lower()
        
        # 特征基准值
        features = {}
        
        # 1. 长度特征
        features["f0"] = min(0.9, len(query) / 100.0 + 0.1)
        
        # 2. 复杂度特征
        features["f1"] = min(0.9, len(set(query)) / 30.0 + 0.1)
        
        # 3. 语义特征：从关键词提取
        yang_words = ["做", "应该", "构建", "设计", "实现", "创新", "竞争", "行动",
                     "战略", "未来", "突破", "前进", "lead", "fight", "build"]
        yin_words = ["思考", "反思", "内心", "安定", "理解", "本质", "原理",
                    "关系", "成长", "学习", "平衡", "consider", "reflect", "understand"]
        
        yang_count = sum(1 for w in yang_words if w in query_lower)
        yin_count = sum(1 for w in yin_words if w in query_lower)
        total = yang_count + yin_count + 0.01
        
        features["f2"] = min(0.85, yang_count / total * 0.7 + 0.15)
        features["f3"] = min(0.85, yin_count / total * 0.7 + 0.15)
        
        # 4. 领域特征
        domain = context.get("domain", "").lower()
        domain_map = {
            "technology": {"f4": 0.8, "f5": 0.3},
            "business":   {"f4": 0.6, "f5": 0.5},
            "science":    {"f4": 0.4, "f5": 0.7},
            "philosophy": {"f4": 0.3, "f5": 0.8},
            "strategy":   {"f4": 0.7, "f5": 0.4},
            "tech":       {"f4": 0.8, "f5": 0.3},
        }
        for d, vals in domain_map.items():
            if d in domain:
                for k, v in vals.items():
                    features[k] = v
                break
        
        # 确保所有6个特征都有值
        for i in range(6):
            key = f"f{i}"
            if key not in features:
                features[key] = 0.5
        
        # 5. 用hash做最终差异化
        h = hashlib.md5(query.encode()).hexdigest()
        bits_from_hash = int(h[:8], 16)
        for i in range(6):
            key = f"f{i}"
            hash_bit = (bits_from_hash >> (i * 5)) & 0x1F
            features[key] = min(0.9, max(0.1, features[key] + (hash_bit / 100.0)))
        
        return features
    
    def _synthesize_insight(self, result: ZhouyiReasoningResult,
                            context: dict, config: ZhouyiConfig) -> dict:
        """综合所有推理层次的最终洞察"""
        hex_info = result.hexagram_result
        yy = result.yin_yang_synthesis
        ls = result.luo_shu_features
        wu_xing = result.wu_xing_validation
        
        insight = {
            "model": config.model_name,
            "revision": "zhouyi-framework-v1",
        }
        
        # 卦象洞察
        if hex_info and hex_info.get("name"):
            insight["hexagram_guidance"] = {
                "name": hex_info["name"],
                "judgment": hex_info.get("judgment", ""),
                "image": hex_info.get("image", ""),
                "reasoning_approach": hex_info.get("reasoning_mode", "adaptive"),
                "yin_yang_composition": f"{hex_info.get('analysis', {}).get('yang_count', 0)}阳{hex_info.get('analysis', {}).get('yin_count', 0)}阴"
            }
        
        # 辩证综合
        if yy:
            insight["dialectical_synthesis"] = {
                "cycles_completed": yy.get("total_cycles", 0),
                "harmony_achieved": yy.get("harmony_achieved", False),
                "synthesis_quality": round(yy.get("synthesis_quality", 0), 3)
            }
        
        # 洛书主导
        if ls:
            insight["luo_shu_guidance"] = {
                "dominant_number": ls.get("dominant_number"),
                "dominant_bagua": ls.get("dominant_bagua"),
                "element": ls.get("element"),
                "yin_yang": ls.get("yin_yang"),
                "is_complete": ls.get("sums_valid", False)
            }
        
        # 五行平衡
        if wu_xing:
            validation = wu_xing.get("validation", {})
            insight["wu_xing_balance"] = {
                "harmony_score": round(validation.get("harmony_score", 0), 3),
                "weakest_element": validation.get("weakest", "unknown"),
                "strongest_element": validation.get("strongest", "unknown"),
                "is_balanced": validation.get("is_balanced", False),
                "recommendations": validation.get("recommendations", [])
            }
        
        # 总结性判断
        guidance_level = self._compute_guidance_level(result, config)
        insight["summary"] = self._generate_summary(result, guidance_level, context)
        insight["guidance_level"] = guidance_level
        
        return insight
    
    def _compute_guidance_level(self, result: ZhouyiReasoningResult,
                                config: ZhouyiConfig) -> str:
        """计算指导级别"""
        yy = result.yin_yang_synthesis
        wu_xing = result.wu_xing_validation
        ls = result.luo_shu_features
        
        scores = []
        if yy and yy.get("harmony_achieved"):
            scores.append(0.3)
        if yy:
            scores.append(yy.get("synthesis_quality", 0) * 0.3)
        if wu_xing and wu_xing.get("validation", {}).get("is_balanced"):
            scores.append(0.2)
        if ls and ls.get("sums_valid"):
            scores.append(0.2)
        
        avg_score = sum(scores) / max(len(scores), 1) if scores else 0.3
        avg_score = min(1.0, avg_score * (1.5 + (config.reasoning_depth / 10)))
        
        if avg_score >= 0.7:
            return "high_confidence"
        elif avg_score >= 0.4:
            return "moderate_confidence"
        else:
            return "exploratory"
    
    def _generate_summary(self, result: ZhouyiReasoningResult,
                          level: str, context: dict) -> str:
        """用自然语言生成推理总结"""
        hex_info = result.hexagram_result
        ls = result.luo_shu_features
        yy = result.yin_yang_synthesis
        wu_xing = result.wu_xing_validation
        
        parts = []
        
        if hex_info and hex_info.get("name"):
            parts.append(f"此法由「{hex_info['name']}」卦象启导")
            judgment = hex_info.get("judgment", "")
            if judgment:
                parts.append(f"卦辞曰：「{judgment}」")
        
        if ls:
            dominant = ls.get("dominant_bagua", "")
            element = ls.get("element", "")
            if dominant and element:
                parts.append(f"在洛书层面呈现{dominant}之象，五行属{element}")
        
        if wu_xing:
            wh = wu_xing.get("validation", {})
            if wh.get("is_balanced"):
                parts.append("五行平衡，宜顺势而为")
            else:
                weakest = wh.get("weakest", "")
                strongest = wh.get("strongest", "")
                if weakest and strongest:
                    parts.append(f"五行偏颇——{strongest}过强，{weakest}不足，需注意调和")
        
        if level == "high_confidence":
            parts.append("综合判断：阴阳和合，理象贯通，可依此定策。")
        elif level == "moderate_confidence":
            parts.append("综合判断：理路初现，尚需审慎。")
        else:
            parts.append("综合判断：此问题尚在探索阶段，建议多角度审视。")
        
        return "；".join(parts)
    
    def _compute_metrics(self, result: ZhouyiReasoningResult) -> dict:
        """计算推理性能指标"""
        return {
            "total_iterations": result.iterations,
            "bagua_modes_used": len(result.bagua_reasoning),
            "hexagram_reached": result.hexagram_result.get("name", "none"),
            "yin_yang_cycles": result.yin_yang_synthesis.get("total_cycles", 0),
            "yin_yang_harmony": result.yin_yang_synthesis.get("harmony_achieved", False),
            "wu_xing_balanced": result.wu_xing_validation.get("validation", {}).get("is_balanced", False) if result.wu_xing_validation else False,
            "luo_shu_complete": result.luo_shu_features.get("sums_valid", False),
            "guidance_level": result.final_insight.get("guidance_level", "unknown")
        }
    
    def get_system_card(self) -> dict:
        """获取模型系统卡 (类似 Fable 5 的 system card)"""
        return {
            "model_name": self.config.model_name,
            "model_type": "Zhouyi Philosophy Reasoning Model",
            "architecture": {
                "foundation": "zhouyi_framework_v1",
                "layers": [
                    "Yin-Yang Dialectical Reasoning",
                    "He Tu 5D State Embedding",
                    "Luo Shu Transformation Matrix",
                    "Bagua Multi-Modal Reasoning",
                    "64 Hexagram State Space",
                    "Wu Xing Cyclical Validation",
                    "Change Engine Dynamic Tracking"
                ],
                "core_principles": [
                    "阴阳对立统一 (Yin-Yang Dialectical Unity)",
                    "河洛数理 (He-Luo Mathematical Logic)",
                    "八卦取象 (Bagua Symbolic Reasoning)",
                    "五行生克 (Wu Xing Generative-Regulative Cycles)",
                    "变易不易 (Change within Constancy)"
                ]
            },
            "capabilities": {
                "reasoning_depth": f"1-9 levels (configurable, default {self.config.reasoning_depth})",
                "max_iterations": self.config.max_iterations,
                "state_space_size": "64 hexagram states + continuous embedding",
                "reasoning_modes": "8 fundamental modes (Bagua) switchable per context",
                "validation_method": "Wu Xing 5-element cyclical validation",
                "change_tracking": "Real-time state change detection and pattern recognition"
            },
            "config": {
                "reasoning_depth": self.config.reasoning_depth,
                "max_iterations": self.config.max_iterations,
                "output_detail": self.config.output_detail,
                "use_wuxing_validation": self.config.use_wuxing_validation,
                "use_change_tracking": self.config.use_change_tracking
            },
            "version": "1.0.0"
        }
    
    def __repr__(self) -> str:
        return f"ZhouyiModel(config={self.config})"


def create_model(config: Optional[ZhouyiConfig] = None) -> ZhouyiModel:
    """工厂函数：创建周易推理模型"""
    return ZhouyiModel(config)
