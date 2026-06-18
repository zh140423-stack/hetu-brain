#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
周易推理模型 (Zhouyi Reasoning Model) - 演示与测试
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zhouyi_model import ZhouyiModel, ZhouyiConfig
from zhouyi_model.core import (
    YinYangCycle, HeTuSpace, LuoShuMatrix,
    BaguaReasoning, Bagua, HexagramSpace,
    WuXingCycle, Element, ChangeEngine
)


def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def demo_individual_systems():
    """演示各核心系统"""
    section("1. 阴阳辩证推理系统")
    yy = YinYangCycle(max_cycles=5)
    results = yy.run({"domain": "strategy", "problem": "在市场变革中如何决策"})
    synthesis = yy.get_dialectical_synthesis()
    print(f"  完成 {synthesis['total_cycles']} 轮阴阳辩证")
    print(f"  最终平衡度: {synthesis['final_balance']:.3f}")
    print(f"  达成太和: {synthesis['harmony_achieved']}")
    print(f"  综合质量: {synthesis['synthesis_quality']:.3f}")
    
    section("2. 河图五维空间")
    ht = HeTuSpace()
    ht.embed({"中": 7.5, "北": 4.0, "南": 6.0, "东": 5.5, "西": 4.5})
    state = ht.get_state_vector()
    print(f"  五行: {state['elements']}")
    print(f"  阴阳平衡: {state['yin_yang_balance']:.3f}")
    print(f"  八卦投影: {state['projection_to_bagua']}")
    
    section("3. 洛书变换矩阵")
    ls = LuoShuMatrix()
    ls.encode_state({"乾": 5.0, "坤": 3.0, "震": 4.0, "巽": 2.0,
                     "坎": 6.0, "离": 7.0, "艮": 1.0, "兑": 8.0})
    ls.transform(mode="magic")
    features = ls.extract_features()
    print(f"  主导数字: {features['dominant_number']}")
    print(f"  主导八卦: {features['dominant_bagua']}")
    print(f"  五行: {features['element']}")
    print(f"  阴阳: {features['yin_yang']}")
    print(f"  幻方有效: {features['sums_valid']}")
    
    section("4. 八卦推理模式")
    bg = BaguaReasoning()
    ctx = {"domain": "technology", "problem": "AI技术战略布局",
           "tags": ["strategy", "innovation", "risk"]}
    sequence = bg.modes.select_optimal_sequence(ctx)
    print(f"  最优推理序列: {' → '.join(b.chinese for b in sequence[:5])}")
    result = bg.reason(ctx, Bagua.KAN)
    print(f"  选择模式: {result['bagua']}({result['element']})")
    print(f"  核心策略: {result['result']['strategy'][:40]}")
    
    section("5. 六十四卦状态空间")
    hs = HexagramSpace()
    cast = hs.cast({"length": 0.6, "complexity": 0.7, "question_score": 0.8,
                     "action_score": 0.3, "analysis_score": 0.9, "yin_score": 0.5})
    if cast:
        state_info = hs.interpret_state(cast)
        print(f"  起卦: {state_info['name']} (第{state_info['number']}卦)")
        print(f"  卦辞: {state_info['judgment']}")
        print(f"  象曰: {state_info['image']}")
        print(f"  阴阳: {state_info['analysis']['yang_count']}阳{state_info['analysis']['yin_count']}阴")
        print(f"  推理模式: {state_info['reasoning_mode']}")
    
    section("6. 五行循环校验")
    wx = WuXingCycle()
    wx.set_element_score(Element.WOOD, 0.9)
    wx.set_element_score(Element.FIRE, 0.3)
    wx.set_element_score(Element.EARTH, 0.6)
    wx.set_element_score(Element.METAL, 0.7)
    wx.set_element_score(Element.WATER, 0.4)
    result = wx.full_cycle()
    val = result["validation"]
    print(f"  和谐度: {val['harmony_score']:.3f}")
    print(f"  最强: {val['strongest']} / 最弱: {val['weakest']}")
    print(f"  是否平衡: {val['is_balanced']}")
    print(f"  建议: {'; '.join(val['recommendations'])}")


def demo_full_model():
    """演示完整的周易推理模型"""
    section("7. 完整模型推理")
    
    # 创建模型
    config = ZhouyiConfig(
        reasoning_depth=3,
        max_iterations=5,
        output_detail="full",
        use_wuxing_validation=True,
        use_change_tracking=True
    )
    model = ZhouyiModel(config)
    
    # 输出系统卡
    card = model.get_system_card()
    print(f"  模型名称: {card['model_name']}")
    print(f"  模型类型: {card['model_type']}")
    print(f"  架构层次: {len(card['architecture']['layers'])}层")
    print()
    
    # 场景1: 技术决策
    print("--- 场景1: 技术决策 ---")
    result1 = model.reason(
        "我们应该如何布局下一代AI技术战略？",
        context={
            "domain": "technology",
            "tags": ["strategy", "innovation", "risk", "long_term"],
            "complexity": "high"
        }
    )
    print(f"  起卦: {result1.hexagram_result.get('name', '?')}")
    print(f"  卦辞: {result1.hexagram_result.get('judgment', '')}")
    insight = result1.final_insight
    print(f"  总结: {insight.get('summary', '')[:80]}")
    print(f"  指导级别: {insight.get('guidance_level', '')}")
    if 'wu_xing_balance' in insight:
        wxb = insight['wu_xing_balance']
        print(f"  五行和谐度: {wxb.get('harmony_score', 0):.3f}")
    
    # 场景2: 商业决策
    print("\n--- 场景2: 商业决策 ---")
    result2 = model.reason(
        "创业者如何在竞争激烈的市场中找到机会？",
        context={
            "domain": "business",
            "tags": ["strategy", "competition", "opportunity"],
            "complexity": "medium"
        }
    )
    print(f"  起卦: {result2.hexagram_result.get('name', '?')}")
    print(f"  卦辞: {result2.hexagram_result.get('judgment', '')}")
    print(f"  总结: {result2.final_insight.get('summary', '')[:80]}")
    print(f"  指导级别: {result2.final_insight.get('guidance_level', '')}")
    ls = result2.luo_shu_features
    if ls:
        print(f"  洛书主导: {ls.get('dominant_bagua', '?')}({ls.get('element', '')})")
    
    # 场景3: 哲学/思考问题
    print("\n--- 场景3: 哲学思考 ---")
    result3 = model.reason(
        "如何理解变化与不变的关系？",
        context={
            "domain": "philosophy",
            "tags": ["reflection", "change", "truth"],
            "complexity": "high"
        }
    )
    print(f"  起卦: {result3.hexagram_result.get('name', '?')}")
    print(f"  卦辞: {result3.hexagram_result.get('judgment', '')}")
    print(f"  总结: {result3.final_insight.get('summary', '')[:100]}")
    print(f"  指导级别: {result3.final_insight.get('guidance_level', '')}")
    
    return model, result1


def demo_metrics_output(result):
    """展示详细输出"""
    section("8. 详细推理指标")
    m = result.metrics
    for key, value in m.items():
        print(f"  {key}: {value}")
    
    yy = result.yin_yang_synthesis
    if yy and yy.get("cycle_trace"):
        trace = yy["cycle_trace"]
        print(f"\n  阴阳辩证轨迹:")
        for i, t in enumerate(trace[:3]):  # 前3轮
            s = t["state"]
            print(f"    第{i+1}轮: 阳={s['yang']:.2f} 阴={s['yin']:.2f} 太和={s['is_harmony']}")
    
    print(f"\n  五行校验:")
    wv = result.wu_xing_validation
    if wv:
        val = wv.get("validation", {})
        for k, v in val.get("element_values", {}).items():
            print(f"    {k}: {v:.2f}")


def main():
    print("周易推理模型 (Zhouyi Reasoning Model) v1.0")
    print("=" * 60)
    print(f"Python {sys.version}")
    print()
    
    # 演示各子系统
    demo_individual_systems()
    
    # 演示完整模型
    model, result1 = demo_full_model()
    
    # 展示详细指标
    demo_metrics_output(result1)
    
    section("演示完毕")
    print(f"  模型状态: {model.get_system_card()['model_name']} ready")
    print(f"  可用推理深度: 1-9")
    print(f"  推理模式: 8种八卦模式")
    print(f"  状态空间: 64卦象")
    print(f"  校验维度: 五行制化")


if __name__ == "__main__":
    main()
