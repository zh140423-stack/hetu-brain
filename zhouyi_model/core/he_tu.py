"""
河图五维状态嵌入空间 (He Tu 5-Dimensional State Embedding Space)

河图结构：
        南 (火 - 2,7)
             |
东 (木 - 3,8) — 中 (土 - 5,10) — 西 (金 - 4,9)
             |
        北 (水 - 1,6)

每个方向有阳数(奇)和阴数(偶)对：
北: 1(阳) + 6(阴) → 水
南: 2(阴) + 7(阳) → 火  
东: 3(阳) + 8(阴) → 木
西: 4(阴) + 9(阳) → 金
中: 5(阳) + 10(阴) → 土
"""

from typing import Optional
import math


class HeTuDimension:
    """河图单一维度"""
    
    def __init__(self, name: str, element: str,
                 yang_num: int, yin_num: int,
                 direction: str):
        self.name = name
        self.element = element
        self.yang_num = yang_num
        self.yin_num = yin_num
        self.direction = direction
        # 维度值范围 [yang_num, yin_num] 
        self._value = (yang_num + yin_num) / 2
        
    @property
    def value(self) -> float:
        return self._value
    
    @value.setter
    def value(self, v: float):
        self._value = max(min(v, max(self.yang_num, self.yin_num) * 7),
                          min(self.yang_num, self.yin_num) / 7)
    
    @property
    def yin_yang_balance(self) -> float:
        """该维度的阴阳平衡度 (-1=纯阴, 1=纯阳)"""
        range_size = abs(self.yang_num - self.yin_num)
        if range_size == 0:
            return 0
        center = (self.yang_num + self.yin_num) / 2
        return (self._value - center) / (range_size / 2)
    
    def __repr__(self) -> str:
        return f"HeTu({self.name}:{self.element}, {self._value:.2f})"


# 河图五维定义 (先天河图)
HE_TU_DIMENSIONS = [
    HeTuDimension("北", "水", yang_num=1, yin_num=6, direction="north"),
    HeTuDimension("南", "火", yang_num=7, yin_num=2, direction="south"),
    HeTuDimension("东", "木", yang_num=3, yin_num=8, direction="east"),
    HeTuDimension("西", "金", yang_num=9, yin_num=4, direction="west"),
    HeTuDimension("中", "土", yang_num=5, yin_num=10, direction="center"),
]


class HeTuSpace:
    """
    河图五维嵌入空间
    
    将推理状态编码到河图的五维空间中。
    每个维度代表一种推理品质，具有阴阳双重性。
    """
    
    def __init__(self):
        self.dimensions = {
            d.name: HeTuDimension(d.name, d.element, d.yang_num, d.yin_num, d.direction)
            for d in HE_TU_DIMENSIONS
        }
        self.embedding_history: list[dict] = []
    
    def embed(self, vector: Optional[dict[str, float]] = None) -> dict[str, float]:
        """
        编码输入向量到河图空间
        vector: {dimension_name: value} 映射
        """
        if vector:
            for dim_name, value in vector.items():
                if dim_name in self.dimensions:
                    self.dimensions[dim_name].value = value
        
        embedding = {
            name: dim.value 
            for name, dim in self.dimensions.items()
        }
        self.embedding_history.append(embedding)
        return embedding
    
    def project_to_bagua(self) -> dict[str, float]:
        """
        河图 → 八卦映射
        将五维向量投影到八卦空间
        """
        north = self.dimensions["北"].value
        south = self.dimensions["南"].value
        east = self.dimensions["东"].value
        west = self.dimensions["西"].value
        center = self.dimensions["中"].value
        
        return {
            "乾": (north + south + center * 2) / 4,   # 天 - 综合
            "坤": (center * 3 - east - west) / 3,      # 地 - 承载
            "震": (east + north) / 2,                  # 雷 - 生发
            "巽": (east + south) / 2,                  # 风 - 渗透
            "坎": (north + center) / 2,                # 水 - 险陷
            "离": (south + center) / 2,                # 火 - 明丽
            "艮": (west + north) / 2,                  # 山 - 止静
            "兑": (west + south) / 2,                  # 泽 - 悦乐
        }
    
    def get_state_vector(self) -> dict:
        """获取当前状态向量"""
        dims = self.dimensions
        balance = sum(d.yin_yang_balance for d in dims.values()) / len(dims)
        
        return {
            "dimensions": {n: d.value for n, d in dims.items()},
            "elements": {d.element: d.value for d in dims.values()},
            "yin_yang_balance": balance,
            "projection_to_bagua": self.project_to_bagua()
        }
    
    def wu_xing_generating_flow(self) -> list[float]:
        """
        五行相生流动强度
        木→火→土→金→水→木
        """
        dims = self.dimensions
        wood = dims["东"].value
        fire = dims["南"].value
        earth = dims["中"].value
        metal = dims["西"].value
        water = dims["北"].value
        
        return [wood, fire, earth, metal, water]
    
    def analyze_pattern(self) -> dict:
        """
        分析当前河图状态的整体模式
        """
        dims = self.dimensions
        
        # 各方向强弱
        strengths = {n: d.value for n, d in dims.items()}
        strongest = max(strengths, key=strengths.get)
        weakest = min(strengths, key=strengths.get)
        
        # 中心与四方的平衡
        four_directions = [dims["北"].value, dims["南"].value,
                           dims["东"].value, dims["西"].value]
        center = dims["中"].value
        periphery_balance = sum(four_directions) / 4 - center if len(four_directions) == 4 else 0
        
        return {
            "strengths": strengths,
            "strongest": strongest,
            "weakest": weakest,
            "center_to_periphery": periphery_balance,
            "pattern_type": "balanced" if abs(periphery_balance) < 1 else
                           "center_dominant" if periphery_balance < 0 else
                           "periphery_dominant"
        }
    
    def reset(self):
        """重置到默认状态"""
        self.dimensions = {
            d.name: HeTuDimension(d.name, d.element, d.yang_num, d.yin_num, d.direction)
            for d in HE_TU_DIMENSIONS
        }
        self.embedding_history = []


# 全局默认河图空间
default_he_tu = HeTuSpace()
