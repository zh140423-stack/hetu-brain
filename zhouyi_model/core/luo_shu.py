"""
洛书变换矩阵 (Luo Shu Transformation Matrix)

洛书九宫：
东 → 南
4  9  2
3  5  7
8  1  6
西 → 北

每行、每列、对角线之和均为15。
"""

from typing import Optional
import numpy as np


# 洛书九宫数字 (标准3×3幻方)
LUO_SHU_NUMBERS = np.array([
    [4, 9, 2],
    [3, 5, 7],
    [8, 1, 6]
], dtype=float)

# 洛书位置到八卦的映射
LUO_SHU_BAGUA = {
    (0, 0): "兑",   # 4 - 东南
    (0, 1): "乾",   # 9 - 南
    (0, 2): "巽",   # 2 - 西南
    (1, 0): "离",   # 3 - 东
    (1, 1): "中",   # 5 - 中
    (1, 2): "坎",   # 7 - 西
    (2, 0): "震",   # 8 - 东北
    (2, 1): "艮",   # 1 - 北
    (2, 2): "坤",   # 6 - 西北
}

# 洛书数字的阴阳属性
LUO_SHU_YIN_YANG = {
    1: "yang", 2: "yin", 3: "yang", 4: "yin", 5: "yang",
    6: "yin", 7: "yang", 8: "yin", 9: "yang"
}

# 洛书数字的五行属性
LUO_SHU_ELEMENTS = {
    1: "水", 6: "水",
    2: "火", 7: "火",
    3: "木", 8: "木",
    4: "金", 9: "金",
    5: "土"
}


class LuoShuMatrix:
    """
    洛书变换矩阵
    
    核心变换机制：将推理状态通过洛书九宫进行变换，
    利用幻方数学特性实现多维度推理转换。
    每行/列/对角线和=15的约束确保变换的完整性。
    """
    
    def __init__(self):
        self.matrix = LUO_SHU_NUMBERS.copy()
        self.state = np.zeros((3, 3), dtype=float)
        self.transformation_history: list[dict] = []
        self.iteration = 0
    
    def encode_state(self, input_vector: dict[str, float]) -> np.ndarray:
        """
        将输入向量编码到洛书九宫
        
        支持按位置(行列)、按数字、按八卦名编码
        """
        for key, value in input_vector.items():
            if isinstance(key, tuple) and len(key) == 2:
                r, c = key
                if 0 <= r < 3 and 0 <= c < 3:
                    self.state[r, c] = value
            elif key in LUO_SHU_BAGUA.values():
                # 按八卦名映射
                for (r, c), bagua in LUO_SHU_BAGUA.items():
                    if bagua == key:
                        self.state[r, c] = value
            elif isinstance(key, int) and 1 <= key <= 9:
                # 按洛书数字映射
                pos = np.where(self.matrix == key)
                if len(pos[0]) > 0:
                    self.state[pos[0][0], pos[1][0]] = value
                    
        return self.state.copy()
    
    def transform(self, mode: str = "standard") -> np.ndarray:
        """
        对当前状态进行洛书变换
        
        变换模式：
        - "standard": 标准矩阵乘法
        - "magic": 幻和约束变换
        - "rotation": 九宫旋转
        """
        self.iteration += 1
        
        if mode == "magic":
            # 确保每行每列和为15
            new_state = self.state.copy()
            for i in range(3):
                row_sum = np.sum(new_state[i, :])
                if row_sum != 0:
                    adjustment = (15 - row_sum) / 3
                    new_state[i, :] += adjustment
            
            for j in range(3):
                col_sum = np.sum(new_state[:, j])
                if col_sum != 0:
                    adjustment = (15 - col_sum) / 3
                    new_state[:, j] += adjustment
            
            # 对角线约束
            diag1_sum = new_state[0,0] + new_state[1,1] + new_state[2,2]
            diag2_sum = new_state[0,2] + new_state[1,1] + new_state[2,0]
            
            self.state = new_state
            
        elif mode == "rotation":
            # 九宫旋转 (对应洛书循环)
            self.state = np.rot90(self.state, k=1)
            
        else:  # standard
            # 标准矩阵变换
            self.state = np.dot(self.matrix, self.state)
            self.state = np.dot(self.state, self.matrix.T)
            # 归一化
            max_val = np.max(np.abs(self.state))
            if max_val > 0:
                self.state = self.state / max_val * 15
        
        result = self.state.copy()
        self.transformation_history.append({
            "iteration": self.iteration,
            "mode": mode,
            "state": result.tolist()
        })
        return result
    
    def sum_to_15(self) -> bool:
        """
        验证所有行、列、对角线之和是否都等于15(或成比例)
        """
        for i in range(3):
            if not np.isclose(np.sum(self.state[i, :]), 15, rtol=0.5):
                return False
            if not np.isclose(np.sum(self.state[:, i]), 15, rtol=0.5):
                return False
        
        diag1 = self.state[0,0] + self.state[1,1] + self.state[2,2]
        diag2 = self.state[0,2] + self.state[1,1] + self.state[2,0]
        
        return np.isclose(diag1, 15, rtol=0.5) and np.isclose(diag2, 15, rtol=0.5)
    
    def get_dominant_position(self) -> tuple:
        """获取当前状态最强的位置"""
        return np.unravel_index(np.argmax(self.state), self.state.shape)
    
    def get_dominant_bagua(self) -> str:
        """获取当前状态最强的八卦方位"""
        pos = self.get_dominant_position()
        return LUO_SHU_BAGUA.get(tuple(pos), "unknown")
    
    def extract_features(self) -> dict:
        """从当前状态提取推理特征"""
        pos = self.get_dominant_position()
        dominant_num = int(self.matrix[pos])
        
        return {
            "dominant_number": dominant_num,
            "dominant_bagua": LUO_SHU_BAGUA.get(tuple(pos), "unknown"),
            "yin_yang": LUO_SHU_YIN_YANG.get(dominant_num, "unknown"),
            "element": LUO_SHU_ELEMENTS.get(dominant_num, "unknown"),
            "state_matrix": self.state.tolist(),
            "sums_valid": self.sum_to_15(),
            "iterations": self.iteration,
            "dominant_position": pos
        }
    
    def reset(self):
        """重置矩阵"""
        self.state = np.zeros((3, 3), dtype=float)
        self.transformation_history = []
        self.iteration = 0


# 全局默认洛书矩阵
default_luo_shu = LuoShuMatrix()
