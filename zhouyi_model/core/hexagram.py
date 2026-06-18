# -*- coding: utf-8 -*-
"""
六十四卦状态空间推理机 (64 Hexagram State Space)

将六十四卦作为64种基本推理状态，每种卦象代表
一种特定的情势/状态。卦与卦之间的转化遵循周易的变化规律。
"""

from typing import Optional


# 六十四卦完整数据
HEXAGRAM_DATA = [
    (1, "乾", 0b111111, "乾", "乾", "元亨利贞", "天行健，君子以自强不息"),
    (2, "坤", 0b000000, "坤", "坤", "元亨利牝马之贞", "地势坤，君子以厚德载物"),
    (3, "屯", 0b100010, "坎", "震", "元亨利贞，勿用有攸往", "云雷屯，君子以经纶"),
    (4, "蒙", 0b010001, "艮", "坎", "亨，匪我求童蒙", "山下出泉蒙，君子以果行育德"),
    (5, "需", 0b010111, "坎", "乾", "有孚，光亨", "云上于天需，君子以饮食宴乐"),
    (6, "讼", 0b111010, "乾", "坎", "有孚窒惕，中吉", "天与水违行讼，君子以作事谋始"),
    (7, "师", 0b000010, "坤", "坎", "贞丈人吉，无咎", "地中有水师，君子以容民畜众"),
    (8, "比", 0b010000, "坎", "坤", "吉，原筮元永贞", "地上有水比，先王以建万国亲诸侯"),
    (9, "小畜", 0b110111, "巽", "乾", "亨，密云不雨", "风行天上小畜，君子以懿文德"),
    (10, "履", 0b111011, "乾", "兑", "履虎尾，不咥人亨", "上天下泽履，君子以辨上下定民志"),
    (11, "泰", 0b000111, "坤", "乾", "小往大来，吉亨", "天地交泰，后以财成天地之道"),
    (12, "否", 0b111000, "乾", "坤", "否之匪人，不利君子贞", "天地不交否，君子以俭德辟难"),
    (13, "同人", 0b111101, "乾", "离", "同人于野，亨", "天与火同人，君子以类族辨物"),
    (14, "大有", 0b101111, "离", "乾", "元亨", "火在天上大有，君子以遏恶扬善"),
    (15, "谦", 0b001000, "坤", "艮", "亨，君子有终", "地中有山谦，君子以裒多益寡"),
    (16, "豫", 0b000100, "震", "坤", "利建侯行师", "雷出地奋豫，先王以作乐崇德"),
    (17, "随", 0b100110, "兑", "震", "元亨利贞，无咎", "泽中有雷随，君子以向晦入宴息"),
    (18, "蛊", 0b011001, "艮", "巽", "元亨，利涉大川", "山下有风蛊，君子以振民育德"),
    (19, "临", 0b000010, "坤", "兑", "元亨利贞", "泽上有地临，君子以教思无穷"),
    (20, "观", 0b110000, "巽", "坤", "盥而不荐，有孚颙若", "风行地上观，先王以省方观民设教"),
    (21, "噬嗑", 0b101001, "离", "震", "亨，利用狱", "雷电噬嗑，先王以明罚敕法"),
    (22, "贲", 0b100101, "艮", "离", "亨，小利有攸往", "山下有火贲，君子以明庶政"),
    (23, "剥", 0b000001, "艮", "坤", "不利有攸往", "山附于地剥，上以厚下安宅"),
    (24, "复", 0b100000, "坤", "震", "亨，出入无疾", "雷在地中复，先王以至日闭关"),
    (25, "无妄", 0b111001, "乾", "震", "元亨利贞", "天下雷行无妄，先王以茂对时育万物"),
    (26, "大畜", 0b100111, "艮", "乾", "利贞，不家食吉", "天在山中大畜，君子以多识前言往行"),
    (27, "颐", 0b100001, "艮", "震", "贞吉，观颐", "山下有雷颐，君子以慎言语节饮食"),
    (28, "大过", 0b011110, "兑", "巽", "栋桡，利有攸往亨", "泽灭木大过，君子以独立不惧"),
    (29, "坎", 0b010010, "坎", "坎", "习坎，有孚", "水洊至习坎，君子以常德行习教事"),
    (30, "离", 0b101101, "离", "离", "利贞，亨", "明两作离，大人以继明照于四方"),
    (31, "咸", 0b011110, "兑", "艮", "亨，利贞", "山上有泽咸，君子以虚受人"),
    (32, "恒", 0b001110, "震", "巽", "亨，无咎", "雷风恒，君子以立不易方"),
    (33, "遁", 0b111100, "乾", "艮", "亨，小利贞", "天下有山遁，君子以远小人"),
    (34, "大壮", 0b001111, "震", "乾", "利贞", "雷在天上大壮，君子以非礼弗履"),
    (35, "晋", 0b101000, "离", "坤", "康侯用锡马蕃庶", "明出地上晋，君子以自昭明德"),
    (36, "明夷", 0b000101, "坤", "离", "利艰贞", "明入地中明夷，君子以莅众"),
    (37, "家人", 0b110101, "巽", "离", "利女贞", "风自火出家人，君子以言有物而行有恒"),
    (38, "睽", 0b101011, "离", "兑", "小事吉", "上火下泽睽，君子以同而异"),
    (39, "蹇", 0b010100, "坎", "艮", "利西南，不利东北", "山上有水蹇，君子以反身修德"),
    (40, "解", 0b001001, "震", "坎", "利西南，无所往", "雷雨作解，君子以赦过宥罪"),
    (41, "损", 0b100011, "艮", "兑", "有孚，元吉", "山下有泽损，君子以惩忿窒欲"),
    (42, "益", 0b110001, "巽", "震", "利有攸往，利涉大川", "风雷益，君子以见善则迁"),
    (43, "夬", 0b111110, "兑", "乾", "扬于王庭，孚号有厉", "泽上于天夬，君子以施禄及下"),
    (44, "姤", 0b011111, "乾", "巽", "女壮，勿用取女", "天下有风姤，后以施命诰四方"),
    (45, "萃", 0b000110, "兑", "坤", "亨，王假有庙", "泽上于地萃，君子以除戎器戒不虞"),
    (46, "升", 0b001101, "坤", "巽", "元亨，用见大人", "地中生木升，君子以顺德积小以高大"),
    (47, "困", 0b010110, "兑", "坎", "亨，贞大人吉", "泽无水困，君子以致命遂志"),
    (48, "井", 0b011010, "坎", "巽", "改邑不改井，无丧无得", "木上有水井，君子以劳民劝相"),
    (49, "革", 0b011101, "兑", "离", "已日乃孚，元亨利贞", "泽中有火革，君子以治历明时"),
    (50, "鼎", 0b101110, "离", "巽", "元吉，亨", "木上有火鼎，君子以正位凝命"),
    (51, "震", 0b001001, "震", "震", "亨，震来虩虩", "洊雷震，君子以恐惧修省"),
    (52, "艮", 0b100100, "艮", "艮", "艮其背，不获其身", "兼山艮，君子以思不出其位"),
    (53, "渐", 0b110100, "巽", "艮", "女归吉，利贞", "山上有木渐，君子以居贤德善俗"),
    (54, "归妹", 0b001110, "震", "兑", "征凶，无攸利", "泽上有雷归妹，君子以永终知敝"),
    (55, "丰", 0b101101, "震", "离", "亨，王假之", "雷电皆至丰，君子以折狱致刑"),
    (56, "旅", 0b101100, "离", "艮", "小亨，旅贞吉", "山上有火旅，君子以明慎用刑"),
    (57, "巽", 0b110110, "巽", "巽", "小亨，利有攸往", "随风巽，君子以申命行事"),
    (58, "兑", 0b011011, "兑", "兑", "亨，利贞", "丽泽兑，君子以朋友讲习"),
    (59, "涣", 0b010001, "巽", "坎", "亨，王假有庙", "风行水上涣，先王以享于帝立庙"),
    (60, "节", 0b010010, "坎", "兑", "亨，苦节不可贞", "泽上有水节，君子以制数度议德行"),
    (61, "中孚", 0b110011, "巽", "兑", "豚鱼吉，利涉大川", "泽上有风中孚，君子以议狱缓死"),
    (62, "小过", 0b001100, "震", "艮", "亨，利贞", "山上有雷小过，君子以行过乎恭"),
    (63, "既济", 0b101010, "坎", "离", "亨小，利贞", "水在火上既济，君子以思患而豫防之"),
    (64, "未济", 0b010101, "离", "坎", "亨，小狐汔济", "火在水上未济，君子以慎辨物居方"),
]

HEXAGRAM_REASONING_MAP = {
    "乾": "creative_driving", "坤": "receptive_implementation",
    "屯": "initial_struggle", "蒙": "learning_guidance",
    "需": "patient_waiting", "讼": "conflict_resolution",
    "师": "organized_action", "比": "collaboration_unity",
    "小畜": "gentle_accumulation", "履": "cautious_advance",
    "泰": "harmonious_flow", "否": "blockage_reversal",
    "同人": "collaborative_alignment", "大有": "abundant_possession",
    "谦": "humility_growth", "豫": "prepared_anticipation",
    "随": "adaptive_following", "蛊": "correcting_decay",
    "临": "approaching_leadership", "观": "observational_insight",
    "噬嗑": "obstacle_breaking", "贲": "elegant_adornment",
    "剥": "decay_stripping", "复": "restoration_return",
    "无妄": "authentic_spontaneity", "大畜": "great_accumulation",
    "颐": "nourishing_sustenance", "大过": "great_excess",
    "坎": "deep_peril", "离": "radiant_clarity",
    "咸": "mutual_influence", "恒": "enduring_stability",
    "遁": "strategic_retreat", "大壮": "powerful_advance",
    "晋": "progressive_advancement", "明夷": "darkened_wisdom",
    "家人": "household_harmony", "睽": "divergent_perception",
    "蹇": "difficult_obstacle", "解": "liberating_release",
    "损": "beneficial_reduction", "益": "beneficial_increase",
    "夬": "decisive_breakthrough", "姤": "unexpected_encounter",
    "萃": "gathering_collection", "升": "upward_advancement",
    "困": "exhaustion_confinement", "井": "renewable_resource",
    "革": "revolutionary_change", "鼎": "establishing_order",
    "震": "shocking_awakening", "艮": "mindful_stillness",
    "渐": "gradual_progress", "归妹": "improper_union",
    "丰": "full_abundance", "旅": "wandering_sojourn",
    "巽": "gentle_penetration", "兑": "joyful_exchange",
    "涣": "dispersion_dissolution", "节": "measured_restraint",
    "中孚": "inner_sincerity", "小过": "minor_excess",
    "既济": "completed_achievement", "未济": "incomplete_potential",
}


class Hexagram:
    """单一卦象"""
    def __init__(self, number: int, name: str, binary: int,
                 upper: str, lower: str, judgment: str, image: str):
        self.number = number
        self.name = name
        self.binary = binary
        self.upper = upper
        self.lower = lower
        self.judgment = judgment
        self.image = image

    @property
    def lines(self) -> list[int]:
        return [(self.binary >> (5 - i)) & 1 for i in range(6)]

    @property
    def yang_count(self) -> int:
        return sum(self.lines)

    @property
    def yin_count(self) -> int:
        return 6 - self.yang_count

    @property
    def yin_yang_ratio(self) -> float:
        return self.yang_count / 6

    def get_line_description(self, position: int) -> str:
        line_type = "阳" if self.lines[position] == 1 else "阴"
        positions = ["初", "二", "三", "四", "五", "上"]
        return f"{positions[position]}{line_type}"

    def get_opposite(self) -> int:
        return (~self.binary) & 0b111111

    def get_reverse(self) -> int:
        bits = self.lines
        reversed_bits = bits[::-1]
        return sum(b << (5 - i) for i, b in enumerate(reversed_bits))


class HexagramSpace:
    """六十四卦状态空间推理机"""

    def __init__(self):
        self.hexagrams: dict[int, Hexagram] = {}
        for num, name, binary, upper, lower, judgment, image in HEXAGRAM_DATA:
            self.hexagrams[num] = Hexagram(num, name, binary, upper, lower, judgment, image)
        self.current: Optional[Hexagram] = None
        self.path: list[int] = []
        self.transition_log: list[dict] = []

    def cast(self, input_vector: dict[str, float]) -> Optional[Hexagram]:
        """起卦：根据输入向量找到最匹配的卦象"""
        target_lines = [0] * 6
        keys = sorted(input_vector.keys())[:6]
        for i, key in enumerate(keys):
            value = input_vector[key]
            if isinstance(value, (int, float)):
                target_lines[i] = 1 if value > 0.5 else 0
            elif isinstance(value, bool):
                target_lines[i] = 1 if value else 0
        target_binary = sum(b << (5 - i) for i, b in enumerate(target_lines))

        best_match = None
        min_distance = 7
        for hexagram in self.hexagrams.values():
            distance = bin(target_binary ^ hexagram.binary).count('1')
            if distance < min_distance:
                min_distance = distance
                best_match = hexagram

        self.current = best_match
        if best_match:
            self.path.append(best_match.number)
        return best_match

    def transform_to(self, target_number: int) -> Optional[Hexagram]:
        """转换到指定卦象"""
        if target_number in self.hexagrams:
            prev = self.current.number if self.current else None
            self.current = self.hexagrams[target_number]
            self.path.append(target_number)
            self.transition_log.append({"from": prev, "to": target_number})
            return self.current
        return None

    def get_interacting_hexagrams(self, number: int) -> dict:
        """获取错卦和综卦"""
        if number not in self.hexagrams:
            return {}
        h = self.hexagrams[number]
        opposite_bin = h.get_opposite()
        reverse_bin = h.get_reverse()
        opposite = next((n for n, g in self.hexagrams.items() if g.binary == opposite_bin), None)
        reverse = next((n for n, g in self.hexagrams.items() if g.binary == reverse_bin), None)
        return {
            "opposite": self.hexagrams.get(opposite) if opposite else None,
            "reverse": self.hexagrams.get(reverse) if reverse else None,
        }

    def get_path_analysis(self) -> dict:
        """分析推理路径"""
        if not self.path:
            return {"path": [], "analysis": "no_path"}
        path_h = [self.hexagrams.get(n) for n in self.path if n in self.hexagrams]
        return {
            "path_numbers": self.path,
            "path_names": [h.name for h in path_h if h],
            "transitions": self.transition_log,
            "current": self.current.name if self.current else None,
            "path_length": len(self.path)
        }

    def interpret_state(self, hexagram: Hexagram) -> dict:
        """解释一个卦象的状态含义"""
        return {
            "number": hexagram.number,
            "name": hexagram.name,
            "binary": bin(hexagram.binary),
            "structure": {"upper": hexagram.upper, "lower": hexagram.lower, "lines": hexagram.lines},
            "judgment": hexagram.judgment,
            "image": hexagram.image,
            "reasoning_mode": HEXAGRAM_REASONING_MAP.get(hexagram.name, "unknown"),
            "analysis": {"yang_ratio": hexagram.yin_yang_ratio,
                         "yang_count": hexagram.yang_count,
                         "yin_count": hexagram.yin_count}
        }

    def get_hexagram_by_name(self, name: str) -> Optional[Hexagram]:
        for h in self.hexagrams.values():
            if h.name == name:
                return h
        return None

    @property
    def all_names(self) -> list[str]:
        return [h.name for h in self.hexagrams.values()]


default_hexagram = HexagramSpace()
