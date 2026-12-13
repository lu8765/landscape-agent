"""评测语料：景观规范条文（A/B/C/D 四组共用）。

注意：这些条文用于演示与测试。真实项目应替换为 data/specs 下的
官方 PDF（load_dir 切片），替换后测试只需改来源文件名断言。
"""
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class SpecFixture:
    clause_id: str
    title: str
    content: str
    source: str = "GB50420-2007 城市绿地设计规范（样例）"


# ---- A 组：规则拦截用的 facts（不依赖 LLM / 检索）
A_CASES = [
    # (用例名, facts, 期望是否通过, 期望命中的 rule_id)
    ("居住区绿地率达标", {"project_type": "居住区", "green_area": 2100, "total_area": 6000},
     True, None),
    ("居住区绿地率踩线30", {"project_type": "居住区", "green_area": 1800, "total_area": 6000},
     True, None),
    ("居住区绿地率不足", {"project_type": "居住区", "green_area": 1200, "total_area": 6000},
     False, "LR-001"),
    ("旧区改建25踩线", {"project_type": "居住区", "is_rebuild": "旧区改建",
                       "green_area": 1500, "total_area": 6000}, True, None),
    ("公园建筑超标", {"project_type": "综合公园", "building_ratio": 5},
     False, "LR-005"),
    ("无障碍坡道过陡", {"project_type": "公园", "ramp_slope": 10},
     False, "SF-002"),
    ("覆土不足", {"project_type": "居住区", "soil_depth": 1.0},
     False, "PL-001"),
    ("与非景观无关的项目不适用绿地率", {"project_type": "市政广场"}, True, None),
]

# ---- B 组：条文级检索召回 (query, 期望命中的 clause_id)
B_CASES = [
    ("居住区绿地率最低要求",               "3.0.2"),
    ("新建居住区人均公园绿地面积要求",     "3.0.3"),
    ("综合公园绿化用地占比",               "3.0.4"),
    ("公园休息座椅设置密度",               "5.0.8"),
    # ↑ 5.0.11 是防护栏杆，不是轮椅坡道；轮椅坡道/无障碍走 7.2.1
    ("水体岸边防护栏杆高度与净距",         "5.0.11"),
    ("乔灌木种植面积占比",                 "6.1.3"),
    ("乔木覆土厚度",                       "6.2.4"),
    ("绿地排水坡度与雨水口",               "7.1.3"),
    # ↑ 无障碍替代路线归园路铺装
    ("轮椅坡道坡度与无障碍路线",           "7.2.1"),
    ("场地竖向设计土方平衡",               "4.1.2"),
    ("乡土植物占比与入侵物种",             "3.0.5"),
    ("下凹绿地面积与蓄水深度",             "8.0.2"),
]

# ---- C 组：澄清 (输入序列, 期望最终 type)
C_CASES = [
    (["做个景观方案"], "CLARIFY"),
    (["你好", "在吗"], "CHAT"),
    (["/不存在的命令"], "CLARIFY"),
]

# ---- D 组：拦截 → 补料 → 通过 闭环
D_CASES = [
    (["居住区绿地率帮我核一下",
      "绿地面积1200㎡，用地面积6000㎡"],
     ["CLARIFY", "RESULT"]),
]


SAMPLE_CLAUSES: List[SpecFixture] = [
    SpecFixture("3.0.2", "绿地率", "新建居住区绿地率不应低于30%，旧区改建不宜低于25%。"),
    SpecFixture("5.0.8", "游憩设施", "座椅宜按陆地面积每公顷不少于1组设置。"),
    SpecFixture("5.0.11", "安全防护", "临水、临空处防护栏杆高度不应低于1.20m，竖向栏杆净距不应大于0.11m。"),
    SpecFixture("6.1.3", "种植结构", "乔灌木种植面积占绿地总面积比例不宜小于50%。"),
    SpecFixture("6.2.4", "种植覆土", "乔木种植区覆土厚度不应小于1.5m。"),
    SpecFixture("7.1.3", "场地排水", "绿地排水坡度不应小于0.3%。"),
    SpecFixture("8.0.2", "海绵设施", "下凹绿地面积不宜小于绿地总面积的30%，蓄水深度宜为10~20cm。"),
]
