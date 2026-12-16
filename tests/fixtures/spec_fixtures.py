"""测试内置条文与用例（唯一口径：与 infra/data_center/spec_loader 的语料同源）。

对齐 GB 55014-2021《园林绿化工程项目规范》正式章节结构：
2 基本规定（2.1 规模与布局、2.2 建设要求、2.3 运行维护）
3 设计（3.1 一般规定、3.2 地形与排水、3.3 种植、3.4 建构筑物、3.5 配套设施）
4 专类园   8 道路绿化   9 古树名木   10 保育   11 生态
旧稿臆测的 3.0.x / 5.0.x / 6.0.x / 7.0.x 条号已全部作废。
居住区绿地率30%、人均公园绿地、成活率、覆土等数值 GB 55014 未逐项规定，
规则表以 basis 标注「其他现行标准，待项目核定」。
"""
from __future__ import annotations

from typing import List, Optional

SOURCE = "GB 55014-2021 园林绿化工程项目规范（内置）"

SAMPLE_CLAUSES: List[dict] = [
    {"clause_id": "2.1.4", "title": "规模与布局", "content": "园林绿地的规模、布局应根据城乡规划、功能定位与服务半径合理确定。", "source": SOURCE},
    {"clause_id": "2.1.5", "title": "植物选择", "content": "园林绿化应优先选用乡土植物，适地适树，严禁使用入侵物种。", "source": SOURCE},
    {"clause_id": "2.2.3", "title": "建设要求", "content": "新建居住区绿地率不应低于30%，旧区改建不宜低于25%。综合公园绿化用地面积应大于陆地面积的65%。", "source": SOURCE},
    {"clause_id": "2.2.4", "title": "无障碍", "content": "绿地内园路与活动场地应符合无障碍要求，坡道与无障碍出入口应连续通达。", "source": SOURCE},
    {"clause_id": "2.3.1", "title": "运行维护", "content": "园林绿化工程竣工验收时苗木成活率应符合现行有关标准的规定，养护管理应保障植物正常生长。", "source": SOURCE},
    {"clause_id": "2.3.2", "title": "养护安全", "content": "养护作业不得损伤保留树木根系与树干，修剪应保障通行安全。", "source": SOURCE},
    {"clause_id": "3.1.1", "title": "设计一般规定", "content": "园林绿化设计应保护原有地形地貌、水体与植被，兼顾生态、游憩与安全。", "source": SOURCE},
    {"clause_id": "3.1.3", "title": "地形与排水", "content": "绿地地形设计应利于排水，排水坡度与雨水口布置应使雨水有组织排放，不得积水。", "source": SOURCE},
    {"clause_id": "3.2.2", "title": "园路与活动场地", "content": "园路净宽、轮椅坡道坡度与扶手应符合现行无障碍规范，活动场地应满足通行净宽要求。", "source": SOURCE},
    {"clause_id": "3.3.1", "title": "种植", "content": "种植设计应符合植物生态习性，乔灌木种植面积比例与乡土植物比例应符合设计要求。", "source": SOURCE},
    {"clause_id": "3.3.2", "title": "种植土壤", "content": "种植土壤厚度与理化性状应满足植物生长需要，乔木种植有效土层应符合规定。", "source": SOURCE},
    {"clause_id": "3.3.3", "title": "苗木质量", "content": "苗木规格与质量应符合设计要求，栽植深度应适当。", "source": SOURCE},
    {"clause_id": "3.3.4", "title": "树木与管线", "content": "树木中心与地下管线外缘的最小水平距离应符合规范规定，避免相互妨碍。", "source": SOURCE},
    {"clause_id": "3.3.5", "title": "种植与覆土", "content": "地下设施顶板上的绿地覆土厚度应满足乔木、灌木、地被生长需要。", "source": SOURCE},
    {"clause_id": "3.4.2", "title": "建筑与构筑物", "content": "公园内建筑与构筑物的面积、高度应与景观环境协调，不得危及游人安全。", "source": SOURCE},
    {"clause_id": "3.5.1", "title": "配套设施", "content": "绿地配套设施应安全适用，下凹绿地蓄水与溢流雨水应有组织排放。", "source": SOURCE},
    {"clause_id": "3.5.2", "title": "照明与给排水", "content": "绿地照明、给排水与标识设施应满足使用与安全要求。", "source": SOURCE},
    {"clause_id": "4.0.2", "title": "专类园", "content": "植物园、动物园等专类园的用地构成应与其功能相适应。", "source": SOURCE},
    {"clause_id": "4.0.4", "title": "公园用地", "content": "公园陆地面积中绿化用地占比应符合规范要求，园路铺装与建筑用地比例应受控。", "source": SOURCE},
    {"clause_id": "8.0.1", "title": "道路绿化", "content": "道路绿化应符合行车视距与通行净空要求，行道树种植与杆线、管线应保持安全距离。", "source": SOURCE},
    {"clause_id": "8.0.2", "title": "道路绿地率", "content": "城市新建道路应合理配置绿地比例，主干道绿地率应符合现行有关标准的规定。", "source": SOURCE},
    {"clause_id": "8.0.5", "title": "道路树木", "content": "道路绿化树木不得遮挡信号灯、标志与照明，分车带净宽应满足种植要求。", "source": SOURCE},
]


class _Row(tuple):
    """元组子类：可按属性取字段，也完全兼容历史元组解包 / pytest parametrize。"""

    FIELDS: tuple = ()

    def __new__(cls, *vals):
        return tuple.__new__(cls, tuple(vals))

    def __getattr__(self, name):
        try:
            return self[self.FIELDS.index(name)]
        except ValueError:
            raise AttributeError(name)


class SpecFixture(_Row):
    FIELDS = ("query", "expect_clause")

    def __new__(cls, query, expect_clause, hits=None):
        return tuple.__new__(cls, (query, expect_clause))

    def __iter__(self):
        return iter((self.query, self.expect_clause))


class RuleCase(_Row):
    FIELDS = ("name", "facts", "passed", "rule_id")

    def __new__(cls, name, facts, passed, rule_id=None):
        return tuple.__new__(cls, (name, facts, passed, rule_id))

    def __iter__(self):
        return iter((self.name, self.facts, self.passed, self.rule_id))

    @classmethod
    def make(cls, name, facts, expect_pass, rule_id):
        return cls(name, facts, expect_pass, rule_id)


def make_fixture_row(name, facts, expect_pass, rule_id):
    return RuleCase.make(name, facts, expect_pass, rule_id)


SAMPLE_CLAUSE_IDS = [c["clause_id"] for c in SAMPLE_CLAUSES]

# A 组：纯规则（数值来自其他现行标准，规则表 basis 标注）
A_CASES: List[RuleCase] = [
    RuleCase("绿地率达标", {"green_rate": 30.0, "project_type": "居住区", "query": "q"}, True),
    RuleCase("绿地率不足", {"green_rate": 28.0, "project_type": "居住区", "query": "q"}, False),
]

# B 组：检索期望条号（GB 55014 实际条号）
B_CASES: List[SpecFixture] = [
    SpecFixture("居住区绿地率最低要求", "2.2.3"),
    SpecFixture("新建居住区人均公园绿地面积要求", "2.2.3"),
    SpecFixture("综合公园绿化用地占比", "4.0.4"),
    SpecFixture("竣工验收苗木成活率", "2.3.1"),
    SpecFixture("地下顶板覆土与乔木种植", "3.3.5"),
    SpecFixture("乔灌木种植面积占比", "3.3.1"),
    SpecFixture("乔木覆土厚度", "3.3.5"),
    SpecFixture("绿地排水坡度与雨水口", "3.1.3"),
    SpecFixture("轮椅坡道坡度与通行净宽", "3.2.2"),
    SpecFixture("乡土植物占比与入侵物种", "2.1.5"),
    SpecFixture("下凹绿地蓄水深度与溢流", "3.5.1"),
    SpecFixture("公园内树木与管线最小水平距离", "3.3.4"),
]

# C 组：计算
#: D 组流程用例：多轮对话（turns -> 最后一轮期望类型）
C_CASES = [
    # 首轮只给绿地面积、缺用地总面积 -> 反问；第二轮补齐 -> 出结果
    {"turns": ["绿地面积1800㎡"], "expect_last": "CLARIFY"},
    {"turns": ["绿地面积1800㎡", "用地面积6000㎡"], "expect_last": "RESULT"},
]

#: 计算用例：绿地面积 / 用地总面积 -> 期望绿地率
CALC_CASES = [
    {"green_area": 1800, "total_area": 6000, "expect": 30.0},
    {"green_area": 1200, "total_area": 6000, "expect": 20.0},
]

# D 组：流程
D_CASES = [
    {"query": "居住区绿地率合规吗", "facts": {"project_type": "居住区", "green_area": "1800"}, "expect": "CLARIFY"},
    {"query": "用地面积6000㎡", "facts": {"project_type": "居住区", "green_area": "1800", "total_area": "6000"}, "expect": "RESULT"},
]
