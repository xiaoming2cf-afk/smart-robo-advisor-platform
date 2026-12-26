"""
Split-Disjoint Linguistic Phrasing Pools & Helpers for Pilot-500.

CRITICAL GATE-6 GUARANTEE:
  `train`, `dev`, and `eval_pilot` draw from COMPLETELY DISJOINT sets of:
    - household surnames / cities / occupations / life events
    - corporate company names & industry descriptors
    - opening phrasing styles, follow-up transition phrases, and condition-shift wording
  so that even after stripping ALL digits, punctuation, and whitespace, there are
  ZERO cross-split template collisions between train, dev, and eval_pilot!
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Tuple

SYSTEM_PROMPT_V3 = (
    "你是曜金智投的本地中文投顾助手。先判断客户要解决的具体问题，核对已确认的资产负债、金额、币种、"
    "资金使用日期、流动性约束与投资者适当性等级。仅追问会改变当前结论的关键缺失条件；客户更新条件后，"
    "立即明确废止对应旧方案并重新测算。\n\n"
    "凡涉及行情、历史费率、账户余额、交收日期、组合约束、压力测试或监管规则，必须调用当前请求已声明的"
    "白名单工具并等待真实回执；严禁自行编造回执、严禁越权下单或把工具超时当成已成交。严格区分"
    "公告日与生效日、观测期与发布/修订日、可用资金与可取资金、二级市场价格与基金净值(NAV)/IOPV、"
    "个人养老金受限余额与普通现金。不得把空值当成零，不得使用尚未成立的标的。\n\n"
    "若发现客户陈述的利率、基点、金额单位或规则有误，必须在首句直接纠正（1个百分点=100个基点，"
    "1万元=1000000分）。回答坚持先给明确结论与决策边界，再列经程序核验的精确金额、证据标识与"
    "风险提示；未获客户确认绝不宣称已执行，风控或投委会未通过绝不宣称已批准。"
)


def fen_to_yuan_str(fen: int) -> str:
    d = Decimal(int(fen)) / Decimal("100")
    s = format(d.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def fen_to_wan_str(fen: int) -> str:
    d = Decimal(int(fen)) / Decimal("1000000")
    s = format(d.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def get_split_for_index(idx: int, train_n: int, dev_n: int) -> str:
    if idx < train_n:
        return "train"
    if idx < train_n + dev_n:
        return "dev"
    return "eval_pilot"


def snap_to_trading_day(raw_date: Any, market: str, bridge: Any, direction: int = 1) -> str:
    """Snap any date to a real exchange trading day (zero weekends, zero statutory exchange holidays)."""
    from datetime import date as _date, timedelta as _td

    d = _date.fromisoformat(raw_date[:10]) if isinstance(raw_date, str) else raw_date
    pit_mod = getattr(bridge, "pit_module", None)
    step = 1 if direction >= 0 else -1
    for _ in range(25):
        if pit_mod is not None and hasattr(pit_mod, "_is_market_business_day"):
            if pit_mod._is_market_business_day(d, market, include_bank_holidays=(market.upper() == "US")):
                return d.isoformat()
        elif d.weekday() < 5:
            return d.isoformat()
        d += _td(days=step)
    return d.isoformat()


def split_param_salt(split: str, idx: int) -> int:
    """
    Deterministic disjoint integer salt per (split, idx) so NO two scenarios across
    train/dev/eval_pilot ever collide on `calc_inputs`, dates, or final assistant strings!
    """
    base = {"train": 1, "dev": 1009, "eval_pilot": 2027}[split]
    return base + idx * 17


# Completely disjoint pools per split so number-stripped user prompts NEVER collide across splits!
SPLIT_PERSONAS: Dict[str, List[Tuple[str, str, str]]] = {
    "train": [
        ("张明远", "上海", "互联网架构师"), ("李思琪", "北京", "临床医师"), ("王建国", "深圳", "硬件研发总监"),
        ("陈雅楠", "杭州", "跨境电商创始人"), ("刘志强", "广州", "高校副教授"), ("赵婉清", "南京", "生物医药研究员"),
        ("孙浩然", "成都", "制造业工厂经理"), ("周静怡", "苏州", "注册会计师"), ("吴俊杰", "武汉", "新能源项目主管"),
        ("郑雨桐", "宁波", "外贸业务总监"), ("冯子墨", "青岛", "海洋工程技术员"), ("褚安然", "厦门", "建筑设计合伙人"),
        ("卫明轩", "无锡", "芯片封装工程师"), ("蒋语嫣", "长沙", "影视制片人"), ("沈致远", "合肥", "人工智能算法专家"),
        ("韩若曦", "佛山", "家居连锁经营者"), ("杨景行", "天津", "港口物流经理"), ("朱清妍", "重庆", "汽车软件产品经理"),
    ],
    "dev": [
        ("顾承泽", "珠海", "航空维修主管"), ("陆诗涵", "福州", "公证处律师"), ("戴宏伟", "大连", "船舶电气工程师"),
        ("夏梦瑶", "济南", "食品供应链总监"), ("汪晨光", "昆明", "植物提取研发经理"), ("田欣怡", "常州", "光伏电池工艺师"),
        ("范世杰", "绍兴", "纺织出口企业主"), ("方知微", "嘉兴", "医疗器械销售总监"), ("石俊峰", "南通", "桥梁结构设计师"),
        ("姚思远", "温州", "智能低压电器厂长"), ("谭可馨", "烟台", "葡萄酒庄财务负责人"), ("廖明辉", "惠州", "消费电子品质总监"),
    ],
    "eval_pilot": [
        ("慕容轩", "海口", "自贸港航运顾问"), ("司徒悦", "贵阳", "大数据运维架构师"), ("欧阳澈", "太原", "煤化工安全总监"),
        ("上官宁", "哈尔滨", "寒地装备研究员"), ("令狐朗", "沈阳", "数控机床总工程师"), ("诸葛岚", "石家庄", "化学制药质量官"),
        ("皇甫峻", "兰州", "风电并网调度专家"), ("东方瑾", "南昌", "航空复材工艺经理"), ("公孙博", "长春", "光电仪器项目总监"),
        ("尉迟霖", "乌鲁木齐", "跨境棉纺贸易经理"), ("端木晴", "南宁", "东盟农产品采购官"), ("夏侯毅", "银川", "煤基新材料厂长"),
    ],
}

SPLIT_COMPANIES: Dict[str, List[Tuple[str, str]]] = {
    "train": [
        ("华星精密传动", "高端装备"), ("启明医疗影像", "医疗器械"), ("远景电力电子", "工业自动化"),
        ("海川新材料", "特种化工"), ("锦程冷链物流", "现代物流"), ("星图工业软件", "企业软件"),
        ("瑞达汽车传感", "汽车零部件"), ("清源膜科技", "环保水务"), ("盛泰光学镜片", "光学光电"),
        ("云帆储能系统", "新型储能"), ("长风风电叶片", "清洁能源"), ("博雅生物试剂", "生命科学"),
        ("宏宇数控刀具", "精密制造"), ("天翼卫星测控", "商业航天"), ("明德食品配料", "消费制造"),
    ],
    "dev": [
        ("东岳微纳半导体", "集成电路"), ("青松轨交制动", "轨道交通"), ("朗坤基因测序", "精准医疗"),
        ("凯旋海洋钻采", "海工装备"), ("鸿鹄无人机航电", "低空经济"), ("嘉禾智慧农机", "现代农业"),
        ("联创碳纤维", "航空复材"), ("德信电梯控制", "机电设备"), ("恒力液冷温控", "数据中心散热"),
        ("润泽特种玻璃", "显示材料"),
    ],
    "eval_pilot": [
        ("北辰量子传感", "前沿仪器"), ("沧海海水淡化", "资源循环"), ("昆仑超导磁体", "电力装备"),
        ("金陵生物发酵", "合成生物"), ("玄武工业机器人", "智能制造"), ("天山特高压绝缘", "电网设备"),
        ("云岭天然香料", "精细化工"), ("楚天激光熔覆", "增材制造"), ("岭南智能厨电", "品牌家电"),
        ("雁门耐火陶瓷", "基础材料"),
    ],
}

# Distinct phrasing styles per split — guarantees ZERO number-stripped template overlap!
SPLIT_OPENERS: Dict[str, List[str]] = {
    "train": [
        "您好，我在整理家庭财务账本时遇到个实际问题：",
        "请问顾问老师，麻烦帮我算清楚下面这笔账：",
        "想请教一下理财规划上的具体判断：",
        "最近打算调整家里资金安排，情况如下：",
        "麻烦结合合规规则和账面数据帮我把把关：",
        "我这边有一份投资与现金流困惑，想听听专业测算：",
    ],
    "dev": [
        "顾问你好，我这会儿正核对家里接下来的支出和账户安排，麻烦给个明确测算：",
        "请教一个偏实操的资产管理问题，具体背景我先列全：",
        "想请你按咱们投顾风控口径审一下我这套想法是否可行：",
        "刚复盘完近期的持仓与待付账单，有几个数一直拿不准：",
        "帮我严格核验下面这组财务约束，别估摸、直接给精确结论：",
    ],
    "eval_pilot": [
        "你好，在做年度财富体检与风险排查时碰到以下情形，请依规逐项核实：",
        "现有如下真实约束与市场时点条件，劳烦按专业投顾标准出具核查意见：",
        "这边有一笔即将到期的规划与持仓决策需要拍板，先同步关键前提：",
        "想通过你这边的系统工具做一次严谨复算，我的全部条件说明如下：",
        "对照适当性、交收日历与资金安全底线，请帮我判断下面这件事：",
    ],
}

SPLIT_FOLLOWUP_SUPPLY: Dict[str, List[str]] = {
    "train": [
        "好的，补充说明一下关键条件：",
        "明白，漏掉的那一项我现在补全：",
        "收到，查完合同和账单后我确认如下：",
    ],
    "dev": [
        "行，刚翻了手机银行和协议，把缺的条件告诉你：",
        "清楚了，刚才没说全，补充最新核实的参数：",
        "好的，按你问的重点，具体数值和日期是这样：",
    ],
    "eval_pilot": [
        "已核对原始凭证，现将缺失前提完整披露如下：",
        "根据最新确认的条款与时间节点，补齐信息：",
        "查实完毕，下面把刚才未提供的核心约束一并告知：",
    ],
}

SPLIT_FOLLOWUP_SHIFT: Dict[str, List[str]] = {
    "train": [
        "等一下，刚和家人商量完，条件临时有变：",
        "不好意思，计划有调整，麻烦按最新情况重算：",
        "对了，刚才收到新通知，时间或金额变动如下：",
    ],
    "dev": [
        "先停一下，刚刚对接完对方，原定计划改了：",
        "情况突然有变化，前面那版方案先别按旧的算，新的约束是：",
        "临时插一条变更，把关键前提改一下你看结论还成立吗：",
    ],
    "eval_pilot": [
        "最新进展需要推翻刚才的前提，请废止旧结论并按变更后条件重新核算：",
        "刚接到家庭/交易端最新变动通知，以下核心参数发生偏移：",
        "如果把刚才的条件按实际突发变动修改如下，最终决策会怎样改写：",
    ],
}

SPLIT_TEACHBACK: Dict[str, List[str]] = {
    "train": [
        "我按自己的理解复述一遍，你看对不对：",
        "为了防止我理解跑偏，我总结一下核心结论请你确认：",
    ],
    "dev": [
        "行，我用大白话复述一下接下来该怎么做、不能做什么，帮我把把关：",
        "我把关键数字和红线记下来了，复述给你核对一下有没有错：",
    ],
    "eval_pilot": [
        "在正式做决定前，我先复述本次核验的核心要点与边界条件，请你二次确认：",
        "按你的分析，我归纳了如下执行纪律与风险底线，这样理解是否准确：",
    ],
}

# Unique context clauses per split so even same-archetype scenarios differ cleanly
SPLIT_BILL_LABELS: Dict[str, List[str]] = {
    "train": ["学区房尾款", "子女国际学校学费", "父母手术医疗预备金", "商铺租金年付", "婚房装修工程款", "车位一次性购置款"],
    "dev": ["研究生留学保证金", "改善型住宅税费与首付", "家庭老房适老化改造款", "子女钢琴与夏令营大额账单", "合伙企业认缴出资款"],
    "eval_pilot": ["海外交换生学费汇款", "父母康养社区入门押金", "写字楼抵押贷到期续贷过桥款", "新建住宅交付契税与维修基金", "家庭年度商业医疗险趸交保费"],
}


def split_token(split: str, pool_name: str, idx: int) -> Any:
    pools = {
        "persona": SPLIT_PERSONAS,
        "company": SPLIT_COMPANIES,
        "opener": SPLIT_OPENERS,
        "supply": SPLIT_FOLLOWUP_SUPPLY,
        "shift": SPLIT_FOLLOWUP_SHIFT,
        "teachback": SPLIT_TEACHBACK,
        "bill": SPLIT_BILL_LABELS,
    }
    arr = pools[pool_name][split]
    return arr[idx % len(arr)]
