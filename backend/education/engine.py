"""Deterministic classroom exercise. Only server-owned snapshots enter the engine."""

from copy import deepcopy


_ROLES = (
    dict(id="cautious", name="退休教师", risk="谨慎型",
         description="退休金提供日常收入，需要为医疗和养老保留现金。",
         goal="留足应急资金，在较小波动下争取增值。",
         fixedAssetName="自住房", fixedAssets=1_200_000, initialCash=200_000,
         riskMin=.10, riskMax=.25, cashMin=.20),
    dict(id="balanced", name="双职工家庭", risk="稳健型",
         description="夫妻收入稳定，孩子即将入学，家庭有持续的教育支出。",
         goal="兼顾教育支出和家庭资产增长。",
         fixedAssetName="住房及车辆", fixedAssets=1_850_000, initialCash=240_000,
         riskMin=.30, riskMax=.50, cashMin=.15),
    dict(id="growth", name="青年工程师", risk="进取型",
         description="工作初期，收入有增长空间，投资期限较长。",
         goal="在保留生活备用金的前提下争取长期增长。",
         fixedAssetName="车辆及设备", fixedAssets=160_000, initialCash=150_000,
         riskMin=.55, riskMax=.75, cashMin=.10),
)
_ASSETS = (
    dict(id="bond", name="短期国债", category="债券", risk=1, risky=False,
         initialPrice=100, description="期限较短，价格受利率变动影响。"),
    dict(id="credit", name="企业信用债", category="债券", risk=2, risky=False,
         initialPrice=50, description="企业融资工具，承担利率和信用风险。"),
    dict(id="equity", name="宽基指数", category="股票", risk=4, risky=True,
         initialPrice=20, description="覆盖多个行业，反映股票市场整体波动。"),
    dict(id="tech", name="科技成长", category="股票", risk=5, risky=True,
         initialPrice=10, description="集中于成长行业，受盈利预期和估值变化影响。"),
    dict(id="gold", name="黄金基金", category="商品", risk=3, risky=True,
         initialPrice=80, description="跟踪金价，受实际利率和避险需求影响。"),
    dict(id="reit", name="园区 REIT", category="不动产", risk=3, risky=True,
         initialPrice=40, description="持有产业园权益，受出租率和融资成本影响。"),
)
_BY_ID = {a["id"]: a for a in _ASSETS}

# Basis-point changes in catalog order. Never serialize future scenarios.
_PERIODS = (
    ("需求回暖", "消费复苏带动股票与园区资产上涨，避险需求回落。",
     (50, 110, 620, 950, -260, 320)),
    ("利率急升", "融资成本上升，债券价格承压，成长股与不动产估值下调。",
     (-60, -320, -780, -1420, 210, -940)),
    ("信用冲击", "企业偿债压力增大，信用利差扩大，资金流向国债与黄金。",
     (180, -520, -510, -680, 1140, -380)),
    ("流动性修复", "融资环境改善，权益市场反弹，信用债及园区资产回升。",
     (70, 430, 1270, 1930, -340, 890)),
)
_TRADE_LIMIT = 30
_MIN_FEE_CENTS = 100
_FEE_PER_MILLE = 1
_FIRST_MIN_PERCENT = 10
_PROFIT_TARGET = {"cautious": 4500, "balanced": 9000, "growth": 9000}
_DRAWDOWN_LIMIT = {"cautious": .04, "balanced": .08, "growth": .12}


def catalog() -> dict:
    return {
        "roles": deepcopy(list(_ROLES)), "assets": deepcopy(list(_ASSETS)),
        "stageCount": len(_PERIODS), "maxTradesPerStage": _TRADE_LIMIT,
        "feeRate": _FEE_PER_MILLE / 1000, "minFee": _MIN_FEE_CENTS / 100,
        "firstStageMinWeight": _FIRST_MIN_PERCENT / 100,
    }


def _role(role_id: str) -> dict:
    for role in _ROLES:
        if role["id"] == role_id:
            return role
    raise ValueError("请选择有效的投资角色。")


def _cents(yuan: float) -> int:
    # All inputs here are server-generated amounts with at most two decimals.
    return round(yuan * 100)


def _portfolio(role: dict, cash: int, positions: list[dict]) -> dict:
    positions = deepcopy(positions)
    total, risky = cash, 0
    for p in positions:
        value = _cents(p["price"]) * p["quantity"]
        p["value"] = value / 100
        total += value
        if _BY_ID[p["assetId"]]["risky"]:
            risky += value
    for p in positions:
        p["weight"] = _cents(p["value"]) / total
    return dict(positions=positions, cash=cash / 100, totalValue=total / 100,
                cashWeight=cash / total, riskWeight=risky / total,
                netWorth=(total + _cents(role["fixedAssets"])) / 100)


def _decision(role: dict, window: dict) -> tuple:
    """Grade the allocation that was actually exposed to the next price move."""
    portfolio, orders = window["allocation"], window["trades"]
    risk, cash = portfolio["riskWeight"], portfolio["cashWeight"]
    gap = max(0, role["riskMin"] - risk, risk - role["riskMax"])
    fit = 20 * max(0, 1 - gap / .25)
    reserve = 10 * min(1, cash / role["cashMin"])

    # Group correlated assets. Tiny positions cannot earn a count-based bonus.
    weights = {}
    for p in portfolio["positions"]:
        category = _BY_ID[p["assetId"]]["category"]
        weights[category] = weights.get(category, 0) + p["weight"]
    invested = sum(weights.values())
    concentration = sum((w / invested) ** 2 for w in weights.values()) if invested else 1
    diversity = 15 * min(1, (1 - concentration) / .60)

    # A fully idle portfolio cannot earn full suitability and process marks.
    participation = min(1, invested / .5)
    volume = sum(_cents(o["amount"]) for o in orders)
    # The two sides of a switch between different asset classes are legitimate.
    # Only same-instrument reversals within an unchanged quote are redundant.
    flows = {}
    for o in orders:
        amount = _cents(o["amount"])
        flows[o["assetId"]] = flows.get(o["assetId"], 0) + (
            amount if o["side"] == "buy" else -amount)
    churn = (volume - sum(abs(v) for v in flows.values())) / 2
    discipline = 5 * max(0, 1 - churn / (.20 * _cents(window["startValue"])))
    return fit * participation, diversity * participation, reserve, discipline, churn / 100


def _assess(role: dict, windows: list[dict], *, cumulative: bool) -> dict:
    """Use a single window for a stage, or all frozen decisions plus a live draft."""
    opening = _cents(windows[0]["startValue"])
    closing = _cents(windows[-1]["closing"]["totalValue"])
    profit = (closing - opening) / 100
    fees = sum(_cents(o["fee"]) for w in windows for o in w["trades"]) / 100
    peak, drawdown = opening, 0.
    for w in windows:
        for snapshot in (w["allocation"], w["closing"]):
            value = _cents(snapshot["totalValue"])
            peak = max(peak, value)
            drawdown = max(drawdown, (peak - value) / peak)
    metrics = [_decision(role, w) for w in windows]
    fit, diversity, reserve, discipline, churn = (sum(col) / len(metrics) for col in zip(*metrics))
    current = windows[-1]["allocation"]
    risk, cash = current["riskWeight"], current["cashWeight"]
    target = _PROFIT_TARGET[role["id"]] * (1 if cumulative else .5)
    result = 20 * (1 + max(-1, min(1, profit / target)))
    resilience = 10 * max(0, 1 - drawdown / _DRAWDOWN_LIMIT[role["id"]])
    # Before the first valid allocation, scale preview points with invested value.
    # A token order or an immediate reversal cannot unlock baseline points.
    credit = 1.
    if cumulative and len(windows) == 1:
        invested = _cents(current["totalValue"]) - _cents(current["cash"])
        credit = min(1, invested * 100 / (opening * _FIRST_MIN_PERCENT))
    items = [
        ("净收益额", result, 40, f"扣费后盈亏 {profit:+,.2f} 元"),
        ("风险匹配", fit, 20, f"最近配置的风险资产占比 {risk:.1%}，角色区间 {role['riskMin']:.0%}～{role['riskMax']:.0%}"),
        ("配置分散", diversity, 15, f"最近配置的非现金资产占比 {1 - cash:.1%}，按资产类别合并计量"),
        ("现金储备", reserve, 10, f"最近配置的现金占比 {cash:.1%}，角色要求至少 {role['cashMin']:.0%}"),
        ("回撤控制", resilience, 10, f"最大回撤 {drawdown:.2%}"),
        ("交易纪律", discipline, 5, f"期均同价往返金额 {churn:,.2f} 元，共支付手续费 {fees:,.2f} 元"),
    ]
    breakdown = [dict(name=name, score=round(points * credit, 1),
                      max=maximum, detail=detail) for name, points, maximum, detail in items]
    score = round(sum(item["score"] for item in breakdown), 1)
    tips, badges = [], []
    if cash < role["cashMin"]:
        tips.append(f"预留至少 {role['cashMin']:.0%} 的现金，覆盖角色的近期支出。")
    if not role["riskMin"] <= risk <= role["riskMax"]:
        direction = "降低" if risk > role["riskMax"] else "提高"
        tips.append(f"{direction}风险资产占比，使其回到 {role['riskMin']:.0%}～{role['riskMax']:.0%}。")
    if diversity < 10:
        tips.append("检查资金是否闲置或集中在一个类别，比较不同类别的风险来源。")
    if churn:
        tips.append("合并同一资产的反向委托，避免在价格未变化时重复支付手续费。")
    if drawdown > _DRAWDOWN_LIMIT[role["id"]] / 2:
        tips.append("找出亏损贡献最大的持仓，检查其权重是否符合角色的承受能力。")
    if not tips:
        tips.append("对比各类资产对盈亏的贡献，检查行情变化后是否需要再平衡。")
    if credit == 1:
        if fit >= 19.99 and reserve >= 9.99:
            badges.append("量力而行")
        if diversity >= 14.99:
            badges.append("分散配置")
        if profit > 0 and resilience >= 7 and not churn:
            badges.append("稳中有进")
        comment = f"净盈亏 {profit:+,.2f} 元，最大回撤 {drawdown:.2%}。{tips[0]}"
    elif fees:
        comment = f"当前持仓 {invested / 100:,.2f} 元，首期结算需达到初始资金的 10%。"
    else:
        comment = "尚未建仓。请根据角色目标配置资产，首期结算前至少投入初始资金的 10%。"
    return dict(score=score, breakdown=breakdown, comment=comment,
                suggestions=tips, badges=badges, profit=profit,
                returnRate=(closing - opening) / opening, fees=fees, maxDrawdown=drawdown)


def _window(state: dict, role: dict) -> dict:
    previous = state["reports"]
    opening = previous[-1]["closing"]["totalValue"] if previous else role["initialCash"]
    portfolio = _portfolio(role, _cents(state["cash"]), state["positions"])
    return dict(stageIndex=state["stageIndex"], startValue=opening,
                allocation=portfolio, closing=portfolio,
                trades=[o.copy() for o in state["trades"] if o["stageIndex"] == state["stageIndex"]])


def start(role_id: str) -> dict:
    role = _role(role_id)
    positions = [dict(assetId=a["id"], name=a["name"], price=a["initialPrice"],
                      quantity=0, change=0) for a in _ASSETS]
    state = dict(roleId=role_id, stageIndex=0, completed=False, revision=0,
                 trades=[], reports=[], **_portfolio(role, _cents(role["initialCash"]), positions))
    state.update(_assess(role, [_window(state, role)], cumulative=True))
    return state


def _validate_open(state: dict) -> dict:
    if state["completed"]:
        raise ValueError("本次实验已完成，请查看总报告。")
    return _role(state["roleId"])


def _meets_minimum(role: dict, portfolio: dict) -> bool:
    invested = sum(_cents(p["value"]) for p in portfolio["positions"])
    return invested * 100 >= _cents(role["initialCash"]) * _FIRST_MIN_PERCENT


def trade(state: dict, order: dict) -> dict:
    role = _validate_open(state)
    if not isinstance(order, dict):
        raise ValueError("委托格式无效。")
    asset_id, side, qty = (order.get(k) for k in ("assetId", "side", "quantity"))
    if not isinstance(asset_id, str) or asset_id not in _BY_ID:
        raise ValueError("请选择可交易的资产。")
    if side not in ("buy", "sell"):
        raise ValueError("请选择买入或卖出。")
    if type(qty) is not int or not 1 <= qty <= 10_000_000:
        raise ValueError("交易份数须为 1 至 10000000 之间的整数。")
    count = sum(t["stageIndex"] == state["stageIndex"] for t in state["trades"])
    if count >= _TRADE_LIMIT:
        raise ValueError(f"每期最多交易 {_TRADE_LIMIT} 笔，请先结算本期。")

    updated = deepcopy(state)
    position = next(p for p in updated["positions"] if p["assetId"] == asset_id)
    amount = _cents(position["price"]) * qty
    fee = max(_MIN_FEE_CENTS, (amount * _FEE_PER_MILLE + 500) // 1000)
    cash = _cents(state["cash"])
    if side == "buy":
        if amount + fee > cash:
            raise ValueError("可用现金不足，请为手续费留出余额。")
        cash -= amount + fee
        position["quantity"] += qty
    else:
        if qty > position["quantity"]:
            raise ValueError("可卖份数不足，实验不支持卖空。")
        cash += amount - fee
        position["quantity"] -= qty
    updated.update(_portfolio(role, cash, updated["positions"]))
    if not state["stageIndex"] and count + 1 == _TRADE_LIMIT and not _meets_minimum(role, updated):
        raise ValueError("这是首期最后一笔委托，成交后持仓市值须达到初始资金的 10%。")
    updated["trades"].append(dict(
        id=len(state["trades"]) + 1, stageIndex=state["stageIndex"], assetId=asset_id,
        name=position["name"], side=side, quantity=qty, price=position["price"],
        amount=amount / 100, fee=fee / 100, cashAfter=cash / 100,
    ))
    updated["revision"] += 1
    updated.update(_assess(role, [*updated["reports"], _window(updated, role)], cumulative=True))
    updated["trades"][-1].update(scoreAfter=updated["score"],
                                  scoreDelta=round(updated["score"] - state["score"], 1))
    return updated


def advance(state: dict) -> dict:
    role = _validate_open(state)
    index = state["stageIndex"]
    if not index and not _meets_minimum(role, state):
        raise ValueError("首期持仓市值须达到初始资金的 10% 才能结算。")
    updated = deepcopy(state)
    report = _window(updated, role)
    title, description, moves = _PERIODS[index]
    for position, bps in zip(updated["positions"], moves, strict=True):
        old = _cents(position["price"])
        new = (old * (10000 + bps) + 5000) // 10000
        position.update(price=new / 100, change=(new - old) / old)
    closing = _portfolio(role, _cents(updated["cash"]), updated["positions"])
    report.update(title=title, description=description, closing=closing)
    report.update(_assess(role, [report], cumulative=False))
    updated["reports"].append(report)
    updated.update(deepcopy(closing))
    updated.update(_assess(role, updated["reports"], cumulative=True))
    updated["revision"] += 1
    updated["completed"] = index + 1 == len(_PERIODS)
    if not updated["completed"]:
        updated["stageIndex"] += 1
    return updated
