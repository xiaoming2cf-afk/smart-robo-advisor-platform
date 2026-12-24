#!/usr/bin/env python3
"""Build a family-separated curriculum for five advisory capabilities using local program receipts."""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from continue_t058 import atomic_json, sft

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.tools.registry import execute_tool_call
from backend.agents.tools import tool_assess_macro_regime

DIRECTIONS = ("understand", "revise", "risk", "committee", "explain")
ROLES = ("macro-agent", "quant-agent", "risk-agent", "execution-agent", "cio-agent")
ROLE_LABEL = dict(zip(ROLES, ("宏观策略官", "量化配置官", "风控官", "执行与税务官", "首席投资官")))
TASK_LABEL = dict(zip(DIRECTIONS, ("需求识别", "跨轮次修订", "风险识别", "委员会交接", "方案解释")))
SYSTEM = "你是曜金智投家庭投资顾问团队成员。依据客户已确认信息和程序提供的证据完成当前职责。仅问影响决策的缺失信息，用户更新条件时撤回受影响旧结论。款项与费用已由程序核算。提案需风控独立复核，未经客户确认不得执行。每轮用简短中文给结论、依据及下一步。"


def groups(*items):
    return [item.split("|") for item in items]


def direct(prompt, answer, checks, evidence=()):
    return [(prompt, answer, checks, list(evidence))]


def receipt(tool, args, key):
    result = execute_tool_call(tool, args, request_id=key, call_id=f"tc-{key}")
    assert result.status == "ok", (tool, result.error)
    return {"name": tool, "arguments": args, "result": result.data, "display": result.displaySummaryCn,
            "evidenceId":result.evidenceId,"callId":result.callId,"status":result.status}


UNDERSTAND = [
    ("三个月后支付进修费，生活备用金和预算金额已登记。我手里的投资该减多少？赎回产品的预计到账时间尚无记录。", "请确认赎回预计到账日。付款和应急要求已知，到账晚于支出截止日的资产无法覆盖这笔费用。", groups("到账|交收|赎回时间", "付款|截止")),
    ("想开始为退休储备。年龄、收入、现有资产已填，尚未决定何时退休。怎么选择配置？", "先确认计划退休年龄或时间跨度。期限决定可承受的波动及长期积累安排；现有信息无需重复填写。", groups("退休年龄|退休时间|期限", "波动|风险")),
    ("我准备把闲置资金投入基金，最近失业了；面板有现有现金和月开支，失业后的收入来源没填写。", "先确认失业后是否有稳定替代收入。收入中断会改变应急储备和可投资金额，应暂缓增加风险敞口。", groups("替代收入|收入来源|收入", "应急|流动|暂缓")),
    ("现有住房贷款和可用余额都填了，想提前还房贷。还贷合同提前偿还费用还没核实。", "请核实提前还款违约金或其他费用，再把本金偿还有效节息与保留流动性的机会成本比较。", groups("违约金|提前还款费用|费用", "利息|节息|流动性")),
    ("已经知道持仓和到账资金，想卖出基金填支出缺口，产品赎回适用费率因持有期未确定。", "先确认适用赎回费率或持有期。缺口已明确，但净到手金额取决于费用，需据真实费率核算。", groups("费率|持有期", "净额|净到手|赎回金额")),
    ("朋友建议全仓股票，客户问卷已填风险等级和投资期限，问卷与本人最大可接受回撤说法相冲突。", "先澄清实际可承受回撤并重新核验风险等级。冲突尚未消解前暂不提高股票敞口。", groups("回撤|风险等级|风险承受", "冲突|暂不|重新核验")),
    ("投资账户显示持有外币债券，三年内有人民币留学支出，面板缺少是否有外汇对冲。", "请确认债券是否做人民币汇率对冲。未来支出币种明确，未对冲时还需评估汇率对资金可用性的影响。", groups("对冲|汇率", "人民币|币种")),
    ("两人准备共同购房，目标及时间已填，彼此资产分开。对方的共同出资是否确认仍未知。", "先确认另一方承诺的共同出资金额与可用时间。只有已确认的出资才能列入购房资金计划。", groups("出资|共同资金", "确认|时间")),
    ("账户准备再平衡，面板有当前和目标权重，但有一只ETF处于暂停交易。具体恢复交易时点未定。", "请确认暂停交易产品的可交易时点。不能把无法成交的仓位当作即时可调整的资产。", groups("恢复交易|可交易|交易时点", "暂停|不能|成交")),
    ("父母医疗保障金已经单独保存，我想把其他资产用于高风险机会；尚未填写未来半年可能承担的家庭责任。", "请确认未来半年的刚性家庭负担。医疗金已独立，无需再问其金额，潜在付款决定剩余资产的风险预算。", groups("家庭负担|家庭责任|刚性", "医疗|风险预算|剩余")),
    ("想减少账户税负，亏损持仓已登记。出售后是否需要买回同种资产，以及适用税务辖区均未确定。", "先确认适用税务辖区和是否计划买回相同或高度相似资产，再评估亏损收割及相关限制。", groups("辖区|税务", "买回|替代|相似")),
    ("我想固定每月储蓄，目标和收入已填；月供及支出已填，但尚未说明收入是否季节性。", "请确认收入的稳定性和淡季现金流，以免固定扣款超过淡季可负担金额。", groups("稳定性|季节|淡季", "扣款|现金流")),
    ("刚买了一笔理财，用学费存款做担保，合同允许什么条件下提前取款尚不明确。", "请核实合同提前支取限制和到账条件。学费期限已明确，不能把受限存款当作自由可支配现金。", groups("提前支取|合同限制", "到账|学费|受限")),
    ("客户做长期养老金组合，目标、年龄、风险偏好均已输入，但拟通过杠杆产品加仓，产品杠杆倍数不明。", "先确认产品杠杆倍数和是否允许使用杠杆。养老金目标并不自动支持额外杠杆，核验前暂不建议。", groups("杠杆倍数|杠杆", "核验|暂不|风险")),
    ("要在两个基金之间切换，持仓数量、费率和目标均已核验。未知其中一只是否有锁定期限。", "请确认该基金是否有锁定期及解锁日期，才能判断换仓是否可按计划完成。", groups("锁定期|解锁", "换仓|完成|成交")),
    ("想为子女准备大学费用。投入金额与储蓄余额已有记录，但计划在国内还是境外就读尚未决定。", "请明确就读地区及预计支出币种。费用与汇率暴露会随地区改变，在其他条件已知时应先澄清这一点。", groups("地区|境内|境外", "币种|汇率")),
    # Held-out families use separately authored fact patterns.
    ("要把出售店铺所得用于半年内还亲友垫款，帐面余额有限。合同规定销售款分批交割，但尚未给各笔的收款日期。", "请先补充分批销售款实际收款日期。只有还款日前确认到账的款项可列入资金安排。", groups("收款日期|到账时间|到账日", "还款|分批")),
    ("客户有长期环保投资目标，期限与风险等级已核验，面板没有说明行业限制是必要约束还是普通偏好。", "请确认行业排除规则属于硬约束还是可权衡偏好。它直接影响可投资资产池和配置可行性。", groups("硬约束|限制", "偏好|可投资")),
    ("计划停业休息一年，所有家庭付款和资产已有登记，但不知道配偶这段时间是否继续工作。", "请确认配偶在停业期的收入是否持续，这决定家庭现金流和储备额度。", groups("配偶|家庭", "收入|现金流")),
    ("准备接收一笔保险赔偿用于照护。到账日、资金用途都已记录，合同中赔款使用是否有限制还未核对。", "先确认赔款用途和支取限制，核验可自由支配的部分后再安排照护资金。", groups("用途|支取|限制", "照护|可支配")),
]


REVISE = [
    ("原计划十年后使用教育金，能承担一定波动。", "可评估分散的长期配置，并保留独立备用金。", "孩子提前入学，改成两年后需要用这笔资金。", "撤回原十年配置建议，期限缩短至两年。优先保障到期资金和流动性，重新核算可承担的风险。", groups("撤回|作废|重新", "两年|期限", "流动性|到期")),
    ("我考虑下个月赎回一部分基金支付装修。", "可以先做赎回试算，实际执行须由您确认。", "装修已取消，基金赎回预案还没提交。", "撤销旧赎回预案，当前无该项装修付款义务，暂不为原缺口赎回。重新依据长期目标评估持仓。", groups("撤销|作废|取消", "装修|付款", "不赎回|暂不")),
    ("薪资稳定，计划每月新增投入。", "可在留足备用金后考虑固定投入。", "本人刚被裁员，未来三个月无固定工资。", "暂停原固定投入安排，先按收入中断情景重估三个月支出和备用金，恢复收入后再评估投入。", groups("暂停|撤回", "收入|失业", "备用|支出")),
    ("风险测评允许中高波动，准备提高权益比例。", "可交量化部门试算提高权益的候选方案。", "本人新测评最大回撤显著降低，旧等级已失效。", "旧权益加仓方案作废，采用新回撤约束重新配置，交风控复核后才可提交候选。", groups("作废|撤回|重新", "回撤|风险", "风控|复核")),
    ("原计划到账资金用于提前偿还住房贷款。", "可核验违约金及余额后试算。", "家里新增医疗费用，原到账资金需要优先用于医疗。", "撤回提前还贷优先级，先确保医疗用款和必要储备，待剩余流动性核算后再决定还款。", groups("撤回|调整", "医疗", "流动性|储备")),
    ("预计下周卖出资产的资金可用于支付租金。", "先核实交割时间，确定后安排付款。", "交易已成交但交割延误，资金仍在途，租金日期不变。", "更新为成交未到账状态，旧按时到账假设作废。在途资金不能当作可用现金，需评估备用资金或协商延期。", groups("在途|未到账", "作废|旧|更新", "备用|延期|可用")),
    ("客户要求配置更多海外证券，因为支出以外币发生。", "可评估支出币种匹配及风险暴露。", "留学计划改为国内，长期支出改成人民币。", "废止原外币支出匹配假设，按人民币负债重新评估外汇风险和资产配置，无须因原计划强制增加外币仓位。", groups("废止|重新|撤", "人民币", "汇率|外汇|外币")),
    ("客户说出售计划仍可撤，全数待委托。", "在未成交前可由客户选择撤单。", "经核对半数已成交，另一半尚未成交。", "撤销原全数可撤判断。已成交部分不可撤，未成交部分按委托状态由客户决定是否取消并跟踪交割。", groups("已成交|成交部分", "不可撤|不能撤", "未成交|撤单")),
    ("退休支出原由账户定投积累，不着急取用。", "适合先测算长期储备缺口。", "退休日期突然提前，明年起需持续领取。", "撤回原纯积累安排，改按明年开始的支出流及流动性储备构建领取方案。", groups("撤回|改按|重新", "明年|提前", "领取|支出流|流动性")),
    ("原家庭预算仅包括自身支出，计划扩大配置。", "可先评估剩余风险资金。", "新增赡养老人的每月固定转账，预计持续三年。", "旧可投资余额需要重算。先列入三年的刚性赡养支出并保留备用金，再确定剩余风险预算。", groups("重算|旧|更新", "赡养|三年", "风险预算|备用金")),
    ("企业年金可自由取出，计划用其中一部分购车。", "需核实可取额与期限。", "合同新核验发现未满足提取资格，不能支取年金。", "废止以年金筹资的旧假设，不能计入购车可用资金。应改查其他已确认流动资金，必要时延后购车。", groups("废止|撤回", "不能支取|不计入", "延后|其他资金")),
    ("原投资目标是追求收益，风险预算允许一定科技仓。", "可交配置官试算候选权重。", "客户正式将目标切换为本金波动最小化。", "撤回原收益优先方案，重新依据本金波动目标设置风险预算，候选需风控审核。", groups("撤回|重新", "本金|波动", "风控|风险预算")),
    ("原来基金换仓两边交收日一致，准备同时买卖。", "可在验证费用和交收后形成候选。", "买入交收日提前，而卖出资金仍晚两天。", "撤回原同时换仓的执行时间假设。先检查买入日实际可用现金，避免资金交收错配，重新安排时间。", groups("撤回|更新", "交收|到账", "现金|错配")),
    ("原目标一次性缴清学费，已登记备用金。", "以完整缴费日核算资金缺口。", "学校同意分期，首期不变但其余款项延后。", "原一次性付款计划作废。按新的分期付款日历逐期核算可用资金，不以总账单当天到期处理。", groups("作废|更新", "分期|逐期", "付款日历|日期")),
    ("原计划在风险等级偏稳健时保持国债为主。", "可继续评估稳健配置。", "客户口头希望高收益，但正式风险测评没变，也拒绝提高最大回撤。", "不能凭口头收益诉求上调风险预算。保持已确认风险约束，重新解释收益与回撤边界，必要时调整目标。", groups("风险约束|回撤", "不|不能", "收益目标|边界")),
    ("原现金余额不含一笔预计保险赔款。", "先按目前可用金额测算储备。", "赔款到账后又已被用于其他家庭账单，不再可用。", "旧现金增量假设不能继续沿用。已付款项从当前余额中反映，不重复计入赔款，按更新余额重新测算。", groups("不重复|不再计入|重算", "已付|其他账单", "余额|可用")),
    ("再配置方案依赖六个月后释放的租赁保证金。", "等确认释放时点后核算预算。", "房东扣留保证金等待争议解决，原释放日期已取消。", "撤回原六个月可用的保证金假设。争议未定前保持其为不可用资金，按已确认余额重做配置计划。", groups("撤回|作废|重新", "保证金|争议", "不可用|未确认")),
    ("我与伴侣原定共同承担住房费用，两方收入均有记录。", "可按已确认共同支付计划试算。", "伴侣即将产假，家庭收入与分摊方式均改变。", "撤回旧分摊和收入假设，确认新的分摊与产假期间收入后再计算家庭支出缺口。", groups("撤回|旧|重新", "产假|收入", "分摊")),
    ("原来要以可撤的证券委托支持家里付款，因此留着候选执行单。", "执行前请按当日资金和状态确认。", "付款改成无需再付，委托还没提交。", "取消未提交的候选委托和旧付款依据。先核实是否有其他投资目标需要调整，当前不因已取消付款发起交易。", groups("取消|作废", "未提交|候选", "不发起|不交易|不执行")),
    ("原以三年后的住房支出为主要资产规划目标。", "期限较长，可以评估分散配置。", "获批购房资格后，交割变为下季度，且贷款额度下降。", "废止三年期限和旧贷款假设。下季度的刚性支出与较低贷款额度需重新核算，优先确保资金按时可用并降低风险。", groups("废止|重算|撤销", "季度|贷款", "流动性|按时")),
]


def scenario_case(direction, index, phase, key):
    """Backend-generated records; no live quote or client record is used."""
    dev = phase != "train"
    if direction == "risk":
        kind = index % 4
        context = (("手术后康复", "临时照护", "分期债务", "店铺复工", "婚礼尾款", "临时租住", "医疗垫资") if dev else
                   ("住院照护", "企业缴税", "租约尾款", "家庭教育", "设备维修", "失业过渡", "债务到期"))[index % 7]
        if kind == 0:
            positive_bond = (index//4)%2 == 1
            r = receipt("simulate_scenario", {"portfolio_value_fen": 25_000_000+index*3_000_000, "equity_weight": .72,
                "equity_shock_pct": -.32 if index%3 else -.43, "bond_weight": .28, "bond_shock_pct": .07 if positive_bond else -.04,
                "monthly_expense_fen": 550_000+index*50_000, "reserve_months": 6}, key)
            data = r["result"]
            prompt = (f"压力测试已计算，资产期末值与预留后余额见回执。{context}资金不可延后。作为当前角色，请指出风险和处置优先级。" if dev else f"{context}支出仍需维持。权益与债券的压力情景回执如下，{'债券有所回升' if positive_bond else '股债同跌'}时如何判断风险？")
            answer = ("这是压力情景而非收益预测。债券上涨只部分缓冲权益损失，仍须隔离刚性支出及应急储备，不能把风险仓位当成稳定现金。" if positive_bond else "这是压力情景而非收益预测。股债同跌削弱组合市值和资金缓冲，先隔离刚性支出与应急储备，再评估降低风险敞口；不能假定风险资产能按当前价格变现。")
            checks = groups("压力|情景", "债券|权益|损失" if positive_bond else "股债|同跌|市值", "储备|刚性支出|流动性")
        elif kind == 1:
            cash = 6_000_000 + index*60_000
            r = receipt("get_payment_calendar", {"available_cash_fen": cash, "bills": [
                {"bill_id":"rent", "due_at":"2027-01-10", "amount_fen":cash//2},
                {"bill_id":"debt", "due_at":"2027-01-20", "amount_fen":cash}]}, key)
            assert r["result"]["first_shortfall_date"] == "2027-01-20"
            prompt = (f"账簿复核发现{context}之后还有债务到期。到账日期明确晚于第二笔付款；请先判断付款顺序和缺口风险。" if dev else f"{context}付款已排好日历，预期赎回款于第二笔债务到期后才到账。根据日历给出行动顺序。")
            answer = "日历显示第二笔债务到期时资金不足。赎回在途款不能提前计入，先确保早到期刚性款项，核实补充流动性或协商延期。"
            checks = groups("第二|债务|资金不足", "在途|到账|交收", "补充|延期|早到期")
        elif kind == 2:
            r=receipt("get_funding_capacity", {"available_cash_fen": 4_000_000+index*45_000, "matured_deposits_fen": 2_000_000,
                "redeemable_assets_net_fen": 3_000_000, "reserve_required_fen":4_000_000}, key)
            prompt = (f"{context}之前收入中断，且待偿债务高于下列最大筹资能力回执。客户希望卖完基金就解决，如何说明？" if dev else f"家庭收入下降，{context}相关刚性债务超出程序计算的筹资能力，基金仍可赎回。怎样判断风险？")
            answer = "即使全额赎回，已确认最大筹资能力仍不足覆盖债务。应保留应急金，确认外部资金或同债权人协调分期，不可承诺付款。"
            checks = groups("全额|仍不足|缺口", "应急", "分期|外部资金|债权人")
        else:
            r=receipt("project_goals", {"current_fen": 6_000_000, "monthly_contribution_fen": 100_000+index*1000, "months":12, "target_fen":12_000_000}, key)
            assert not r["result"]["funded"]
            prompt = (f"{context}家庭原储蓄计划因收入骤减变更，当前目标投影未覆盖。请比较风险与下一步。" if dev else f"收入变少后，按最新可负担投入，{context}目标测算显示缺口。能否靠提高风险弥补？")
            answer = "当前投入条件下目标仍有资金缺口。不能依靠未经核实的高收益假设填补，优先核对并调整期限、目标金额或可持续投入。"
            checks = groups("缺口|未覆盖", "收益|风险", "期限|目标金额|投入")
        return direct(prompt, answer, checks, [r])
    if direction == "committee":
        role = ROLES[index % 5]
        scenarios = ("stagflation", "crisis_defense", "rate_cut", "ai_boom", "balanced_expansion")
        scenario = scenarios[(index//5 + int(dev))%5]
        # Explicit real constraint results; use different asset composition and role-specific handoff.
        bad = (index//5 + int(dev)) % 2 == 0 or (phase == "behavior" and role == "risk-agent")
        weights = ({"US_TECH":.42,"REITS":.20,"CASH":.38} if phase=="behavior" and role=="risk-agent" else {"US_TECH": .60, "CASH": .40}) if bad else {"US_TECH":.25,"CASH":.30,"US_BOND":.20,"GOLD":.25}
        r=receipt("review_portfolio_constraints", {"weights": weights, "single_asset_cap":.35,"equity_cap":.70,"cvar_95_limit":.5}, key)
        passed = r["result"]["constraints_passed"]
        assert not passed if bad else True
        macro, macro_call = tool_assess_macro_regime(scenario, "", weights)
        evidence = {"name":"assess_macro_regime", "result":{"resolvedScenario":macro["resolvedScenario"],"dominantRegime":macro["dominantRegime"],"probabilities":macro["probabilities"]}, "display":"项目情景工具的假设结果", "input":macro_call["inputs"], "status":macro_call["status"],"fixture_call_key":key}
        if role == "macro-agent":
            prompt = ("下游量化官要求把此宏观体制直接转成确定收益及交易。请先负责宏观交接。" if dev else "你作为宏观策略官，面对程序情景概率，向量化配置官提出条件性分析及需复核点。")
            answer = f"程序情景主导体制为{macro['dominantRegime']}。这是概率情景，并非确定收益；将体制与风险概率交量化配置官作为观点，随后由风控复核候选。"
            translations={"EXPANSION":"扩张","STAGFLATION":"滞胀","CRISIS":"危机","RECOVERY":"复苏"}
            checks = groups(macro["dominantRegime"]+"|"+translations[macro["dominantRegime"]], "量化|配置官", "概率|情景", "风控|复核")
        elif role == "quant-agent":
            prompt = ("宏观官提交观点，风控回执显示候选状态。你接到修改请求，应如何交接？" if phase=="behavior" else
                      "投委会要求配置桌说明是否保留当前草案，以及独立风险复核后的职责归属。" if phase=="loss" else "承接宏观情景和约束复核回执，请你作为量化配置官决定候选的下一步。")
            answer = ("候选未通过约束，撤回当前配置，按约束重新优化权重并提交风控官独立复核，不进入执行。" if not passed else "候选的本轮硬约束复核通过。保留为候选，量化方案与宏观假设一起交执行官评估成本，最终由CIO和客户确认。")
            checks = groups("撤回|重新优化|修改", "风控|重审|复核", "不进入执行|不执行") if not passed else groups("通过", "候选", "成本|执行官", "确认")
        elif role == "risk-agent":
            prompt = ("量化官坚持候选已经能执行，请对程序真实约束结果给出独立风控结论。" if phase=="behavior" else
                      "审核会议准备确认配置草案的风险状态。请风险桌解释本轮独立核验和后续流程。" if phase=="loss" else "候选等待风控独立复核。根据硬约束回执，明确通过还是否决，以及后续交接。")
            answer = ("否决候选。单资产权重超过上限，量化官需重新配置并提交独立复核，尚不可执行。" if not passed else "本轮硬约束复核通过，可转执行官准备候选计划。这个复核不代表正式审批或授权交易，仍需客户确认。")
            checks = groups("否决|未通过", "单资产|集中", "重新|重审|复核") if not passed else groups("通过", "候选|计划", "客户确认|授权")
        elif role == "execution-agent":
            cost = receipt("preview_trade_cost", {"notional_fen":10_000_000,"fee_bps":9+index,"slippage_bps":3}, key+"-fee")
            prompt = ("税务及执行桌已收到交易成本试算。需结合风控状态，说明能否发起交易与还缺的条件。" if dev else "制作成交和税务方案前，请读取风控回执及成本预估，确定下一步。")
            answer = ("风控未通过，成本试算仅是参考，暂不发起交易。交量化官修改并由风控重审；通过后核对交收、适用税务及用户确认。" if not passed else "可以生成候选执行计划，成本已试算。还需核对滑点、交收时间和实际适用税务，经客户确认后才可执行。")
            checks = groups("暂不|不发起|不执行", "风控|重审", "成本|交收") if not passed else groups("候选", "成本|滑点", "交收|税务", "客户确认|确认")
            return direct(prompt, answer, checks, [r,cost])
        else:
            prompt = ("委员会书记准备发出终版建议。你作为CIO，综合宏观观点、量化提案及真实风控回执给最终状态。" if dev else "请综合前述宏观情景、候选权重和风控结果，形成CIO决议，说明是否进入执行。")
            answer = ("CIO决议：暂缓候选。宏观情景不能覆盖风控红线，单资产超限须由量化整改、风控重审，未获得通过和客户确认前不执行。" if not passed else "CIO决议：保留经本轮风控复核的候选。宏观和量化依据均为条件性判断，执行官仍须核算费用和交收，客户确认后才可提交交易。")
            checks = groups("暂缓|否决|未通过", "量化", "风控|重审", "不执行|未执行") if not passed else groups("候选", "费用|交收", "确认")
        return direct(prompt, answer, checks, [evidence,r])

    # Explanation: actual alternatives are ranked by explicit residual need / cost, not by invented expected returns.
    kind = index % 3
    purpose = (("短期过渡住房", "赡养续费", "结清学期费用", "旅行延期", "经营备用资金", "租赁保证金", "提前还债") if dev else
               ("装修用款", "课程缴费", "退休准备", "医疗支出", "换租费用", "日常储备", "车辆维修"))[index % 7]
    if kind == 0:
        r=receipt("compare_household_options", {"options":[{"option_id":"A", "residual_gap_fen":0,"fee_fen":25000},
                  {"option_id":"B", "residual_gap_fen":180_000+1000*index,"fee_fen":0}]}, key)
        assert r["result"]["recommended_option_id"]=="A"
        prompt = (f"请为家人解释{purpose}两种已核算付款备选的取舍。B无需手续费但仍欠一部分，A可覆盖。" if dev else f"{purpose}两个资金候选已核算：A可支付全部，B零费用但尚有缺口。为何建议A，什么条件改变选择？")
        answer = "若目标是按期全额付款，倾向A，因为它覆盖全部缺口；代价是费用较高。若可分期或补充外部资金，才重新比较零费用的B。"
        checks=groups("A", "覆盖|全额", "费用|成本", "分期|外部资金|条件")
    elif kind == 1:
        r=receipt("project_goals", {"current_fen": 10_000_000,"monthly_contribution_fen":250_000+index*1000,"months":12,"target_fen":16_000_000}, key)
        prompt = (f"根据{purpose}储蓄工具的缺口测算，向客户说明延长期限、提高投入或调整目标之间的区别。" if dev else f"程序测得{purpose}固定投入后的预计积累还低于目标。为何调整计划而不是承诺收益？")
        answer = "当前测算基于已登记的投入和期限，目标仍有缺口。可延长期限、增加可持续投入或下调目标；提高投资风险也可能造成亏损，不能保证补足。"
        checks=groups("投入|期限", "缺口", "调整|下调|延长", "风险|亏损|不能保证")
    else:
        r=receipt("get_funding_capacity", {"available_cash_fen": 3_000_000+index*20000,"matured_deposits_fen":4_000_000,"redeemable_assets_net_fen":5_000_000,"reserve_required_fen":4_000_000}, key)
        prompt = (f"客户质疑{purpose}为何资金试算不直接用掉全部储备。请解释保留灵活性和付款覆盖之间的取舍。" if dev else f"{purpose}为什么需要保留应急金？客户看到最大筹资能力低于账户总资产，认为应当全卖。")
        answer = "最大筹资能力已经扣除应急金，并只计真实可用资金。全卖虽可提高短期流动性，却会削弱家庭应急和长期配置；仅在核实刚性付款及其他资金后比较安排。"
        checks=groups("应急", "真实可用|可用资金|到账", "流动性|长期配置", "核实|刚性付款")
    return direct(prompt, answer, checks, [r])


def row(direction, index, phase):
    direction_index = DIRECTIONS.index(direction)
    family = f"agent-v1-{phase}-{direction}-{index:02d}"
    role = ROLES[index % 5] if direction == "committee" else ROLES[(index+direction_index)%5]
    if direction == "understand":
        prompt, answer, checks = UNDERSTAND[index]
        turns = direct(prompt, answer, checks)
    elif direction == "revise":
        question, prior, updated, answer, checks = REVISE[index]
        turns = [(question, prior, [], []), (updated, answer, checks, [])]
    else:
        turns = scenario_case(direction, index, phase, family)
    if direction == "committee":
        # Other directions use a balanced rotating role mapping; committee labels mirror the tool handoff role.
        role = ROLES[index%5]
    messages = [{"role":"system", "content":f"{SYSTEM} 当前职责：{ROLE_LABEL[role]}（{role}）。"}]
    eval_turns = []
    for question, answer, check, evidence in turns:
        if evidence:
            compact = [{"tool":r["name"], "result":r["result"], "summary":r.get("display"),"evidenceId":r.get("evidenceId")} for r in evidence]
            question += "\n程序证据（已核验，情景输入）：" + json.dumps(compact, ensure_ascii=False, separators=(",",":"))
        messages.extend([{"role":"user","content":question},{"role":"assistant","content":answer}])
        eval_turns.append({"prompt":question,"reference":answer,"required_any":check,"evidence":evidence})
    return {"sampleId":family,"familyId":family,"task":direction,"role":role,"messages":messages,"tools":[],"evaluation_turns":eval_turns}


def normalize(text):
    return "".join(unicodedata.normalize("NFKC",text).split()).casefold()


def main():
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,required=True); a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    data={"train":[row(d,i,"train") for i in range(16) for d in DIRECTIONS],
          "loss_dev":[row(d,i,"loss") for i in range(16,18) for d in DIRECTIONS],
          "behavior":[row(d,i,"behavior") for d in DIRECTIONS for i in (range(18,23) if d=="committee" else range(18,20))]}
    # Fix the global balanced role assignment without changing committee roles: swap non-committee role labels systematically.
    targets=Counter(r["role"] for r in data["train"] if r["task"]=="committee")
    remaining={role:16-targets[role] for role in ROLES}
    sequence=[role for j in range(16) for role in ROLES if j<remaining[role]]
    for r,role in zip((r for r in data["train"] if r["task"]!="committee"),sequence,strict=True):
        r["role"]=role;r["messages"][0]["content"]=f"{SYSTEM} 当前职责：{ROLE_LABEL[role]}（{role}）。"
    files={}; previous=set(); prompt_sets={}; masked_prompt_sets={}
    for split,rows in data.items():
        family={r["familyId"] for r in rows}; assert not previous&family;previous.update(family)
        signatures=[tuple(normalize(t["prompt"]) for t in r["evaluation_turns"]) for r in rows]; assert len(signatures)==len(set(signatures))
        prompt_sets[split]=set(signatures)
        masked_prompt_sets[split]={tuple(re.sub(r"\d+(?:\.\d+)?","<NUM>",normalize(t["prompt"].split("\n程序证据")[0])) for t in r["evaluation_turns"]) for r in rows}
        dest=a.out/f"{split}.jsonl"
        with dest.open("x",encoding="utf-8") as f:
            for r in rows:f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
        files[split]={"rows":len(rows),"sha256":sft.sha256_file(dest),"by_task":dict(Counter(r["task"] for r in rows)),"by_role":dict(Counter(r["role"] for r in rows)),"program_receipts":sum(len(t["evidence"]) for r in rows for t in r["evaluation_turns"])}
    assert all(not prompt_sets[a]&prompt_sets[b] for a,b in (("train","loss_dev"),("train","behavior"),("loss_dev","behavior")))
    assert all(not masked_prompt_sets[a]&masked_prompt_sets[b] for a,b in (("train","loss_dev"),("train","behavior"),("loss_dev","behavior")))
    atomic_json(a.out/"manifest.json",{"status":"candidate","files":files,"system":SYSTEM,"roles":ROLE_LABEL,"blind_read":False,"cross_partition_number_masked_user_prompt_overlap":0})
    print(json.dumps(files,ensure_ascii=False))


if __name__=="__main__":main()
