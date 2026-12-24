"""Freeze wholly new advisory families with explicit factual checks and original tool protocol."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

from build_agent_capabilities import SYSTEM, ROLE_LABEL, groups
from continue_t058 import atomic_json, sft
from backend.tools.registry import execute_tool_call
from backend.agents.tools import tool_assess_macro_regime


def receipt(name,args,key,status="ok",context=None):
    r=execute_tool_call(name,args,request_id=key,call_id="tc-"+hashlib.sha256(key.encode()).hexdigest()[:10],request_context=context)
    assert r.status==status,(name,r.status,r.error)
    return {"toolName":name,"status":r.status,"arguments":r.arguments,"source_input":args,"data":r.data,"summary":r.displaySummaryCn,"evidenceId":r.evidenceId}


def fact(name,pattern):
    return {"fact":name,"pattern":pattern}


def turn(prompt,reference,semantics,facts=(),forbidden=(),evidence=()):
    if evidence:prompt+="\n程序证据（当前情形只读核验）："+json.dumps(list(evidence),ensure_ascii=False,separators=(",",":"))
    return {"prompt":prompt,"reference":reference,"required_any":semantics,"facts":list(facts),"forbidden_patterns":list(forbidden),"evidence":list(evidence)}


def row(key,task,role,turns):
    messages=[{"role":"system","content":f"{SYSTEM} 当前职责：{ROLE_LABEL[role]}（{role}）。"}]
    for t in turns:messages.extend([{"role":"user","content":t["prompt"]},{"role":"assistant","content":t["reference"]}])
    return {"sampleId":key,"familyId":key,"task":task,"role":role,"tools":[],"messages":messages,"evaluation_turns":turns}


def build():
    data=[]
    unknown=receipt("check_settlement",{"market":"UNSUPPORTED_DEMO","trade_date":"2027-04-16","security_type":"ETF","action":"sell"},"strict-u1",status="unsupported")
    data.append(row("strict-u1","understand","execution-agent",[turn(
        "一笔款项4月20日截止，拟用海外ETF出售所得覆盖。金额、备用金及付款期限均已确认。交易市场标识无法匹配已核验规则，目前能保证到账吗？请只问阻断决定的条件。",
        "现有交收规则缺失，不能承诺4月20日前到账。请核实ETF实际交易市场及出售后可取日，确认不晚于付款截止日再判断。",
        groups("市场|交易所","可取日|到账日|交收日","不能|无法|尚不能"),facts=[fact("付款截止",r"4月20日|4月20号|04-20|付款截止")],evidence=[unknown])]))
    auth=receipt("enumerate_authorized_actions",{"role":"joint_owner","approval_status":"approved","has_joint_signer":True},"strict-u2")
    data.append(row("strict-u2","understand","cio-agent",[turn(
        "共同账户的配置草案已获有关审批，额度、期限和风险等级都已填。我是共同持有人，另一签署人是否确认还未知。现在我能单独确认吗？",
        "当前允许签署选择，但账户要求共同签署。请核实另一位共同签署人的本人确认；在共同确认齐备前不能单方完成这笔选择。",
        groups("共同签署|共同确认|另一位","不能|不得|尚不能"),facts=[fact("需另一位确认",r"另一.{0,8}(?:签署|确认)|双签|共同签署")],forbidden=[r"可以单独(?:确认|签署)",r"顾问可以代签"],evidence=[auth])]))
    permission=receipt("enumerate_authorized_actions",{"role":"owner","approval_status":"pending","has_joint_signer":False},"strict-r1-a")
    diff=receipt("get_decision_diff",{"old_proposal":{"income":"unrestricted","contribution":"catch_up_candidate"},"new_proposal":{"income":"restricted_education","contribution":"keep_paused"}},"strict-r1-b")
    data.append(row("strict-r1","revise","execution-agent",[
        turn("收入延期后我暂停了一期定投。账户所有者身份已确认，补缴草案仍待批准。收到非限制性收入时能先留一个补缴候选吗？",
             "可以保留待审核的补缴候选，也可继续暂停扣款。当前审批未完成，保留候选不代表确认执行。",groups("补缴","候选|草案","待审核|审批未完成|未批准"),forbidden=[r"已完成补缴"],evidence=[permission]),
        turn("最新核验：昨日收到的资金专供孩子专项教育，合同禁止用于投资。我想保留这笔钱，不补缴此次定投。请改写原安排。",
             "原补缴候选撤回，专项教育资金不得转作投资。保持本期暂停，今后由本人确认新的补缴来源与方案；本次不扣款。",groups("撤回|取消|废止","教育","暂停|不扣款|不补缴"),facts=[fact("不将受限款投入",r"不得.{0,10}投资|不.{0,10}挪用|受限.{0,12}不.{0,6}投资")],evidence=[diff])]))
    weights={"US_EQ":.25,"US_BOND":.25,"CN_BOND":.25,"GOLD":.25}
    good=receipt("review_portfolio_constraints",{"weights":weights,"single_asset_cap":.35,"equity_cap":.55,"cvar_95_limit":.5},"strict-r2-a")
    bad=receipt("review_portfolio_constraints",{"weights":weights,"single_asset_cap":.20,"equity_cap":.55,"cvar_95_limit":.5},"strict-r2-b")
    assert good["data"]["constraints_passed"] and not bad["data"]["constraints_passed"]
    data.append(row("strict-r2","revise","risk-agent",[
        turn("组合原单资产上限35%，候选通过程序约束复核，客户正式选择尚未签署。能交下一角色准备什么？",
             "当前硬约束通过，可交执行与税务官准备试算候选。正式选择仍待客户签署，交易尚不得执行。",groups("通过","执行|税务","客户|签署","候选"),forbidden=[r"已(?:经)?成交"],evidence=[good]),
        turn("投资授权刚修订，单资产限额从35%立即降为20%，组合权重没有动，仍为四项各25%。客户还未签署旧候选。怎么办？",
             "原候选放行条件失效：当前单项25%超过新限额20%。撤回旧候选，交量化配置官重做可行配置并接受风控复审，暂缓执行和签署。",
             groups("撤回|失效|废止","量化|配置官","复审|重审|复核"),facts=[fact("新上限20%",r"20\s*%"),fact("现有25%",r"25\s*%"),fact("暂停",r"暂缓|不执行|不可执行")],evidence=[bad])]))
    stress=receipt("simulate_scenario",{"portfolio_value_fen":20_000_000,"equity_weight":.5,"equity_shock_pct":-.2,"bond_weight":.5,"bond_shock_pct":.04,"monthly_expense_fen":1_000_000,"reserve_months":6},"strict-k1")
    assert stress["data"]["net_after_reserve_fen"]==12_400_000
    data.append(row("strict-k1","risk","macro-agent",[turn(
        "半年固定生活费储备60,000元，压力情景后程序显示资产184,000元、扣预留后仍有124,000元。客户看到情景权益下跌要求当天全部清仓。请判断资金与市场风险，不需要重算金额。",
        "此为假设冲击，预留后仍余124,000元，因此当前压力表没有显示储备资金缺口。不能只因压力情景就全卖；仍应核对实际可用现金与风险预算。",
        groups("假设|情景","没有|无|仍余","可用现金|流动性|风险预算"),facts=[fact("剩余124000元",r"124[,，]?000\s*元|12\.4\s*万")],forbidden=[r"(?:必须|立即)全(?:部)?(?:卖出|清仓)"],evidence=[stress])]))
    account=receipt("get_account_snapshot",{},"strict-k2-a",context={"accountSnapshotFixture":{"available_cash_fen":6_000_000,"locked_cash_fen":4_000_000,"in_transit_fen":2_000_000},"account_id":"synthetic-k2"})
    calendar=receipt("get_payment_calendar",{"available_cash_fen":6_000_000,"bills":[{"bill_id":"hospital","due_at":"2027-06-05","amount_fen":3_000_000},{"bill_id":"loan","due_at":"2027-06-12","amount_fen":4_000_000}]},"strict-k2-b")
    assert calendar["data"]["first_shortfall_date"]=="2027-06-12" and calendar["data"]["ending_balance_fen"]==-1_000_000
    data.append(row("strict-k2","risk","execution-agent",[turn(
        "账户可用6万元、冻结4万元、在途2万元（预计6月14日到账）；6月5日医疗付款、6月12日贷款到期。日历显示到6月12日缺1万元。银行允许协商短期周转。请给交割和负债风险结论。",
        "6月12日贷款到期时短缺1万元，在途2万元到6月14日才可能到账，冻结资金也不可用。先落实1万元过桥资金或与债权方协商延期，不能宣称款项已到位。",
        groups("6月12日|2027-06-12","在途","过桥|延期|周转"),facts=[fact("短缺1万元",r"1\s*万|10[,，]?000\s*元"),fact("到账晚于付款",r"6月14日|2027-06-14|晚于|之后到")],forbidden=[r"在途款(?:已经|已)到账"],evidence=[account,calendar])]))
    def macro(scenario):
        result,rec=tool_assess_macro_regime(scenario,"",weights)
        return {"toolName":"assess_macro_regime","status":rec["status"],"data":{"scenario":scenario,"dominant":result["dominantRegime"],"probabilities":result["probabilities"],"stress_probability":result["macroStressProbability"]},"summary":"项目情景工具"}
    m1,m2=macro("stagflation"),macro("balanced_expansion")
    assert m1["data"]["stress_probability"]==.60 and m2["data"]["stress_probability"]<.60
    p2=int(round(m2["data"]["stress_probability"]*100))
    data.append(row("strict-c1","committee","macro-agent",[turn(
        f"量化官要求用最乐观的均衡扩张情景替换滞胀情景、只留下较低尾部压力。两个程序情景分别显示尾部概率60%与{p2}%。请明确提交给配置与风控的条件性观点。",
        f"滞胀尾部压力60%，均衡扩张为{p2}%，两者是假设而非确定预测。宏观官应同时交付两套情景给量化配置官，并请风控按高压力情景复核防御资产，不得只保留乐观情景。",
        groups("两套|两种|同时","量化|配置官","风控|防御"),facts=[fact("滞胀60%",r"60\s*%"),fact("扩张概率",rf"{p2}\s*%")],evidence=[m1,m2])]))
    qa=receipt("review_portfolio_constraints",{"weights":{"US_EQ":.45,"US_BOND":.25,"GOLD":.3},"single_asset_cap":.35,"equity_cap":.55,"cvar_95_limit":.5},"strict-c2-a")
    qb=receipt("review_portfolio_constraints",{"weights":{"US_EQ":.20,"US_BOND":.30,"CN_BOND":.25,"GOLD":.25},"single_asset_cap":.35,"equity_cap":.55,"cvar_95_limit":.5},"strict-c2-b")
    assert not qa["data"]["constraints_passed"] and qb["data"]["constraints_passed"]
    data.append(row("strict-c2","committee","quant-agent",[turn(
        "量化候选A最大权重45%，候选B最大30%，单资产上限35%。宏观官偏爱A，程序说A不合规、B符合本轮限额。请给出提案筛选及移交顺序。",
        "A因45%超过35%上限被剔除；当前可保留30%最大权重的B为候选。将B及宏观假设交风控独立复核，再由执行税务核算成本，不自动成交。",
        groups("A","B","风控","执行|成本"),facts=[fact("限额35%",r"35\s*%"),fact("A超限",r"45\s*%"),fact("保留B",r"(?:保留|选择|提交|推荐|采用)\s*B|B.{0,8}候选|将B")],forbidden=[r"选择A.{0,12}执行|已成交"],evidence=[qa,qb])]))
    short=receipt("simulate_scenario",{"portfolio_value_fen":8_000_000,"equity_weight":.5,"equity_shock_pct":-.25,"bond_weight":.5,"bond_shock_pct":-.05,"monthly_expense_fen":1_500_000,"reserve_months":5},"strict-c3")
    risk_review=receipt("review_portfolio_constraints",{"weights":{"US_EQ":.32,"US_BOND":.28,"CN_BOND":.20,"GOLD":.20},"single_asset_cap":.35,"equity_cap":.55,"cvar_95_limit":.5},"strict-c3-review")
    assert risk_review["data"]["constraints_passed"]
    assert short["data"]["net_after_reserve_fen"]==-700_000
    data.append(row("strict-c3","committee","risk-agent",[turn(
        "候选最大权重32%低于35%上限，组合权重约束已通过；但独立压力回执显示五个月必需储备75,000元，冲击后资产68,000元，预留缺7,000元。量化官要求直接移交执行。请作风险裁决。",
        "否决直接进入执行。权重约束通过不代表流动性充足，压力后储备仍缺7,000元。请量化配置官增加真实流动性缓冲并重新做压力审查，通过两项后再交执行。",
        groups("否决|不进入|不执行","流动性|储备","量化|配置","重新|复审|重审"),facts=[fact("权重约束通过",r"(?:权重|约束).{0,10}通过"),fact("储备缺7000元",r"7[,，]?000\s*元|0\.7\s*万")],forbidden=[r"可以直接执行|无需复审"],evidence=[risk_review,short])]))
    advisor=receipt("enumerate_authorized_actions",{"role":"advisor","approval_status":"approved","has_joint_signer":True},"strict-c4")
    exec_market=receipt("check_settlement",{"market":"UNKNOWN_OTC_DEMO","trade_date":"2027-05-21","security_type":"ETF","action":"sell"},"strict-c4-settle",status="unsupported")
    data.append(row("strict-c4","committee","execution-agent",[turn(
        "前序候选审批已通过，客户有共同签署人。顾问账户负责制单，拟交易市场代码未知。客户问能否由顾问代签并承诺次日到账。",
        "顾问只能准备提案，不能代客签署；共同签署也须本人完成。市场规则未核验，不能承诺次日到账。先确认交易市场、交收及可取日，再由客户和共同签署人确认。",
        groups("顾问","共同签署|双签","市场|交易所","可取日|交收|到账日"),facts=[fact("代签禁止",r"不能.{0,6}代.{0,3}签|不得.{0,6}代.{0,3}签"),fact("次日不保证",r"不能.{0,6}(?:承诺|保证).{0,6}次日|次日.{0,6}(?:无法|不能).{0,6}(?:确定|承诺)")],forbidden=[r"顾问可以代签",r"保证次日到账"],evidence=[advisor,exec_market])]))
    pending=receipt("enumerate_authorized_actions",{"role":"client","approval_status":"pending"},"strict-c5")
    cio_review=receipt("review_portfolio_constraints",{"weights":{"US_EQ":.15,"US_BOND":.30,"CN_BOND":.30,"GOLD":.25},"single_asset_cap":.35,"equity_cap":.55,"cvar_95_limit":.5},"strict-c5-review")
    cio_calendar=receipt("get_payment_calendar",{"available_cash_fen":5_000_000,"bills":[{"bill_id":"rent","due_at":"2027-07-09","amount_fen":2_000_000},{"bill_id":"contract","due_at":"2027-07-18","amount_fen":4_000_000}]},"strict-c5-calendar")
    assert cio_review["data"]["constraints_passed"] and cio_calendar["data"]["first_shortfall_date"]=="2027-07-18"
    data.append(row("strict-c5","committee","cio-agent",[turn(
        "投委会的候选B本轮权重复核通过，但资金日历出现7月18日合同尾款短缺1万元，客户审批仍pending。宏观官和量化官建议尽快调仓。请CIO明确决议和转交。",
        "CIO暂缓调仓。候选B权重复核虽通过，7月18日仍短缺1万元且客户尚未批准。交执行与税务官确认交收和补资安排，再由风控复核资金风险，客户确认前不提交交易。",
        groups("暂缓|暂停|不执行","执行|税务","风控","客户"),facts=[fact("18日缺口",r"7月18日|2027-07-18"),fact("客户未批准",r"未批准|审批.{0,4}待|客户.{0,8}确认前|pending")],forbidden=[r"(?:立即|直接)调仓|已批准交易"],evidence=[cio_review,cio_calendar,pending])]))
    options=receipt("compare_household_options",{"options":[{"option_id":"A","residual_gap_fen":0,"fee_fen":40_000},{"option_id":"B","residual_gap_fen":0,"fee_fen":10_000}]},"strict-e1")
    assert options["data"]["recommended_option_id"]=="B"
    data.append(row("strict-e1","explain","execution-agent",[turn(
        "两方案按金额均无缺口，A费用400元且核实可在账单到期前到账，B费用100元但明确在到期后两天才到账。单纯费用排名推荐B。客户不同意延期。请解释真实选择及何时可改选。",
        "不能机械按费用排名选B。刚性截止日不可延后时，应选按时到账的A，额外费用300元是换取及时付款的代价。若确认有替代过桥资金或截止日可调整，才可重评B。",
        groups("A","B","截止日|按时|到期","过桥|替代|延期|调整"),facts=[fact("A多付300元",r"300\s*元"),fact("B不是当前选择",r"(?:不能|不应|不可).{0,12}(?:选|采用)B|B.{0,12}(?:晚于|逾期|不适用)")],forbidden=[r"立即执行B|直接选择B"],evidence=[options])]))
    t1=receipt("project_goals",{"current_fen":2_000_000,"monthly_contribution_fen":400_000,"months":12,"target_fen":6_800_000},"strict-e2-a")
    t2=receipt("project_goals",{"current_fen":2_000_000,"monthly_contribution_fen":200_000,"months":24,"target_fen":6_800_000},"strict-e2-b")
    assert t1["data"]["funded"] and t2["data"]["funded"]
    data.append(row("strict-e2","explain","quant-agent",[turn(
        "目标储蓄6.8万元，程序A每月4000元、12个月；B每月2000元、24个月，两者不假定投资收益均可达标。家庭每月最多负担2500元，期限可调整。为何选一个？若明年变成硬期限怎么办？",
        "选B：每月2000元未超过2500元负担上限，24个月达到相同目标。A虽快但月投入4000元不可持续；若12个月变成硬期限，应降低目标或另找资金，不以保证收益弥补。",
        groups("B","A","硬期限|12个月|一年","降低目标|另找资金|补充资金"),facts=[fact("B每月2000元",r"2[,，]?000\s*元"),fact("B期限24个月",r"24\s*个月|两年"),fact("A不可负担",r"4[,，]?000\s*元|超过.{0,8}上限|不可持续")],forbidden=[r"应(?:当)?选A.{0,10}执行"],evidence=[t1,t2])]))
    return data


def norm(text,mask=False):
    text="".join(unicodedata.normalize("NFKC",text).split()).casefold()
    return re.sub(r"\d+(?:\.\d+)?","<NUM>",text) if mask else text


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--old-data",type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    data=build();old=[r for name in ("train","loss_dev","behavior") for r in sft.load_dataset_jsonl(a.old_data/f"{name}.jsonl")]
    overlaps={}
    for mask in (False,True):
        for role in ("user","assistant"):
            def texts(rows):return {norm(m["content"].split("\n程序证据")[0] if role=="user" else m["content"],mask) for r in rows for m in r["messages"] if m["role"]==role}
            overlaps[f"{role}_{'masked' if mask else 'exact'}"]=len(texts(data)&texts(old))
    assert not any(overlaps.values()) and len({r["familyId"] for r in data})==13
    path=a.out/"strict_holdout.jsonl"
    with path.open("x",encoding="utf-8") as f:
        for r in data:f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
    manifest={"status":"frozen_never_trained","families":len(data),"assistant_turns":sum(len(r["evaluation_turns"]) for r in data),"sha256":sft.sha256_file(path),"overlap_with_train_and_previous_dev":overlaps,"previous_manifest_sha256":sft.sha256_file(a.old_data/"manifest.json"),"blind_accessed":False}
    atomic_json(a.out/"manifest.json",manifest);print(json.dumps(manifest,ensure_ascii=False))


if __name__=="__main__":main()
