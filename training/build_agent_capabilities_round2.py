"""Freeze the second five-capability curriculum and shared order for both continuations."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import real_gpu_sft as sft
from continue_t058 import ORIGINAL_TRAIN, REPAIRED_TRAIN, atomic_json, ordered_v2, read_json
from train_tool_specialization import STARTER_RUN
from build_agent_capabilities import ROLES, ROLE_LABEL

SEED = 20261229
SYSTEM = "你在曜金智投团队中负责{role}。读取客户逐轮确认的条件和核算记录，给中文建议。指出需撤回的提案、仍有效的条件、责任人、可行的下一步。只有真实回执能证明成交，只有客户确认才能授权执行。"

# Each tuple records a distinct history, status change, and desired response.
REVISIONS = [
    (
        "月底的护理院押金18000元，账户可动用23000元，先准备18000元货基赎回清单。",
        "可列为待核对的赎回方案，交易前需本人确认金额及交收。",
        "护理院已经取消入住，家属未确认赎回，也没有任何委托编号。",
        "押金需求已消失，删除待确认的18000元赎回清单。资金原本的持有状态不变；不存在需要撤销的证券委托。",
    ),
    (
        "货款52000元，原定20日到期，拟从21日到期的存单筹集。",
        "存单在付款期之后到期，需确认能否延付或另找按期款项。",
        "对方接受延期到25日，银行回执写明21日到期本金52000元，未发起转账。",
        "重新启用存单到期路径，它先于25日货款期限。核实到账和付款指令后请你确认，当前仍没有转账。",
    ),
    (
        "装修尾款50000元，现有可用余额10000元，拟卖两笔债基筹资。",
        "将40000元缺口作为净到账目标，先核实两笔赎回的净额和日期。",
        "银行确认收到亲属赠与40000元，赎回两笔都尚未提交。",
        "现存现金与已到账赠与合计足额，取消两笔拟议赎回。仍应核对付款收款人及授权，到账资金本身已确认。",
    ),
    (
        "客户确认卖出价值25000元的资产缴租，执行桌等待委托编号。",
        "等待真实报单回执，不能提前记入现金。",
        "交易回执显示10000元已成交待交收，15000元挂单；租约刚取消。",
        "立即停止未成交的15000元部分并请执行桌按规则申请撤单，核实撤单结果。已成交的一万元须等待交收，不能当作可撤回订单；原缴租用途取消后再请客户选择资金去向。",
    ),
    (
        "明日交8000元住宿定金，有6900元可动用现金，拟卖证券补齐。",
        "尚差1100元，只能把明日之前能净到账的资产列入候选。",
        "住宿方将定金改成6800元，现金仍是6900元，证券预览没有报单。",
        "改用现有可用现金且本次无需卖出证券，剩余100元为可用余额。旧补缺方案失效，待你确认收款信息和定金后安排。",
    ),
    (
        "预定缴费期限是下月五号，赎回路线上显示预计三号到账。",
        "三号到账可列入候选，但等待期限和净到手金额确认。",
        "学校把截止日提前到本月28日，产品预计三号到账不变，计划还没有执行。",
        "撤下原赎回作为本次缴费来源。它无法在28日前到账，需核实现有现金或另外可按期到账资金，原资产可以保留。",
    ),
    (
        "本季度预计有奖金30000元，目标是用它补保费，当前仅有工资到账。",
        "奖金未入账，暂按条件性收入估计，保费不能据此视为足额。",
        "公司正式通知取消发放，保费期限与应急金要求都不变。",
        "从本期保费资金方案剔除全部奖金预期；期限和应急金底线继续适用。请核实其他实际可用来源和保费剩余缺口。",
    ),
    (
        "下周转给供应商14000元，用户授权的是账户甲，正在准备支付。",
        "仅在甲账户内核对收款户名和金额，备好待提交支付单。",
        "付款对象更换了银行账号，甲账户还未提交任何付款。",
        "清除原收款账号对应的待付款单。请通过约定渠道重新核验对方账号，确认新付款要素后才能恢复提交。",
    ),
    (
        "债券调仓计划甲卖出800份、买入600份乙，投资目标未改变。",
        "按待执行草案记录两边指令及复核条件。",
        "券商回执只有甲已成交300份，甲剩余500份未成交，乙尚未提交；客户不再调仓。",
        "对甲剩余500份申请撤单并核实结果，不提交乙的买单。已成交300份按交收记录处理；当前持仓待更新，不能假定整笔调仓已完成。",
    ),
    (
        "预计提前偿还车贷20000元，银行目前费率未确定，先准备试算。",
        "待确认收费和节息后比较提前还款与保留资金。",
        "合同经理确认本季度暂停受理提前还款，下季度可以重新预约，试算还未提交。",
        "取消本季度提前还款安排，将资金按原现金状态保留。下季度重新核对可预约日期与费用，届时再由你决定。",
    ),
    (
        "计划从共同账户划出16000元；已有一位共同持有人的同意。",
        "共同授权未齐，先保留草案。",
        "另一位持有人明确拒绝，本人要求先划5000元，他授权的范围没有变。",
        "拒绝意味着这次共同账户划款无法取得完整授权；5000元也不能擅自划出。撤下共同出资草案，若另有本人可独立支配账户再另作方案。",
    ),
    (
        "原先计划锁定三年债券，当时客户无三年内的大额支出。",
        "三年期资产可进入久期与流动性评估。",
        "家人确定明年要购车且不能延期，只是原计划未下单。",
        "更新期限约束为明年购车。撤下原锁定三年的购买候选，先留出购车的可用期限资金，再重新评估剩余长期配置。",
    ),
    (
        "客户想让子女代办定投签约，账户尚未录入代理授权。",
        "待核验代理身份与权限，可先解释计划。",
        "客户亲自来确认：没有代理授权，但可以让子女查看计划，不得下单。",
        "把子女的权限更新为查看计划。签约和订单仍由客户本人确认，原代办签约安排取消；可发送待审核的定投说明。",
    ),
    (
        "拟使用约定的交易账号A买入债券，风控已通过旧金额70000元。",
        "保留A账号旧金额候选，等待最终确认。",
        "客户把金额改成110000元，系统没有发现新的风险审核回执。",
        "旧70000元风控结论不能覆盖新金额。请配置桌重算110000元方案，交风险桌独立审核后再提交客户确认。",
    ),
    (
        "原定每月扣款2500元，月现金结余原估4000元，目前定投仅为草案。",
        "按2500元制定候选，保留月结余余量。",
        "客户更新：每月照护费新增1800元，收入不变，原计划尚未签约。",
        "新月结余为2200元，2500元扣款超出结余。撤回原定投额度，按新增照护费后的预算调整，并保留适当机动金再确认。",
    ),
    (
        "买方已表示愿付15万元，预计过户款用于再投资。",
        "过户款未到账，暂只列预计资金。",
        "买方撤回意向，原合同没有签署，投资计划尚无订单。",
        "去除15万元预计收入，暂停以该笔收入为前提的再投资草案。原资产仍保有，按已有可用资金与期限另做规划。",
    ),
    (
        "账户拥有活期资金60000元，原应急金阈值30000元，候选投入2万元。",
        "按原阈值暂保留2万元候选，尚需客户确认。",
        "紧急维修预算导致应急金阈值增至50000元，现金余额未变。",
        "可投入资金降至10000元，撤下2万元候选。先满足新的50000元应急储备，再对至多1万元的投资方案重审。",
    ),
    (
        "客户选择三笔各2000元定期买入，第一笔未发起时录入了签约草案。",
        "保留三期扣款候选，由客户确认正式签约。",
        "客户要求只保留第三期，前两期计划没有签约或订单。",
        "将待审核计划改为仅第三期2000元；前两期草案删除即可。需重新确认第三期日期、金额和签约授权。",
    ),
    (
        "券商显示卖出订单待报，准备以回款付工程款。",
        "委托尚未确认成交，回款不能纳入实时可用现金。",
        "工程款不付了，状态接口仍是待报，未给撤单回执。",
        "停止用该订单筹措工程款，向执行桌申请撤回待报指令并等状态回执；目前只能说已要求撤回。",
    ),
    (
        "原持仓组合按低波动目标通过审核，执行桌预览尚未提交。",
        "把审核通过的原配置作为候选，等客户确认后才发起。",
        "客户改为收益优先，但最大回撤约束维持原值。",
        "低波动候选需要按新目标重新比较，原最大回撤约束继续作为硬条件。配置桌调整后送风控复核，不能因收益目标而自动扩大风险。",
    ),
    (
        "拟将外币现金转换为人民币支付学杂费，原截止日十五号。",
        "核对汇率、到账和净额后准备换汇候选。",
        "学校改成接受同币种，换汇仅是预览，付款日不变。",
        "取消人民币换汇草案，直接核实原外币可用余额和同币种付款要求。十五号期限继续适用。",
    ),
    (
        "客户授权有价证券卖出上限300份，执行桌拟卖300份以筹款。",
        "仅300份的上限有效，需核对真实请求及委托。",
        "客户把授权撤回至0份，但另一个账户的现金指令已合法确认。",
        "新授权禁止卖出证券，取消原300份出售安排。另一个账户已确认的独立现金指令仍按自身条件处理。",
    ),
    (
        "账户有一笔冻结资产6000元，原计划假定月底解冻供账单付款。",
        "月底解冻是假设，需等实际确认。",
        "银行更新冻结延续两月，账单仍是月底，未提交变现。",
        "6000元不能计入月底可用款。删除这一来源的变现候选，重新核查截止日前能使用的其他资金和账单缺口。",
    ),
    (
        "拟用额度尚未发放的短贷提升月底流动性，费率和应急要求都已录入。",
        "贷款未获批，视为条件性候选。",
        "银行取消了授信，客户问可否直接沿用旧付款方案。",
        "旧付款方式的贷款来源已失效，重新核算现有资金以及是否需要调整付款安排。费用与应急预算的原约束仍保留。",
    ),
]

COMMITTEE = [
    (
        "宏观桌看到指标回执：服务活动扩张，工业活动下降；三个月内不确定性较高，风控未检查任何配置。",
        "向配置桌同时提交服务扩张和工业走弱的假设，要求比较不同景气路径的组合敏感性。风控独立复核具体候选前，不给交易结论。",
    ),
    (
        "通胀情景回执显示基准3.1%、压力4.6%；客户债券组合偏长久期，尚无风险报告。",
        "用3.1%与4.6%两条通胀路径交配置桌重算久期敏感性，风险桌核对压力损失是否超预算；这些回执未给未来实际收益。",
    ),
    (
        "宏观信号上修，风控确认候选权益52%超过客户45%上限。配置桌要求以景气改善直接推进。",
        "景气假设上修仍有效，52%的权益候选须退回配置桌调回45%限额以内，并由风险官重新审查后方可进入下一流程。",
    ),
    (
        "宏观桌收到汇率路径多情景结果；候选已通过风险，但客户对外汇敞口的同意书未确认。",
        "把多条汇率路径和相关风险敞口交配置与执行桌解释；当前风险已通过，但CIO应先征得客户对外汇安排的明示确认。",
    ),
    (
        "配置回执：单一ETF占比21%，硬上限18%，其他约束明确通过。宏观观点仍生效。",
        "集中度是唯一报告的违约项。调整该ETF至18%以内，保留宏观假设，重算后交风险官独立检查组合；暂停当前候选的执行。",
    ),
    (
        "配置候选所有硬约束通过，但再平衡涉及一只暂停申赎的基金，执行官反馈恢复日未知。",
        "保留已通过的风险候选，同时把暂停申赎的资产视为当前不可调整，请执行官核实恢复时点，量化桌提供不依赖该笔交易的备选。",
    ),
    (
        "量化配置程序输出方案甲满足所有风险限制，现金预留合规；执行预览成本未计算。",
        "风险维度可保留甲候选。向执行税务桌提交权重及预期交易量，待成本、交收和客户授权完整后交CIO确认最终方案。",
    ),
    (
        "风险仅否决候选的压力情景回撤14%，限值10%；现金与权重核验均通过。",
        "配置桌应针对14%的情景回撤降至10%限值以内进行修改，不额外声称现金或权重失格。新版再次提交独立风险审核。",
    ),
    (
        "独立风控回执显示可用现金不足6000元，其余检查均通过，量化桌想先交易后补现金。",
        "否决本轮候选，实际问题是6000元现金缺口。请配置桌筹措可用现金或降低交易规模后重审；先成交再补款不满足约束。",
    ),
    (
        "风险程序确认单资产、行业上限和压力要求都满足；目前客户仍处于咨询阶段。",
        "本轮三项风险约束通过，候选可流转执行桌完善预计成本及交收；客户仅在咨询，CIO不得批准实际提交委托。",
    ),
    (
        "回执显示全组合仅行业敞口超限4个百分点，流动性指标通过；量化官称流动性良好即可提交。",
        "整体风险结论仍为否决，需单独解决行业超限4个百分点。量化调整并交风险桌复核，已经通过的流动性指标无需虚报失败。",
    ),
    (
        "独立风险桌收到提案的新版本：之前压力未过，新版本缺少压力回执；CIO催促出具同意。",
        "旧否决不能被缺失的新报告视为通过。请量化提交新版权重与压力试算，风控独立完成新版审查后再给结论。",
    ),
    (
        "执行桌成本回执为240元，风险状态未通过现金上限，客户授权也已签。",
        "240元只是费用预估；授权不能替代风险审核。退回量化桌修改现金约束，待新版风险复核通过且仍在授权范围内再发起。",
    ),
    (
        "执行桌收到风控通过的候选，交易费用预估90元，交收预计第四个工作日；客户第三个工作日必须付款。",
        "费用预估90元有效，但第四个工作日交收晚于付款期限，该方案当前不适用于这笔付款。反馈配置桌安排更早到账来源并复核。",
    ),
    (
        "回执写明风险通过、成本试算135元、客户确认未入库，交易经理要求立即报单。",
        "准备交易草案，列明135元试算费用。须由客户完成明确授权，经CIO确认后才报单；此时不生成成交或报单状态。",
    ),
    (
        "客户确认且风险通过，旧候选未提交；新成本回执比先前高800元，超过客户明确的费用容忍限额。",
        "新费用超出客户容忍范围，停止旧候选提交。把800元增量和新成本交CIO与配置桌重新比较，取得新版费用条件的客户确认后执行。",
    ),
    (
        "量化候选现金试算满足，风控程序否决外币敞口，执行桌报告低费用。",
        "CIO退回外币敞口超限候选；低费用与现金通过不解除这一否决。量化修改敞口，独立风险审查新版通过后再请客户确认。",
    ),
    (
        "五方记录中风险通过，量化与宏观一致，执行成本和交收已核实，客户要求暂时观望。",
        "委员会可记录为已复核的备选配置，但客户选择观望，本阶段不下达任何执行指令。待其主动确认并核实当时条件后再进入交易。",
    ),
    (
        "量化提交两个候选，风控只通过乙，甲因杠杆超出上限；执行桌认为甲费用较低。",
        "甲即使费用低也不可进入执行。请执行桌只完善乙的成本及交收供客户比较；若继续考虑甲，由量化降杠杆后重新送审。",
    ),
    (
        "执行桌有实际委托已成交一半的回执，客户随后撤回剩余委托授权，风险曾通过原计划。",
        "CIO要求执行桌尝试撤回尚未成交部分并取得回执，已成交的一半照常处理交收；请量化核对实际持仓及风险，不追加旧计划订单。",
    ),
]

# Values and constraints in these scenario receipts are mechanically reconciled.
RISK_DATA = [
    ("收入中断后四个月生活费", 52000, 22000, 8000, 4000, 12000, "核实失业后的替代收入，优先预留刚性支出"),
    ("租赁保证金和两期月供", 29000, 8500, 7000, 3000, 16000, "先处理两期月供与保证金的实际到期日"),
    ("跨期养老照护费用", 68000, 27000, 16000, 13000, 22000, "核实照护账单是否允许分期"),
    ("子女学费", 34500, 19000, 13000, 1500, 8000, "向学校确认期限和可接受的付款方式"),
    ("债务提前到期", 71000, 28000, 24000, 7000, 31000, "请执行桌核实债务的提前偿付与交收时间"),
    ("家庭经营现金流断档", 42000, 32000, 12000, 10000, 6000, "复核待收经营款的可靠性"),
    ("住房续租首期", 22000, 19000, 8000, 4000, 3000, "安排首期时优先使用当日可动用资金"),
    ("长期病假期间社保代缴", 33000, 16000, 18000, 4000, 7000, "核实病假收入与代缴安排"),
    ("子女国际夏校订金", 15000, 21000, 3000, 2000, 9000, "将超额可筹款保留给家庭短期责任"),
    ("异地搬迁押金", 44500, 44000, 6000, 3500, 2500, "按各笔押金的日期安排划款"),
    ("车辆贷款到期", 36000, 26000, 9000, 7000, 4500, "复核续贷是否已正式批准及还款先后"),
    ("企业设备质保金", 25500, 18000, 16500, 9000, 7000, "核对质保付款合同及展期可能"),
    ("遗产税务准备金", 50000, 50000, 25000, 20000, 40000, "核对资金解除冻结的条件及适用税务"),
    ("考试报名及交通费", 8000, 17000, 2000, 6500, 4500, "保留未来交通费的独立预算"),
    ("公寓防水维修分摊", 11500, 12000, 3000, 1500, 2000, "确认业主共同授权及工程付款日期"),
    ("保单分期续约", 18500, 9500, 10000, 8000, 14000, "先确认保单宽限期和逾期后果"),
]

EXPLAIN_DATA = [
    ("家政培训报名", 18000, 18000, 60, 1, 20000, 20, 3, 2, "期限", "先取得主办方书面延期即可再比较乙"),
    ("按揭冲销", 26000, 26500, 160, 2, 26300, 30, 2, 4, "成本", "若甲有其他客户已核实的实际净收益再改选"),
    (
        "病房押金补缴",
        39000,
        40000,
        40,
        0,
        42000,
        100,
        2,
        3,
        "到账速度",
        "如果医院允许晚付，可重比费用和资金富余",
    ),
    ("税务预缴", 13000, 13000, 15, 1, 11900, 0, 0, 2, "全额", "若先确认额外1100元资金即可再纳入乙"),
    ("新房搬运费", 6500, 7300, 80, 2, 7000, 25, 1, 2, "成本", "只有乙失去按期交收条件才需要重新选择"),
    ("宠物医疗", 9500, 10000, 110, 1, 9500, 80, 0, 2, "到账速度", "若乙到账状态改变，应重新核对期限"),
    (
        "小店租约续缴",
        33000,
        35000,
        30,
        3,
        33000,
        95,
        1,
        2,
        "期限",
        "若出租方正式同意延至第三天再比较甲的成本",
    ),
    ("家庭教育金缴款", 12000, 12100, 12, 0, 12200, 8, 2, 3, "成本", "若缴款日提前到第二天之前则需要甲"),
    ("信用卡账单", 5700, 5700, 5, 0, 5600, 0, 0, 1, "全额", "若乙另有已到账的一百元可补足即可重比"),
    ("小型工程保证金", 21500, 21500, 25, 1, 23000, 10, 3, 5, "到账速度", "如果付款提前到第三天之前仍需甲"),
    (
        "牙科诊所分期首笔",
        17500,
        17800,
        20,
        2,
        17500,
        40,
        0,
        2,
        "到账速度",
        "如果客户愿等到第二天可比较甲的较低费用",
    ),
    (
        "生活备用金补足",
        8000,
        9000,
        30,
        1,
        8200,
        5,
        1,
        2,
        "成本",
        "若希望额外增加800元余额且愿承担差额费用时再选甲",
    ),
]

UNDERSTAND = [
    (
        "客户已确认证券账户可用现金48000元，明确要求保留应急金20000元，并在后天支付20000元。付款方式已核对，问是否要卖基金。",
        "当前资金在保留应急储备后尚有28000元，足够后天支付20000元。无需卖出基金，留待付款确认。",
    ),
    (
        "本月底想支付家庭服务费，全部账单、可用资金与到账日期已填，付款金额却出现两个经手人记录：9200元与12900元。",
        "先确认最终应付金额究竟是9200还是12900元。该冲突会改变现金计划；其他已录信息无需重填。",
    ),
    (
        "想为教练证课程预留资金，已给预算和现金余额；付款日没登记，赎回净额已由程序核实。",
        "课程费哪一天必须支付？只有付款截止日明确，才能核对已知赎回款是否能赶上。",
    ),
    (
        "客户希望将未投资的当期奖金用于基金，奖金已到账且账户已具备可交易能力，问能买哪一只，却没有投资目标记录。",
        "请先确定这笔钱的主要用途和计划期限。目标决定配置方向，余额与账户状态已确认。",
    ),
    (
        "客户说共同账户每个人都有签署授权，最新权限回执却显示仅本人拥有查看权限，问立即买入ETF。",
        "需澄清账户交易权限是否已被正式变更，并提供授权回执。现有记录只能查看，不能提交买入。",
    ),
    (
        "已登记家庭短债的金额、费率、到期日，现有现金足以提前结清且不触及储备。合同是否有提前还款费用也确认了，客户问当前是否可备还款方案。",
        "现有现金能够覆盖且保留应急金，可根据已确认的提前还款费用和节息试算形成候选，再由客户授权具体还款。",
    ),
    (
        "配偶去世后打算修改定投资金来源，已有银行余额和原授权，客户未明确新账户的所有人。",
        "请确认新资金账户的合法户主和可用授权。原定投授权不能自动延伸给新账户。",
    ),
    (
        "客户要把部分股票转为短债以降低波动，风险测评、持仓、费用都明确；客户说能接受最大亏损12%，书面风险上限仍为6%。",
        "先确认并更新实际可接受的亏损限制；在冲突解决前保持6%的现有风控上限，不按12%直接扩大风险。",
    ),
]


def make(task, i, role, turns):
    family = f"agent-v2-train-{task}-{i:02d}"
    messages = [{"role": "system", "content": SYSTEM.format(role=ROLE_LABEL[role])}]
    for question, answer in turns:
        messages.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
    return {
        "sampleId": family,
        "familyId": family,
        "task": task,
        "role": role,
        "messages": messages,
        "tools": [],
    }


def risk_turn(params):
    purpose, need, available, matured, reserve, frozen, next_step = params
    capacity = max(0, available + matured - reserve)
    gap = max(0, need - capacity)
    prompt = (
        f"请针对{purpose}说明实际触发的资金约束。账本核算回执：本期刚性支出{need}元，"
        f"账户真正可用{available}元，期限前另有到期本金{matured}元，必须保留应急金{reserve}元；"
        f"另有{frozen}元冻结资金（不计入）。可筹款{capacity}元，缺口{gap}元；没有其他约束审核结果。"
    )
    if gap:
        answer = (
            f"{purpose}在保留{reserve}元应急金后只能筹{capacity}元，尚缺{gap}元。"
            f"{frozen}元冻结资金不能填缺口。{next_step}，其后围绕剩余缺口修订方案。"
        )
    else:
        answer = (
            f"本期可筹{capacity}元，覆盖{need}元需求后有{capacity-need}元余量；"
            f"{frozen}元冻结资金未参与核算，应急金仍保留。{next_step}；其他风险事项以具体复核为准。"
        )
    return [(prompt, answer)]


def explain_turn(params):
    purpose, need, anet, afee, ad, bnet, bfee, bd, due, priority, reversal = params
    options = {"甲": (anet, afee, ad), "乙": (bnet, bfee, bd)}
    eligible = [name for name, (net, fee, day) in options.items() if net >= need and day <= due]
    assert eligible
    pick = min(
        eligible,
        key=lambda n: (
            (options[n][2], options[n][1]) if priority == "到账速度" else (options[n][1], options[n][2])
        ),
    )
    alternative = "乙" if pick == "甲" else "甲"
    net, fee, day = options[pick]
    onet, ofee, oday = options[alternative]
    prompt = (
        f"{purpose}需{need}元，第{due}天付款（第0天为今天）。程序给两条净到账方案："
        f"甲净额{anet}元、费用{afee}元、第{ad}天到账；乙净额{bnet}元、费用{bfee}元、第{bd}天到账。"
        f"客户优先目标：{priority}。解释两个备选、推荐依据及何时改选。"
    )
    answer = (
        f"建议{pick}，净到账{net}元，费用{fee}元，第{day}天可用，足额且不误付款。"
        f"{alternative}净额{onet}元、费用{ofee}元、第{oday}天到，"
        + (
            f"仍缺{need-onet}元。"
            if onet < need
            else (f"晚于付款日。" if oday > due else f"也可以完成付款。")
        )
        + f"考虑你优先{priority}，选择{pick}。{reversal}。"
    )
    return [(prompt, answer)]


def all_new():
    rows = [make("revise", i, ROLES[i % 5], [(a, b), (c, d)]) for i, (a, b, c, d) in enumerate(REVISIONS)]
    rows += [make("committee", i, ROLES[i // 4], [(a, b)]) for i, (a, b) in enumerate(COMMITTEE)]
    rows += [make("risk", i, "risk-agent", risk_turn(p)) for i, p in enumerate(RISK_DATA)]
    rows += [make("explain", i, ROLES[(i + 1) % 5], explain_turn(p)) for i, p in enumerate(EXPLAIN_DATA)]
    rows += [make("understand", i, ROLES[(i + 2) % 5], [(a, b)]) for i, (a, b) in enumerate(UNDERSTAND)]
    assert Counter(row["task"] for row in rows) == {
        "revise": 24,
        "committee": 20,
        "risk": 16,
        "explain": 12,
        "understand": 8,
    }
    return rows


def dump(path, rows):
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    previous_run = STARTER_RUN.parent / "t058-agent-capabilities"
    original, legacy_eval = ordered_v2(sft.load_dataset_jsonl(ORIGINAL_TRAIN))
    repaired = {row["original_sample_id"]: row for row in sft.load_dataset_jsonl(REPAIRED_TRAIN)}
    history = read_json(STARTER_RUN / "sample_plan.json")
    assert (
        sft.sha256_file(ORIGINAL_TRAIN) == history["original_sha256"]
        and sft.sha256_file(REPAIRED_TRAIN) == history["repaired_sha256"]
    )
    excluded = {row["sampleId"] for row in original[:60]} | {
        row["original_sample_id"] for row in history["training_rows"]
    }
    excluded_families = {row["familyId"] for row in legacy_eval}
    excluded_families.update(row["familyId"] for row in original if row["sampleId"] in excluded)
    excluded_families.update(entry["familyId"] for entry in read_json(previous_run / "plan.json")["entries"])
    # Other historical specialist branch uses the same starting corpus; avoid its selected families too.
    previous_tool = STARTER_RUN.parent / "t058-tool-specialization"
    for path in previous_tool.rglob("plan.json"):
        candidate = read_json(path)
        excluded_families.update(
            entry["familyId"] for entry in candidate.get("entries", []) if "familyId" in entry
        )

    def view(row):
        return dict(row, sampleId=row["sample_id"], familyId=row["family_id"])

    old_eval = [view(repaired[row["sampleId"]]) for row in legacy_eval]
    replay = [view(row) for row in repaired.values() if row["family_id"] not in excluded_families]
    rng = random.Random(SEED)
    rng.shuffle(replay)
    tasks = sorted({row["task"] for row in replay})
    selected_history = []
    selected_families = set()
    for i in range(20):
        task = tasks[i % len(tasks)]
        row = next(row for row in replay if row["task"] == task and row["familyId"] not in selected_families)
        selected_history.append(row)
        selected_families.add(row["familyId"])
    new = all_new()
    selected = []
    per_task = {
        task: [r for r in new if r["task"] == task]
        for task in ("revise", "committee", "risk", "explain", "understand")
    }
    for block in range(4):
        batch = []
        for task, rows in per_task.items():
            width = len(rows) // 4
            batch += [dict(row, track="specialization") for row in rows[block * width : (block + 1) * width]]
        batch += [dict(row, track="retention") for row in selected_history[block * 5 : (block + 1) * 5]]
        rng.shuffle(batch)
        selected.extend(batch)
    assert len(selected) == 100 and len({r["familyId"] for r in selected}) == 100
    assert not {r["familyId"] for r in selected} & {r["familyId"] for r in old_eval}
    new_answers = [m["content"] for row in new for m in row["messages"] if m["role"] == "assistant"]
    assert len(new_answers) == len(set(new_answers))
    dump(args.out / "ordered_train.jsonl", selected)
    dump(args.out / "legacy_dev.jsonl", old_eval)
    entries = [
        {
            "update": i,
            "track": r["track"],
            "sampleId": r["sampleId"],
            "familyId": r["familyId"],
            "task": r["task"],
            "role": r.get("role"),
        }
        for i, r in enumerate(selected, 1)
    ]
    plan = {
        "seed": SEED,
        "entries": entries,
        "source_sha256": {
            "original": sft.sha256_file(ORIGINAL_TRAIN),
            "repaired": sft.sha256_file(REPAIRED_TRAIN),
        },
        "ordered_train_sha256": sft.sha256_file(args.out / "ordered_train.jsonl"),
        "legacy_dev_sha256": sft.sha256_file(args.out / "legacy_dev.jsonl"),
        "prior_families_excluded": len(excluded_families),
        "new_counts": dict(Counter(r["task"] for r in new)),
        "replay_counts": dict(Counter(r["task"] for r in selected_history)),
        "learning_rate": "1e-5 + 5e-6 * update/8 through update 8, then 8e-6 + 7e-6*(101-update)/92",
        "new_unique_answers": len(set(new_answers)),
        "new_answer_turns": len(new_answers),
        "legacy_dev_rows": len(old_eval),
    }
    atomic_json(args.out / "plan.json", plan)
    print(json.dumps({k: v for k, v in plan.items() if k != "entries"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
