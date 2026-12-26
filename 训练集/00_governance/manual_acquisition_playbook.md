# 曜金智投（智能投顾平台）手工与机构数据采购、申请与采集操作手册

> **文档归属**：`E:\智能投顾平台\训练集\00_governance\manual_acquisition_playbook.md`  
> **核验基准日**：2026-12-23  
> **适用范围**：本手册覆盖 80 项全平台数据清单（`catalog_80_status.csv`）中需要**本人实名申请、机构授权采购、人工浏览器下载或业务合规采集**的全部项目（Priority 1–7），并提供标准申请模板、供应商询价单（RFQ）、脱敏与合规清单，以及面向自动化入库的精确落盘路径。

---

## 快速总览：Priority 1–7 与标准落盘路径

| 优先级 | 任务模块 | 对应清单编号 | 取得方式 | 自动化入库标准落盘路径（`E:\智能投顾平台\训练集\` 下） |
|---|---|---|---|---|
| **P1** | 中国家庭金融调查（CHFS 2011–2023） | `B01` | 实名学术申请 | `01_raw_external\household_surveys\B01_CHFS\` |
| **P2** | 中国家庭追踪调查（CFPS 2022+） | `B02` | 注册学术申请 | `01_raw_external\household_surveys\B02_CFPS\` |
| **P3** | 跨市场行情、公司行动与无幸存者偏差主源（Wind/WRDS/Tushare/HKEX/Databento/MSCI） | `C01–C05`, `C11`, `C14–C18` | 机构授权 / API 订阅 | `01_raw_external\vendor_market_data\{vendor}\` |
| **P4** | 真实授权中文咨询、脱敏账户流水、执行回单与专家评审（自建核心资产） | `H01–H04`, `H07–H08` | 授权采集 + 脱敏 + 双人评审 | `05_platform_dataset\real_authorized_intake\`（盲测 `H08` 放入 `06_external_eval_isolated\H08_sealed_blind_eval\`） |
| **P5** | 交易所 PCF、深交所/巨潮/披露易定向补全（`C06, C09–C10, D07–D12, D14, E02–E03, E05–E06`、核心 ETF 发行人资料及 14 份 Google Drive 宏观档案均已完成入账校验） | `C07–C08`, `D01`, `D03–D04`, `D15`, `D17`, `E01`, `E04` | 公告检索 / 许可核验 | `01_raw_external\market_disclosures_and_macro\{item_id}\`（非商用 `D14/D15` 隔离至 `non_commercial_research\`） |
| **P6** | 人机验证受限的公开资料手工补采（`F05`/`F11`/`F02`附件2/`A07`/`A08` 已完成补采） | `B04`(ZIP) | 浏览器人工完成 Cloudflare 人机验证后保存 | `01_raw_external\household_surveys\` |
| **P7** | 外部独立评测基准（`G01–G05` 现已 100% 隔离落盘；本节保留隔离核查红线与后续扩展规范） | `G01–G05`（已全部 `isolated_eval`） | 只读离线评测（严禁入训或检索） | `06_external_eval_isolated\{G01_FinMCP-Bench,G02_FinanceBench,G03_Fin-Eva,G04_CFBenchmark,G05_tau2-bench}\` |

---

## Priority 1：中国家庭金融调查 CHFS（`B01`，2011–2023 七轮修订版）

### 1.1 官方入口与版本核对
- **最新更新公告（2011–2023 七轮）**：<https://chfs.swufe.edu.cn/info/1041/4211.htm>
- **数据申请与下载平台（SWUFE DataHub）**：<https://chfser.swufe.edu.cn/datahub>

### 1.2 必选文件清单（同一修订版）
首选 **2023、2021 同一修订版**；研究跨期流动性变化与家庭财富演化时，一并申请 2011、2013、2015、2017、2019 历轮同修订版。每轮必须成套保存以下 6 类文件：
1. `hh`（家庭问卷原始库，如 `chfs2023_hh_*.dta` / `.csv`）
2. `ind`（个人问卷原始库，如 `chfs2023_ind_*.dta` / `.csv`）
3. `master_hh`（家庭综合衍生变量表，含总资产、金融资产、房产、总负债、净资产、收入、消费）
4. `master_ind`（个人综合衍生变量表，含年龄、教育、就业、社保/养老金、风险态度）
5. **抽样权重文件（weights）**（户级权重、个体权重及跨波追踪权重）
6. **配套问卷（Questionnaire）、变量代码本（Codebook）、缺失值/多重插补说明（Imputation Guide）**

### 1.3 可直接复制使用的研究申请说明模板
> **项目名称**：中国家庭资产负债结构、流动性约束与跨情景财富规划研究  
> **研究说明**：本研究旨在分析中国家庭的资产配置结构（现金及活期存款、定期存款、金融投资、房产与负债集中度）、流动性覆盖能力、收入波动与刚性支出（教育、医疗、房贷、养老）之间的关系，评估不同宏观与市场压力情景下家庭的支付能力、风险暴露及交易成本。现申请获取 CHFS 2023、2021 及可比历轮（2011–2019 同一修订版）的家庭库（`hh`）、个人库（`ind`）、家庭综合表（`master_hh`）、个人综合表（`master_ind`）、抽样权重、问卷、变量代码本及缺失值/插补说明。  
> **使用范围与合规声明**：严格遵守西南财经大学中国家庭金融调查与研究中心的数据使用协议，数据仅用于课题组本地统计分析与汇总口径校准，绝不尝试识别任何受访家庭或对外重新分发微观原件。如后续涉及商业产品部署或模型参数训练，将单独向中心书面核实许可范围，以中心实际书面批准为准。

### 1.4 落盘路径与验收红线
- **落盘目录**：`E:\智能投顾平台\训练集\01_raw_external\household_surveys\B01_CHFS\wave_2023\`（按 `wave_2021\` 等分波次存放）
- **使用红线**：
  - 严禁将 CHFS 微观受访者记录直接改写成训练集对话或暴露给大模型上下文；仅提取**加权分布统计量、分位数边界与合理性校准参数**。
  - 所有分布估计必须使用官方抽样权重，跨波比较严格按 `hhid` 跟踪并区分新抽样户。

---

## Priority 2：中国家庭追踪调查 CFPS（`B02`，2022 及相邻可比波次）

### 2.1 官方入口
- **数据申请指南与规定**：<https://www.isss.pku.edu.cn/cfps/sjzx/gksj/index.htm>
- **北京大学开放研究数据平台（CFPS 门户）**：<https://cfpsdata.pku.edu.cn/#/home>

### 2.2 必选文件清单
优先申请 **2022 年** 及相邻可比波次（2020、2018、2016），每轮必备：
1. **家庭经济库（`famecon`）**：家庭收入、支出、金融资产、房产与负债
2. **家庭关系库（`famconf`）**：家庭成员结构、代际关系、分户与合户追踪
3. **个人库（`person` / `adult` / `child`）**：职业变更、教育阶段、退休与养老保险状态
4. **抽样权重与追访流失权重**
5. **问卷、变量字典及跨年面板匹配说明（Cross-Year Matching Guide）**

### 2.3 研究申请说明要点
可在 P1 模板基础上补充：**“重点研究中国家庭生命周期演变（家庭成立、子女教育阶段、就业变动、退休过渡及刚性支出变化）对资产流动性与长期财富规划的影响，申请 2022 及可比历轮家庭经济库、关系库、个人库及跨年匹配文档。严守北大 ISSS 协议，仅作本地统计与情景参数校准，不对外分发微观数据。”**

### 2.4 落盘路径与使用红线
- **落盘目录**：`E:\智能投顾平台\训练集\01_raw_external\household_surveys\B02_CFPS\wave_2022\`
- **使用红线**：**CHFS（`B01`）与 CFPS（`B02`）必须独立估计、仅做宏观统计量交叉比对，严禁拼接成同一虚拟家庭**；须妥善处理分户、追访流失与口径变更。

---

## Priority 3：跨市场行情、公司行动与无幸存者偏差数据询价（Vendor RFQ）

> **核心原则**：先查学校/机构是否已有 **Wind（`C01`）** 或 **WRDS/CRSP（`C02`）** 现有授权；已有完整合规主源时无需重复采购。任何供应商签约前**先索取 `510300`、`03067`、`VOO` 三只代表标的的样表验收**，再扩展至全量 35 只 ETF 及全市场含退市/清盘历史库。

### 3.1 目标供应商与入口清单

| 编号 | 供应商 / 数据源 | 覆盖市场与用途 | 官方入口 | 采购优先级与说明 |
|---|---|---|---|---|
| `C01` | **Wind 终端 / WDS 数据库传输服务** | 跨市场（沪深+港股+美股）主行情、净值、分红、费率、持仓 | [WDS](https://www.wind.com.cn/portal/zh/WDS/database.html) / [WFT](https://wind.com.cn/portal/zh/WFT/index.html) | **首选全市场主源**（需明确研究/模型训练/展示导出许可） |
| `C02` | **WRDS / CRSP 美国证券库** | 美股 ETF 永久标识（PERMNO）、总回报、退市收益、公司行动 | [WRDS CRSP](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/center-for-research-in-security-prices-crsp/) | **美股学术/回测黄金标准**（与 C01 择一为主） |
| `C04`, `C14–C17` | **Tushare Pro**（`fund_daily`, `fund_basic`, `fund_nav`, `fund_div`, `fund_adj`, `fund_portfolio`, `stock_basic`, `daily_basic`, `trade_cal`） | 境内场内/场外公募（含终止品种）与 A 股历史（含退市/暂停） | [Tushare 文档](https://tushare.pro/document/2?doc_id=127) | 注册及积分授权；需用未复权价+分红独立重建总回报并抽日核对交易所 |
| `C05` | **HKEX Data Marketplace** | 港股 ETF 日终行情、成交、公司行动（及可选逐笔/盘口） | [HKEX Data](https://data.hkex.com.hk/) | 重点覆盖 `03067` 港币柜台；区分交易柜台/NAV/基础币种 |
| `C03` | **Alpha Vantage**（`TIME_SERIES_DAILY_ADJUSTED`） | 美股 ETF 备选 API（Premium 档） | [文档](https://www.alphavantage.co/documentation/) | 仅作美股备选，已有 C01/C02 无需重复采购 |
| `C11` | **Databento** | 美股历史 NBBO 盘口、成交、时间戳与公司行动（执行成本研究） | [Databento](https://databento.com/blog/corporate-actions) | 批次 2，用于精确交易冲击与点差建模 |
| `C18` | **MSCI ESG Fund Ratings** | 基金 ESG 评级历史、评级日期、方法版本与持仓覆盖度 | [MSCI](https://www.msci.com/data-and-analytics/sustainability-solutions/esg-fund-ratings) | 批次 3，仅在启用可持续投资偏好模块时询价 |

### 3.2 必须覆盖的全部 35 只 ETF 清单（10 核心 + 25 备选）

| 序号 | 核心代码 | 备选代码（共 25 只） | 暴露类别 | 市场与交易币种 | 关键历史核验点 |
|---:|---|---|---|---|---|
| 1 | **VOO** | `IVV`, `SCHX`, `VTI` | 美国大盘股 | US / USD | 净值、未复权收盘、分红再投总回报、S&P 500 TR 基准 |
| 2 | **QQQ** | `QQQM`, `VGT`, `XLK` | 美国纳指/科技 | US / USD | 2025 产品结构现代化变更公告、费率变动、前十大集中度 |
| 3 | **510300** | `510330`, `159919` | 沪深 300 | CN-SSE/SZSE / CNY | 2024-11-22 降费（0.50%/0.10%→0.15%/0.05%）、PCF、分红与折溢价 |
| 4 | **03067** | `513180`, `513330` | 香港恒生科技 | HK-HKEX / HKD（备选为内地 CNY 跨境 ETF） | 港币柜台 `03067` 与内地跨境 ETF 严禁共用价格或交易日历 |
| 5 | **IEFA** | `VEA`, `EFA` | 发达市场股票（美上市） | US / USD | 上市币种（USD）与底层外币敞口、跨时区估值、指数口径 |
| 6 | **TLT** | `VGLT`, `SPTL`, `GOVT` | 美国长期国债 | US / USD | 有效久期、到期收益率、凸性、月度派息分配 |
| 7 | **511010** | `511020`, `511260` | 境内国债 ETF | CN-SSE / CNY | 2024-08-23 降费（0.30%/0.10%→0.15%/0.05%）；2026 产品资料概要综合费率 0.21% vs 管理+托管 0.20% |
| 8 | **GLD** | `IAU`, `GLDM`, `159934` | 黄金 | US / USD（`159934` 为 CN / CNY） | 每份对应黄金克/盎司、信托费率、交易币种分离 |
| 9 | **VNQ** | `SCHH`, `IYR` | 美国房地产（REITs） | US / USD | REITs 持仓、股息税务属性（非合格股息/资本返还）、税务批次 |
| 10 | **SGOV** | `BIL`, `SHV`, `511880` | 超短国债/货基 | US / USD（`511880` 为 CN / CNY） | **`SGOV` 成立日 2020-05-26**，严禁回测穿越至成立前；属证券持仓需计交收/可取时钟 |

> **关键防幸存者偏差要求（MANDATORY SURVIVORSHIP-BIAS REQUIREMENT）**：  
> 35 只现存 ETF 仅能支持给定资产池研究。**询价必须明确要求提供同市场历史上已退市、合并、更名、清盘（delisted / merged / renamed / liquidated）的全部同类 ETF/公募基金及股票主表与终止事件表**，并保留**永久证券标识（如 CRSP PERMNO、FIGI、Wind 永久代码）**，严禁按同名 Ticker 拼接不同历史证券！

### 3.3 供应商必交的 6 张标准表与必填字段
1. **证券与产品历史主表（含退市/清盘）**：`permanent_id`, `market`, `trading_counter`, `ticker`, `share_class`, `trading_currency`, `valuation_currency`, `base_currency`, `benchmark_index_id`, `inception_date`, `listing_date`, `delisting_date`, `delisting_reason`, `lot_size`, `product_risk_tier`, `manager`, `effective_from`, `effective_to`, `announced_date`
2. **日行情与总回报表**：`permanent_id`, `local_trade_date`, `exchange_tz`, `open_raw`, `high_raw`, `low_raw`, `close_raw`, `prev_close_raw`, `volume`, `turnover`, `trading_status`, `bid_close`, `ask_close`, `adj_factor`, `total_return_gross`, `total_return_net`, `nav`, `nav_disclosed_at`, `iopv_close`, `shares_outstanding`, `aum`
3. **公司行动、分红与费率历史表**：`permanent_id`, `event_type`（分红/拆并份/停赎/降费/更名/清盘）, `announced_date`, `ex_date`, `record_date`, `pay_date`, `effective_from`, `effective_to`, `cash_div_per_share`, `split_ratio`, `management_fee_bps`, `custody_fee_bps`, `sales_service_fee_bps`, `comprehensive_fee_bps`, `tax_treatment_flag`
4. **基金持仓与业绩基准表**：`permanent_id`, `report_period_end`, `disclosed_at`（真实公开可见时间）, `holding_id`, `holding_qty`, `holding_mv`, `weight_pct`, `derivative_notional`, `duration`, `sector`, `country`, `benchmark_tr_index`, `benchmark_version`
5. **宏观与汇率时点表**：`series_id`, `observation_date`, `first_release_at`, `revised_at`, `vintage_version`, `value`, `unit`, `currency_pair_direction`（区分 CNY/CNH 与中间价/可执行汇价）
6. **交易日历与交收日历表**：`market`, `calendar_date`, `is_trading_day`, `is_half_day`, `settlement_cycle`（CN T+1/T+0 分品种、HK T+2、US 2024-05-28 前 T+2 / 后 T+1）

### 3.4 供应商询价单模板（RFQ — 中英双语）

**中文询价模板（适用 Wind / Tushare / 本地机构）**：
> 您好，我们正在建设跨市场（中国 A 股/ETF、香港 ETF、美国 ETF）量化研究与智能投顾离线回测数据库，拟采购合规历史数据授权。请提供以下内容的报价、字段字典及许可范围说明：
> 1. **核心标的覆盖**：35 只 ETF（VOO, IVV, SCHX, VTI, QQQ, QQQM, VGT, XLK, 510300, 510330, 159919, 03067, 513180, 513330, IEFA, VEA, EFA, TLT, VGLT, SPTL, GOVT, 511010, 511020, 511260, GLD, IAU, GLDM, 159934, VNQ, SCHH, IYR, SGOV, BIL, SHV, 511880）自成立日起至最新交易日的完整日频数据；
> 2. **防幸存者偏差覆盖**：沪深、港股、美股历史全部已退市、清盘、合并及更名基金/股票的永久标识与终止事件表；
> 3. **必备字段**：未复权 OHLCV、净值（含披露时间）、份额与规模、除权除息/分红/拆并份、历次管理费/托管费/综合费率变更（含公告日与生效日）、定期持仓（含公开披露日）、全收益基准指数；
> 4. **先样表验收**：烦请先提供 `510300`、`03067`、`VOO` 三只标的近 3 年样表及数据字典；
> 5. **授权条款核实**：请明确说明贵司不同档位合同对「内部研究」「量化回测」「本地 AI 模型训练」「产品界面检索展示」「对外数据再分发」的许可边界。

**English RFQ Template (for WRDS / CRSP / HKEX / Databento / MSCI)**:
> Subject: Historical Market Data Licensing & Sample Request (35 Multi-Market ETFs + Survivorship-Bias-Free Universe)
>
> We are building a point-in-time multi-market quantitative research and advisory backtesting database covering US, Hong Kong, and China ETFs. Could you please provide pricing, data dictionaries, and licensing terms for:
> 1. **Target Universe**: Full inception-to-date daily data for 35 ETFs (VOO, IVV, SCHX, VTI, QQQ, QQQM, VGT, XLK, IEFA, VEA, EFA, TLT, VGLT, SPTL, GOVT, GLD, IAU, GLDM, VNQ, SCHH, IYR, SGOV, BIL, SHV, 03067.HK, plus onshore China ETFs where covered) **AND survivorship-bias-free historical tables including all delisted, liquidated, merged, and ticker-changed securities with permanent security identifiers (e.g., PERMNO/FIGI)**;
> 2. **Required Fields**: Unadjusted OHLCV, close bid/ask, NAV with disclosure timestamp, shares outstanding, corporate actions (dividends, splits, delisting returns), total return series, historical fee schedule changes (`announced_date` & `effective_date`), and benchmark total return indices;
> 3. **Sample Extract First**: Please share a 3-year sample schema/extract for `VOO` (and `03067.HK` if applicable);
> 4. **Licensing Scope**: Please clarify permitted scope across internal research, backtesting, internal ML/LLM training, UI/RAG display, and non-redistribution terms.

### 3.5 落盘路径
- `E:\智能投顾平台\训练集\01_raw_external\vendor_market_data\C01_Wind\`
- `E:\智能投顾平台\训练集\01_raw_external\vendor_market_data\C02_WRDS_CRSP\`
- `E:\智能投顾平台\训练集\01_raw_external\vendor_market_data\C04_Tushare\`
- `E:\智能投顾平台\训练集\01_raw_external\vendor_market_data\C05_HKEX\`
- `E:\智能投顾平台\训练集\01_raw_external\vendor_market_data\C11_Databento\`
- `E:\智能投顾平台\训练集\01_raw_external\vendor_market_data\C18_MSCI_ESG\`

---

## Priority 4：真实授权中文投顾咨询、账户流水与回单采集协议（`H01–H04`, `H07–H08`）

> **核心红线**：`05_platform_dataset\pilot_500\` 中的引擎合成样本严格标记为 `origin_type: "simulated_verified_engine"`。真实客户咨询与账户回单必须另行合规采集、脱敏并标记为 `origin_type: "real_authorized"`，**真实与模拟永久分表，严禁混标**。

### 4.1 采集范围与最小字段要求
1. **H01 真实中文咨询与复访**：口语原问、当时已知客户事实、真正缺少的条件、顾问追问、客户补充/改口/拒绝建议、复访记录、客户复述理解度、专业顾问复核意见；以 `family_group_id` + `session_id` 分组。
2. **H02 脱敏多币种账户事件与资金流水**：CNY/HKD/USD 分币种期初余额、可用资金、可取资金、冻结金额、持仓批次与成本、入金/出金、分红入账、税费、负债与刚性账单到期日（必须通过 `期初 + Σ流水 == 期末` 到分校验，账户间划转不得重复计入收入）。
3. **H03 委托至账单支付完整事件回单**：提案编号、客户明确确认/拒绝时间戳、委托单号、部分成交/撤单、清算日、交收日、资金可取时间、银行实际到账时间、账单支付/欠付/补缴记录及幂等关联号。
4. **H04 适当性与风险画像双人独立评审**：严格区分「自报风险意愿」与「财务承受能力 / 投资期限 / 流动性约束 / 产品准入 / 知识经验」，由两位持牌/资深顾问独立给出 `acceptable_actions`、`forbidden_actions`、`required_clarifications`，分歧案例由第三位资深评审仲裁留痕。
5. **H07 同事实成对偏好双盲标注**：锁定完全相同的客户事实与已验算数值，仅对比解释顺序、风险提示、确认步骤或遗漏项，记录选择、平局、理由与客户复述测试结果（剔除双错、按事后涨跌倒推好坏及纯文风偏好）。
6. **H08 独立盲测集封存**：由独立评测人员另行构建未见过的新家庭、新产品、规则版本切换与市场危机路径，**永久封存，训练/调参/检索团队零接触**。

### 4.2 知情同意与授权合规核查清单（入库前强制逐项勾选）
- [ ] 已签署书面/电子《数据采集与研究/模型训练授权书》，明确说明用途（统计分析 / 检索库 / 本地模型训练 / 离线评测）。
- [ ] 明确约定数据留存期限、加密存储要求与客户随时撤回授权的删除机制（对应唯一 `consent_id`）。
- [ ] 涉及机构账户回单或内部投顾记录的，已取得机构合规部与信息安全部书面审批。
- [ ] 严禁采集未授权的第三方付费研报、未经脱敏的真实客户聊天截图或私密凭证。

### 4.3 去标识化（PII De-identification）与财务守恒核查清单
- [ ] **直接身份信息全部移除/单向哈希替代**：客户真实姓名、身份证/护照号、手机号、邮箱、家庭精确住址、银行卡号、证券资金账号、微信号、工作单位具体名称。
- [ ] **准标识符泛化处理**：出生日期泛化为年龄段或仅保留周岁；特殊大额唯一资产按规则脱敏且不破坏财务比例。
- [ ] **保留精确财务逻辑与时钟（不得破坏金额与日期一致性）**：金额精确到**分（integer fen）**、份额精确到最小交易单位、保留真实交易日/交收日/银行到账日间隔（若整体平移日期，须保持工作日与节假日历及监管生效日相对位置一致，或明确登记基准日）。
- [ ] **资金守恒自动校验通过**：每币种 `opening_fen + sum(inflows) - sum(outflows) == closing_fen`，订单号/支付号幂等无重复。
- [ ] **双人抽检确认无残余 PII**，生成 `deid_audit_signoff.json`。

### 4.4 标准落盘路径
- `E:\智能投顾平台\训练集\05_platform_dataset\real_authorized_intake\H01_consultations\`
- `E:\智能投顾平台\训练集\05_platform_dataset\real_authorized_intake\H02_account_ledgers\`
- `E:\智能投顾平台\训练集\05_platform_dataset\real_authorized_intake\H03_execution_receipts\`
- `E:\智能投顾平台\训练集\05_platform_dataset\real_authorized_intake\H04_expert_suitability\`
- `E:\智能投顾平台\训练集\05_platform_dataset\real_authorized_intake\H07_blind_preferences\`
- `E:\智能投顾平台\训练集\06_external_eval_isolated\H08_sealed_blind_eval\`（**独立只读权限封存**）

---

## Priority 5：交易所公告/PCF、官方财报与宏观时点补全（`C06–C10`, `D01`, `D03–D04`, `D07–D12`, `D14–D15`, `D17`, `E01–E06`）

### 5.1 已有本机可复用候选（须先核对授权与口径，再迁入数仓）
经只读核查，本机以下目录已存有大量可直接对账的历史序列（详细映射见 `catalog_80_status.csv`）：
- `E:\曜金智投资料\数据\行情与宏观\`：510300/511010 日频 Parquet（2024–2025）、美债 2Y/10Y Parquet、S&P500 重建 Parquet、VIX 核对 Parquet。
- `E:\输入性金融风险-三条研究变量下载清单\`：含 `美元兑人民币中间价`（对应 `D01`）、`中债国债到期收益率_1Y3Y5Y10Y`（`D03`）、`FR007/FDR007`（`D04`）、`中国CPI/官方制造业PMI/GDP`（`D07`）、`社融增量`（`D08`）、`BIS 人民币有效汇率`（`D12`）、`沪深300全收益`（`D17`）等 Excel 文件——**引用前须核实原导出终端授权及首次发布时间（first_release_at）**。
- `F:\新论文的数据2\Global Macro Database\`（`D15`，`2026_09` 版）：**官方限定非商业使用**，已严格隔离规则登记在 `02_financial_warehouse\non_commercial_research\`，绝不可混入商业生产库。

### 5.2 Wave 2–3 已自动拉取校验项与剩余待补采项
- **已自动拉取并校验 (`downloaded_verified`)**：
  - `C06` 上交所基金披露：实时 948 只沪市 ETF 名录与规模 JSON 快照（`C06_sse_etf_list_snapshot.json`）与公告入口页（`C06_SSE_Ann\`）；另配 `01_raw_external\product_fact_sheets\` 中核心 ETF 官方发行人资料（`SGOV`/`TLT`/`IEFA`/`GLD` 官方 Fact Sheet PDF，`QQQ`/`GLD`/`510300`/`511010` 产品页；`03067`/`VOO`/`VNQ` JS/403 阻断项已透明登记在 `fact_sheets_fetch_summary.json`）。
  - `C09` SEC Form N-PORT：**完整 `C09_2026q3_nport.zip`（462.37 MB, 32 个子表, CRC `testzip()` 通过）** + `nport_readme.pdf` + 索引与季度目录（`C09_SEC_NPORT\`）。
  - `C10` 中基协公募月度数据：目录页 + 2026 年 4–9 月最新 6 份官方月度统计 PDF（`C10_AMAC_Stats\`）。
  - `D07` 国家统计局：**2026 年国家统计局主要统计信息发布日程表**完整原文与精确发布时刻（`D07_NBS\`），与本机 CPI/PMI/GDP 配套。
  - `D08` 人民银行：货币政策执行报告目录及 **3 份最新官方季度 PDF**（2026Q3 4.43 MB、2025Q4 1.55 MB、2025Q1 1.42 MB）（`D08_PBOC\`）。
  - `D09` 美联储 ALFRED/FRED 历史发布版本（无需 API Key）：`CPIAUCSL`, `UNRATE`, `PAYEMS`, `GDPC1`, `FEDFUNDS` 全部 5 条核心序列 ×（最新值 + 5 个历史时点版本）合计 30 份 CSV + 修订差异实证报告 `D09_alfred_revision_diff_summary.json`（`D09_ALFRED\`）。
  - `D10` BLS & BEA：**完整 `D10_bls_ln_data_1_AllData.txt`（393.87 MB, 含 1,262 条 `LNS14000000` 失业率）** + BLS CPI (`cu.data.1.AllItems`) + PAYEMS (`ce.data.00a.TotalNonfarm.Employment`) + 系列字典 + BEA Q3 2026 GDP PDF/摘要（`D10_BLS_BEA\`）。
  - `D11` 美联储 FOMC：2020–2026 全部 61 份政策声明（HTML+TXT）及日历索引（`D11_FOMC\`）。
  - `D12` BIS Bulk：`WS_CBPOL_csv_col.zip`（央行政策利率）与 `WS_EER_csv_col.zip`（有效汇率）（`D12_BIS\`）。
  - `D14` JST Macrohistory Release 6（**严格非商用 CC BY-NC-SA 4.0**）：`D14_JSTdatasetR6.xlsx` 及 3 份官方文档 PDF，已隔离在 `01_raw_external\non_commercial_research\D14_JST\` 并附 `LICENSE_NON_COMMERCIAL_ONLY.md`。
  - `E02` SEC EDGAR：`company_tickers.json` + 10 家核心标的公司/ETF 发行人 `submissions` 与 9 份 XBRL `companyfacts` JSON（`E02_SEC_EDGAR\`）。
  - `E03` SEC Financial Statement Data Sets：最新 2 个季度完整 ZIP（`2026q3.zip` 65.1 MB、`2026q2.zip` 60.4 MB）（`E03_SEC_FSDS\`）。
  - `E05` FinGLM：仓库 README、PDF 解析工具脚本与单份无答案年报样例及公式表（已剔除竞赛评测题与提交预测文件）（`E05_FinGLM\`）。
  - `E06` GDELT 2.0：Event V2.0 + GKG V2.1 官方 Codebook PDF、`masterfilelist.txt` 头部 200 行样本、`lastupdate.txt` 及 2020-03-16 疫情熔断危机窗口 15 分钟 Events CSV ZIP（CRC OK）（`E06_GDELT\`）。
  - **本人 Google Drive 研究宏微观档案（14 份，`source_origin="user_google_drive"`）**：已完整入账 SHA-256 存放在 `01_raw_external\user_google_drive\`（`commercial_use_allowed=false`，待复核底层授权后方可用于商业生产）。

- **剩余需按接口规范或人工定向采集项**：
  1. **历史 ETF PCF 与深交所基金公告（`C07`, `C08`）**：上交所历史 PCF 存档与深交所基金公告（深交所 API 服务端 TLS 握手重置，需浏览器或机构主库补全）。落盘：`01_raw_external\market_disclosures_and_macro\{C07_SSE_PCF,C08_SZSE_Ann}\`。
  2. **境内/港股财报原件（`E01` 巨潮资讯、`E04` 港交所披露易）**：按目标代码定向检索公告 PDF。落盘：`01_raw_external\market_disclosures_and_macro\{E01_CNINFO,E04_HKEXnews}\`。

---

## Priority 6：人机验证受限的公开资料手工补采（及 A07/A08）

> **更新记录（2026-12-23）**：`F05`（NYSE 2026–2028 交易日历 PDF `F05_nyse_trading_days_2026_2028.pdf` 及 7 大交易时段文本 `F05_nyse_hours_calendars.txt`）、`F11`（深交所 2026 年休市安排 `深证会〔2025〕481号` 完整正文 `F11_szse_holiday_2026.txt`）以及 `F02`（证监会 2025 第 22 号公告附件 2 修订说明 `F02_csrc_sales_fee_2026_att2.pdf`）均已成功采集并通过校验，全部 `F01–F11` 监管与交易规则原件现已 100% 落盘验证。

目前仅余 `B04` 数据压缩包（因官网下载弹窗触发 Cloudflare Turnstile 人机验证，依安全规范严禁绕过）及批次 3 研究候选 `A07/A08` 需由本人按需手工操作：

| 编号 | 文件/页面 | 官方链接 | 当前状态与阻断原因 | 目标落盘路径（保存后补齐 SHA-256） |
|---|---|---|---|---|
| `B04` | **FINRA NFCS 2024 Investor & State-by-State 数据 ZIP**（问卷与方法学 4 份 PDF 已自动下载校验） | <https://finrafoundation.org/knowledge-we-gain-share/nfcs/data-and-downloads> | **待手工下载**：ZIP 下载经 `/modal/node/1686` 交互条款弹窗并触发 **Cloudflare Turnstile 人机验证**，严禁自动化绕过；需本人在浏览器中完成人机验证并同意条款后保存 | `01_raw_external\household_surveys\B04_2024-Inv-Data-and-Data-Info.zip` 及 `B04_2024-SxS-Data-and-Data-Info.zip` |
| `F05` | **NYSE 交易时间与休市日历（2026–2028）** | <https://www.nyse.com/trade/hours-calendars> | **已完成 (`downloaded_verified`)**：官方 `Trading_Days.pdf`（79,739 B）及完整文本快照（含 2026–2028 休市表、脚注 1–8、7 个交易时段标签页）已验收入库 | `01_raw_external\regulatory_sources\F05_nyse_trading_days_2026_2028.pdf` 及 `F05_nyse_hours_calendars.txt` |
| `F11` | **深交所 2026 年休市安排通知（深证会〔2025〕481号）** | <https://www.szse.cn/disclosure/notice/general/t20251222_618087.html> | **已完成 (`downloaded_verified`)**：官方完整中文公告原文已验收入库（与 Tushare `trade_cal` 文档配套） | `01_raw_external\regulatory_sources\F11_szse_holiday_2026.txt` |
| `F02` | **证监会 2025 第 22 号公告附件 2（修订说明 PDF）** | <https://www.csrc.gov.cn/csrc/c101954/c7606091/content.shtml> | **已完成 (`downloaded_verified`)**：公告正文、附件 1 规定全文（159,722 B）与附件 2 修订说明（98,592 B）全部通过 `%PDF-` 与 SHA-256 校验 | `01_raw_external\regulatory_sources\F02_csrc_sales_fee_2026_att2.pdf` |
| `A07` | **DianJin-Fin-PRM-Data**（批次 3 隔离研究候选） | <https://huggingface.co/datasets/DianJin/DianJin-Fin-PRM-Data/tree/main> | **已隔离下载 (`downloaded_verified`)**：`train.parquet`（27.3 MB）+ `README.md` 已落盘隔离，严禁未经评测题重合筛查直接混入商业 SFT | `01_raw_external\public_research_candidates\A07_DianJin-Fin-PRM\` |
| `A08` | **DISC-Fin-SFT**（批次 3 隔离研究候选） | <https://github.com/FudanDISC/DISC-FinLLM> | **已隔离下载 (`downloaded_verified`)**：`README/LICENSE` 与官方 `./data` 样例（`computing/consulting/task_part.json`）已落盘隔离，含生成式回答，仅作研究参考 | `01_raw_external\public_research_candidates\A08_DISC-Fin-SFT\` |

---

## Priority 7：外部独立评测集隔离状态（`G01–G05` 全部完成隔离）

> **更新记录（2026-12-23）**：全部 5 个外部独立评测基准（`G01–G05`）现已 100% 拉取并严格隔离在 `E:\智能投顾平台\训练集\06_external_eval_isolated\` 下各自子目录，每目录均配有 `DO_NOT_TRAIN_OR_INDEX.md` 与 `sha256_manifest.json`，并在 `eval_catalog.json` 统一登记。

| 编号 | 评测集 | 官方来源 | 已落盘隔离目录与状态 | 许可与隔离要求 |
|---|---|---|---|---|
| `G01` | **DianJin FinMCP-Bench** (613 条) | <https://huggingface.co/datasets/DianJin/FinMCP-Bench> | `06_external_eval_isolated\G01_FinMCP-Bench\`（**已完成隔离**, 36.3 MB） | **CC BY-NC-SA 4.0（仅非商业评测）**；严禁混入训练或检索库 |
| `G02` | **FinanceBench** (150 公开题) | <https://github.com/patronus-ai/financebench> | `06_external_eval_isolated\G02_FinanceBench\`（**已完成隔离**, 3 文件 / 1.02 MB） | 仅允许的公开财报进评测专用索引；标准答案与证据标注绝不入检索库或训练集 |
| `G03` | **Fin-Eva** | <https://github.com/alipay/financial_evaluation_dataset/tree/main/data> | `06_external_eval_isolated\G03_Fin-Eva\`（**已完成隔离**, 136 文件 / 5.47 MB） | 核对仓库条款；优先财富管理/保险/投研带参考标签子集；严禁入训 |
| `G04` | **CFBenchmark** (3,917 条) | <https://github.com/TongjiFinLab/CFBenchmark> / HF | `06_external_eval_isolated\G04_CFBenchmark\`（**已完成隔离**, 44 文件 / 11.08 MB） | **仅限非商业研究**（Apache-2.0 仅覆盖代码，绝不可推断数据可商用）；严禁入训 |
| `G05` | **τ²-bench** | <https://github.com/sierra-research/tau2-bench> | `06_external_eval_isolated\G05_tau2-bench\`（**已完成隔离**, 20 文件 / 347 KB） | 仅借鉴 `banking_knowledge` 检索与终态账本核验方法论，不搬用原题作训练数据 |

---

## 自动化未来入库验收流程（每次手工补齐文件后执行）

1. **按上表精确路径放置原件**，保持原始文件名与压缩包原件不变（不覆盖、不改写）。
2. **登记来源与校验值**：为新增文件计算精确字节数、SHA-256、抓取/获得 UTC 时间、许可条款与商业可用标记（`commercial_use_allowed` / `non_commercial_only`），追加至 `01_raw_external\provenance_manifest.json` 与 `provenance_manifest.csv`（或 `06_external_eval_isolated\eval_catalog.json`）。
3. **更新 80 项全量台账**：将 `00_governance\catalog_80_status.csv` 中对应 `item_id` 的 `current_status` 由 `manual_auth_required` / `blocked_manual` 更新为 `downloaded_verified` / `isolated_eval`。
4. **执行 7 门禁独立验收**：运行 `08_verification_audit\verify_all_gates.py`，确认零泄漏、零非商业污染、零时点穿越后再放行下游训练与回测管线。
