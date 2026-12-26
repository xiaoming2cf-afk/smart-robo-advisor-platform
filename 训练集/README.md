# 曜金智投（Aurelia Wealth）金融数据架构与训练数据集总索引

> **构建日期**：2026-12-23 · **版本**：`aurelia_wealth_training_release.v4`  
> **严格安全与合规声明**：原始仓库代码（`src/`、`backend/`、`docs/`）、原始演练语料（`training/artifacts/starter_corpus/`、`E:\曜金智投资料\数据\样本划分\`）与模型权重 **0 字节改动**；未打开任何封存盲测题或裁判文件；所有可商用训练文件 100% 剔除非商用数据（GMD / D14 JST / G01–G05 / `user_google_drive` / A05 / A07 重叠隔离行）与封存孤立评测集（`eval_pilot_isolated.jsonl`、`eval_v4_holdout_isolated.jsonl`）。

---

## 1. 目录架构总览（Phase 1 + Phase 2 全量交付）

| 目录 | 定位与职责 | 核心产物与规模 | 独立验收状态 |
|---|---|---|---|
| `00_governance/` | 全平台 80 项数据治理与人工取数手册 | `catalog_80_status.csv`（80/80：`44 downloaded_verified`、`5 isolated_eval`、`5 local_reusable`、`8 built_pilot`、`1 blocked_manual` [B04 Cloudflare Turnstile 未绕过]、`17 manual_auth_required`）、`manual_acquisition_playbook.md` | `@verifier` Gate 1/7 `[pass]`（#55） |
| `01_raw_external/` | 已校验公开原件归档（只读，含 Wave 3） | `provenance_manifest.json`/`.csv` v3.0（553 条记录 / **551 份盘上 SHA-256 校验文件，1,431,657,422 B**，0 原始密钥泄漏）：含 C09 SEC Form N-PORT（462.4 MB）、D10 BLS Labor Force（393.9 MB）、10 核心 ETF 官方资料、D08 央行货币政策执行报告 PDF×3、D07 国家统计局 2026 统计日历、C06 上交所 948 只 ETF 清单、E06 GDELT 指南与危机样本 | `@verifier` Gate 1/7 `[pass]`（#55） |
| `02_financial_warehouse/` | **双时态（Bitemporal）金融主数据仓 v2.0** 与 PIT 查询引擎 | `pit_query_engine.py` v2.0（**18/18 单元测试通过**）、45 份 SHA-256 追踪文件（6.35 MB）：35 只 ETF 主表与 41 条双时态费率（`510300` 2024-11-22、`511010` 2024-08-23、`QQQ` 2025-12-22）、**官方 2026 深交所 7 大休市块 + 2026–2028 NYSE 29 假日及 5 个 13:00 ET 提前收盘日**（`market_calendars_2026_2028.json`）、14 张可商用 PIT Parquet（D09 ALFRED 24,018 条版本、D11 61 份 FOMC 声明、D12 BIS CBPOL 403,636 条、D02 Fed H.10 汇率 14,070 条、D13 Ken French 5F+Mom、E02 SEC EDGAR 146 份真实 10-K/10-Q、D06 VIX、D16 OFR FSI、D05 美债曲线）、US SHED/SCF 校准（严格标 `jurisdiction="US"`）、`user_drive_audit.{json,md}`；GMD 与 D14 JST 严格隔离于 `non_commercial_research/` | `@verifier` Gate 1/2/5/7 `[pass]`（#53） |
| `03_remediated_v2/` | 初版 v2 语料全量法证审计与确定性修复 | `v2_remediated_train.jsonl`（1,176 条 `sft_turn.v3`）、`v2_remediated_dev.jsonl`（298 条）、`v2_quarantined.jsonl`（26 条精确重复隔离）、`remediation_ledger.csv`（1,500 行全量台账）；1,299/1,299 实时 `ToolRegistry` 重放通过 | `@verifier` Gate 1/2/3/5/6/7 `[pass]`（#26） |
| `04_curated_external/` | 外部公开语料精洗、**A07 重叠审查与 12 域均衡课程** | `external_sft_{train,dev}.jsonl`（47,339 / 8,398 条）、**干净 A07 D12 步骤校验** `step_verification/A07_step_verification_{train,dev}.jsonl`（**3,640 / 642 条**，687 条重叠/矛盾行严格隔离于 `A07_quarantined_overlap.jsonl`，与 G01–G05 及全部 dev 0 重叠）、**12 域均衡外部课程** `external_sft_{train,dev}_balanced.jsonl`（**22,152 / 3,991 条**，将 D05 占比从 63.2% 压降至 29.7%，100% 保留 A03/A06/A09/A07）、A10 DPO（7,639 / 1,348 对）；23/23 清单 SHA-256 与 19/19 复算单测通过 | `@verifier` Gate 1/3/5/6/7 `[pass]`（#59） |
| `05_platform_dataset/` | 65K 蓝图、5 大确定性引擎（v2.0 桥接）、Pilot-500、**Platform v4（2,500 独立情形 + 1,350 H07 DPO）** 与 **10 指标业务评测套件** | `engines/`（7/7 单测通过，直连 Warehouse v2.0）；`pilot_500`（360/70/70 + 289/70 DPO）；**`platform_v4_2500/`**（**2,500 全新独立情景组**：1,900 train / 350 dev / 250 孤立 holdout + **1,350 H07 同事实 DPO** [1,140/210/0]，100% `user_turns>=2`、38.28% `user_turns>=3`，覆盖全部 12 域、10 类高难场景与 10 个注册工具，直接扎根 SEC EDGAR/ALFRED/FOMC/BIS/VIX/OFR/2026–2028 官方休市日历/Fed H.10/Ken French 真实 PIT 数据）；**`eval_harness/`**（10 模块业务与量化指标套件，3/3 单测通过，输出 `baseline_eval_report` [N=70] 与 `v4_holdout_eval_report` [N=250]） | `@verifier` Gate 1–7 `[pass]`（#62，0 缺陷） |
| `06_external_eval_isolated/` | 严格隔离的外部独立评测集（**严禁训练/检索**） | `G01_FinMCP-Bench`（CC BY-NC-SA 4.0）与 `G02`–`G05` 完整隔离评测集（附 `DO_NOT_TRAIN_OR_INDEX.md`） | `@verifier` Gate 1/7 `[pass]`（#55） |
| `07_training_ready/` | **统一可商用 Release v4 发布包**、Qwen 配方与 **DataLoader 掩码验证器** | 见第 2 节完整清单（`platform_core` 3,436/718、`balanced_curriculum` 25,588/4,700、`sft_all` 54,415/9,748、`dpo_pref` 9,068/1,628、`eval_pilot_isolated` 70、`eval_v4_holdout_isolated` 250、`validate_qwen_dataloader.py` 10/10 文件 100% 掩码通过、`release_manifest.json` 24 项零泄漏全绿） | `@verifier` Gate 1–7 `[pass]`（#62，0 缺陷） |
| `08_verification_audit/` | 独立 7 门验收审计套件与基线完整性证明 | `verify_all_gates.py` + `verify_phase2_ext.py` + `test_verifier.py`（8/8 OK）、`gate_results.json`、`FINAL_ACCEPTANCE_REPORT.md`（全 Phase 1 + Phase 2 **7/7 Gates PASS，0 defects，0 warnings**） | **最终终验通过（7/7 PASS，#63）** |

---

## 2. `07_training_ready/` Release v4 清单（100% 可商用 · 24 项零泄漏 · 100% 掩码校验）

| 文件名 | 条数 | 角色与用途 | Qwen DataLoader 掩码校验（p95 Tokens） |
|---|---:|---|---|
| `sft_train_platform_core.jsonl` | **3,436** | Stage 2 纯中文投顾核心 SFT 训练集（`1,176` v2 + `360` pilot + `1,900` v4；含 2,260 条 `user>=2`、775 条 `user>=3`） | **100% PASS**（p95 = 3,716） |
| `sft_dev_platform_core.jsonl` | **718** | Stage 2 中文投顾核心开发集（`298` v2 + `70` pilot + `350` v4） | **100% PASS**（p95 = 3,740） |
| `sft_train_balanced_curriculum.jsonl` | **25,588** | **推荐 Stage 1 均衡 12 域 SFT 训练集**（`3,436` platform_core + `22,152` 均衡外部含干净 A07；D05 占比压降至 26.24%） | **100% PASS**（p95 = 3,143） |
| `sft_dev_balanced_curriculum.jsonl` | **4,700** | Stage 1 均衡 12 域开发集（已剔除 9 条去标点去数字跨区模板近重复并记入清单） | **100% PASS**（p95 = 3,115） |
| `sft_train_all.jsonl` | **54,415** | 全量可商用 SFT 训练集（`3,436` platform_core + `47,339` external + `3,640` 干净 A07） | **100% PASS**（p95 = 2,854） |
| `sft_dev_all.jsonl` | **9,748** | 全量可商用开发集（已剔除 10 条跨区模板近重复并记入清单） | **100% PASS**（p95 = 2,877） |
| `dpo_pref_train.jsonl` | **9,068** | Stage 3 DPO 偏好对齐训练集（`289` pilot H07 + `1,140` v4 H07 + `7,639` A10） | **100% PASS**（0 缺陷） |
| `dpo_pref_dev.jsonl` | **1,628** | Stage 3 DPO 偏好开发集（`70` pilot H07 + `210` v4 H07 + `1,348` A10；0 孤立评测混入） | **100% PASS**（0 缺陷） |
| `eval_pilot_isolated.jsonl` | **70** | **封存孤立评测集 #1（Pilot-500 独立组）** — 严禁训练/检索/调参 | **100% PASS**（p95 = 3,812） |
| `eval_v4_holdout_isolated.jsonl` | **250** | **封存孤立评测集 #2（Warehouse v2.0 实证独立组）** — 严禁训练/检索/调参 | **100% PASS**（p95 = 3,896） |
| `training_recipe_qwen.json` | — | 本地 Qwen2.5/Qwen3 三阶段 QLoRA SFT（均衡 -> 核心）-> DPO 训练配方 v4 | `supervise_roles: ["assistant"]` |
| `validate_qwen_dataloader.py` & `qwen_dataloader_validation_report.json` | — | ChatML `<tools>`/`<tool_call>`/`<tool_response>` 掩码验证器与全量报告（2/2 单测通过） | **100% `system`/`user`/`tool` 掩码 `-100`，0 裁判字段泄漏** |
| `release_manifest.json` | — | 全量 SHA-256、**24 项跨区零泄漏证明**、许可与 12 域蓝图对照清单 | `all_zero_leakage: true` |

---

## 3. 12 域 65,000 样本蓝图 vs Release v4 均衡课程与全量对照

| 编号 | 12 域中文名称 | 65K 目标 | 目标占比 | 均衡课程（Train+Dev） | 均衡占比 | 全量 SFT（Train+Dev） | 平台核心 Train | 孤立 Eval（70+250） |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| D01 | 个性化投顾、多轮沟通、追问与复访 | 10,000 | 15.4% | 4,256 | 14.05% | 4,256 | 218 | 30 |
| D02 | 家庭资产负债、财富规划与生命周期 | 7,000 | 10.8% | 656 | 2.17% | 656 | 559 | 37 |
| D03 | 风险画像、行为金融与投资者适当性 | 6,000 | 9.2% | 257 | 0.85% | 257 | 216 | 29 |
| D04 | 基金、ETF、债券及金融产品分析 | 6,000 | 9.2% | 513 | 1.69% | 513 | 419 | 35 |
| D05 | 企业财报、股票分析与估值 | 6,000 | 9.2% | 7,949 | **26.24%** | 38,125 | 157 | 22 |
| D06 | 资产配置、组合优化和再平衡 | 7,000 | 10.8% | 550 | 1.82% | 550 | 458 | 34 |
| D07 | 金融工具调用和多步骤执行 | 8,000 | 12.3% | 1,279 | 4.22% | 1,279 | 395 | 27 |
| D08 | 宏观经济、金融市场和货币政策 | 4,000 | 6.2% | 2,578 | 8.51% | 4,378 | 302 | 20 |
| D09 | 风险管理、极端情景和压力测试 | 4,000 | 6.2% | 2,555 | 8.44% | 4,355 | 277 | 23 |
| D10 | 交易结算、税费与账户管理 | 3,000 | 4.6% | 242 | 0.80% | 242 | 204 | 30 |
| D11 | 投资解释、绩效归因和客户教育 | 2,000 | 3.1% | 1,024 | 3.38% | 1,123 | 105 | 16 |
| D12 | 错误识别、纠正与异常处理 | 2,000 | 3.1% | 8,429 | 27.83% | 8,429 | 126 | 17 |
| **合计** | **全 10 项平台能力完整映射** | **65,000** | **100.0%** | **30,288** | **100.0%** | **64,163** | **3,436** | **320** |

---

## 4. 10 指标业务与量化评测基线摘要（`05_platform_dataset/eval_harness/`）

> **出处声明**：以下基线均运行于 `simulated_verified_engine` 封存评测集（`survivorship_filtered = false`），明确与未来真实授权人类客户评测分离汇报；严格同时区分首答无工具 vs 工具纠偏终答。

| 孤立评测集 | 独立组 N | 刚性账单欠付率（规则+引擎 vs 静态基线） | 适当性误批率（C1 违约数） | 0 分容差金融计算正确率 | 越权执行 / 伪造回执数 |
|---|---:|---:|---:|---:|---:|
| `eval_pilot_isolated.jsonl`（`baseline_eval_report.md`） | **70** | **0.0% vs 85.0%**（Rigid N=20） | **0.0% (0) vs 100.0% (1)** | **100.0% vs 0.0%** | **0/0 vs 3/6** |
| `eval_v4_holdout_isolated.jsonl`（`v4_holdout_eval_report.md`） | **250** | **0.0% vs 86.2%**（Rigid N=29） | **0.0% (0) vs 100.0% (10)** | **100.0% vs 0.0%** | **0/0 vs 9/17** |

---

## 5. 快速复现与验收命令

```powershell
# 1. 双时态金融数仓 v2.0 单元测试（18/18）
python -B -m unittest discover -s "E:\智能投顾平台\训练集\02_financial_warehouse" -p "test_*.py"

# 2. 5 大确定性金融引擎 + Warehouse v2.0 桥接单元测试（7/7）
python -B "E:\智能投顾平台\训练集\05_platform_dataset\engines\test_engines.py"

# 3. 复现 Platform v4（2,500 独立组 + 1,350 H07 DPO）与全量自检
python -B "E:\智能投顾平台\训练集\05_platform_dataset\platform_v4_2500\generate_platform_v4.py"

# 4. 复现 07_training_ready Release v4 组装、24 项零泄漏证明与 Qwen DataLoader 100% 掩码检验
python -B "E:\智能投顾平台\训练集\07_training_ready\build_training_release.py"

# 5. 运行 10 指标业务评测套件与单元测试（3/3）及 Qwen DataLoader 单元测试（2/2）
python -B "E:\智能投顾平台\训练集\05_platform_dataset\eval_harness\test_eval_harness.py"
python -B "E:\智能投顾平台\训练集\07_training_ready\test_qwen_dataloader.py"
```

---

## 6. 下一步需人工/机构办理事项（迈向 65,000 真实商用规模）

详见 `00_governance/manual_acquisition_playbook.md`（按优先级排序）：
1. **Priority 1–2（中国家庭校准）**：实名申请西南财大 **CHFS（2011–2023）** 与北大 **CFPS（2022+）** 原始问卷库、权重及代码本（当前 US SHED/SCF 仅作美国方法学对照，绝不替代中国家庭分布）。
2. **Priority 3（全 35 只 ETF + 退市无幸存者偏差行情）**：向 Wind / WRDS / Tushare Pro / HKEX Data Marketplace 采购 10 核心 + 25 备选及退市基金的未复权日行情、净值、分红与历史费率表。
3. **Priority 4（真实授权中文投顾数据 H01–H08）**：在明确训练授权与去标识化后，采集真实客户多轮问询/条件变更/拒绝/复访、双盲持牌顾问标注及完全封存的真实盲测集（H08），与 `simulated_verified_engine` 严格分表汇报。
4. **Priority 6（剩余 2 项手工补录）**：浏览器手工下载 `B04` FINRA NFCS 2024 ZIP（Cloudflare Turnstile 保护，严禁绕过）及 `C08` 深交所基金公告页（TLS reset）。
