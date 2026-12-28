# 智能投顾虚拟仿真实验平台

[教学部署与使用](docs/教学部署与使用.md) · [实验评分与复核](docs/实验评分.md) · [本机教学入口](http://127.0.0.1:8088/) · [在 Render 部署](https://render.com/deploy?repo=https://github.com/xiaoming2cf-afk/smart-robo-advisor-platform)

学生按风险角色完成四期虚拟交易，逐笔查看六维得分，按期复盘并打印总报告。教师可管理多个班级、核查每名学生的持仓与成交记录，按班级或全平台导出 Excel。只有主管理员可以审核教师申请、授予或撤回教师的管理员权限。

已有项目环境时，在 PowerShell 运行 `.\scripts\start-lab.ps1 -Rebuild`。初次安装、管理员首次登录、本机与局域网访问见上方教学说明。Render 蓝图只部署 Web 服务，通过私密的 `LAB_DATABASE_URL` 连接长期保存数据的外部 PostgreSQL。推荐与服务同区域的 [Neon Free](https://neon.com/pricing)。主管理员可从「个人账户」下载完整备份，恢复步骤见[教学部署与使用](docs/教学部署与使用.md)。

---

## 原有投研工作区与历史资料

以下为独立的研究和训练功能说明。教学平台中，安装全量依赖并以 `-Research` 启动后，主管理员可打开「投研工具」。历史评测数据、示例地址和演示账户不属于学生实验记录。

[微调模型恢复与部署](docs/微调模型恢复与部署.md) · [模型与前端下载](https://github.com/xiaoming2cf-afk/smart-robo-advisor-platform/releases/tag/qwen35-4b-adapters-20261225) · [逐文件 SHA-256 清单](training/adapter_release.json)

## Aurelia Wealth · 曜金智投

[投顾对话的业务复核](docs/投顾对话业务复核.md) 已接入网页。回答标明来源，支持展开查看本次用到的用户陈述。程序复核结果与训练评测分开记录。

[第三轮训练对照与失败分析](docs/投顾训练第三轮对照.md) 已更新。逐轮修正编码的候选在原题通过 0/17，在 10 道新题通过 1/10，未上线。网页保留第二轮的历史评分。

[本机预览](http://127.0.0.1:4173/)　·　[图表操作和验收说明](docs/图表与任务复核.md)　·　[续训对照](docs/两组续训对照与界面验收.md)

资产总览按账户展示组合、模拟收益、资产分布和持仓。点日期旁的放大按钮，可以对照 60/40 基准、切换数据表并导出图片。「模型与数据 → 评测与数据来源」分开展示 17 道业务题和历史工程报告。

![资产总览](docs/screenshots/1536-overview-20261224.png)

> **Swiss Private Wealth Discipline × Institutional Quantitative AI × Enterprise Qwen3.5-4B Platform**  
> 私人银行级 **10 工作区企业版 AI 智能投顾平台** —— 融合 **Qwen3.5-4B（BF16 DoRA / NF4 QLoRA + Fin-R1 GRPO + XGrammar）** 本地化模型工场、**LangGraph StateGraph** 编排引擎、**BGE-M3 + FAISS + BM25** 混合知识库、**DuckDB + Parquet** 数据血缘仓、**SQLite WAL** 长期记忆与 **Feedback-to-DPO** 闭环、**PyMuPDF + OCR 会计恒等式校验**、**CVXPY Hard-CVaR / HRP / Causal HMM / LightGBM / DCC-GARCH** 计量预测回测引擎，以及 **Three.js WebGL2** 三维交互渲染。

[![React 19](https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=white)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6?style=flat-square&logo=typescript&logoColor=white)](https://www.typescriptlang.org)
[![Vite](https://img.shields.io/badge/Vite-Tailwind_v4-646CFF?style=flat-square&logo=vite&logoColor=white)](https://vitejs.dev)
[![FastAPI](https://img.shields.io/badge/FastAPI-18_Endpoints-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Qwen3.5-4B](https://img.shields.io/badge/Qwen3.5--4B-DoRA_%2F_QLoRA_%2F_GRPO-D6B36A?style=flat-square)](docs/本地模型训练与部署方案.md)
[![Pytest](https://img.shields.io/badge/Backend_Pytest-42%2F42_PASSED-10B981?style=flat-square)](backend/tests/)
[![Eval KPI](https://img.shields.io/badge/Engineering_KPIs-10%2F10_PASS-10B981?style=flat-square)](evaluation/benchmark.py)
[![Playwright QA](https://img.shields.io/badge/Playwright_QA-37%2F37_Views_Passed-10B981?style=flat-square&logo=playwright&logoColor=white)](scripts/visual.py)

---

## 品牌定位与核心价值 · Brand & Positioning

**Aurelia Wealth · 曜金智投** 定位为面向进阶新中产、高净值私人财富、稳健退休养老与新生代全球配置客群的**机构级买方智能投顾平台**，同时具备完整的 **零外部 LLM 依赖（`external_llm_dependency = 0`）** 企业级本地大模型研发、数据治理、混合检索与量化计量底座。

- **绝对买方立场与费率透明（Fiduciary Alignment）**：底层穿透 10 只全球高流动性低费率 ETF（美股大盘/科技、沪深 300、恒生科技、发达市场、美债、中国国债、黄金、REITs、美元短债现金），实时追踪加权管理费（TER）与 10 年费率拖累节省。
- **机构级量化与计量预测民主化（Institutional Quant & ML）**：同时提供零延迟前端 TypeScript 量化求解器（与 Python `scipy.optimize` SLSQP 交叉验证误差 `< 1e-4`）以及后端 **Bayesian + LightGBM 风险画像**、**Causal Gaussian HMM 体制识别**、**Purged CV Elastic Net + LightGBM 收益预测**、**GARCH(1,1) + HAR-RV 波动预测与 DCC-GARCH 动态相关阵**、**CVXPY Hard-CVaR（Rockafellar-Uryasev）+ HRP 层次风险平价 + 体制元配置器** 与 **156 周样本外滚动回测（含 DSR）**。
- **多智能体投研制衡与 LangGraph 编排**：内置 **5-Agent 投研委员会（SSE 实时流式辩论 + `RiskGuardian` 硬红线 `VETO` 回炉）** 与 **8 节点 `LangGraph StateGraph` 全链路编排器**，工具回执与引用记录用于核查回答中的数字。
- **企业级 Qwen3.5-4B 模型工场与数据闭环**：完整覆盖 **BF16 DoRA / NF4 QLoRA + 2 阶段 Fin-R1 GRPO + XGrammar 受限 JSON**、**65,000 条 12 域零泄漏数据工场**、**BGE-M3 + FAISS + BM25 RRF 混合 RAG**、**DuckDB + Parquet 100% SHA-256 血缘仓**、**SQLite WAL 长期记忆与 Feedback-to-DPO**、**PyMuPDF + RapidOCR 财报解析与会计恒等式硬校验**，以及 **HP P900 20 目录一键部署脚本**。
- **博物馆级双主题视觉工艺**：支持 **Obsidian Private Vault（曜黑私行暗色）** 与 **Alabaster Editorial（象牙编排浅色）** 一键切换，所有金融指标严格采用 `tabular-nums` 等宽排版。

### 架构与研究文档 · Architecture & Research Docs

| 文档 | 内容概述 |
| :--- | :--- |
| [`docs/开源项目调研.md`](docs/开源项目调研.md) | 开源智能投顾与量化金融生态调研、许可证防线分析、本地环境审计与技术栈选型规范 |
| [`docs/产品架构.md`](docs/产品架构.md) | 品牌定位、4 类目标客群画像、10 资产全球 ETF 宇宙（Cholesky 正定验证相关矩阵）、全链路量化方法论与功能蓝图 |
| [`docs/界面设计规范.md`](docs/界面设计规范.md) | 曜黑/象牙双主题 Design Tokens、字体层级、WebGL2 / ECharts / Lightweight Charts 专业渲染规范与 Playwright 视觉验收标准 |
| [`docs/投顾流程与市场模拟.md`](docs/投顾流程与市场模拟.md) | 5-Agent 投研委员会状态机、真实工具集与 VETO 机制、4 体制 Markov-GARCH-Student-$t$ 闭环仿真架构及 REST/SSE 接口契约 |
| [`docs/本地模型训练与部署方案.md`](docs/本地模型训练与部署方案.md) | 企业级 Qwen3.5-4B 优化蓝图：11 阶段训练路线、65K 12 域零泄漏数据配比、混合 RAG、DuckDB 血缘、SQLite 记忆与 DPO、10 项工程验收 KPI 与 HP P900 20 目录规范 |

---

## 图表查看器

![组合收益与基准](docs/screenshots/1536-chart-20261224.png)

<details>
<summary>展开早期界面存档</summary>

> 以下 **16 张高分辨率截图** 均由 [`scripts/visual.py`](scripts/visual.py) 在 **硬件 WebGL2（`device_scale_factor=2`）+ 真实 FastAPI 后端（`PyEngine Live`）** 环境中渲染，并逐帧完成自动化断言与人工视觉 craft 审计。

### 1. 总览驾驶舱 — 曜黑私行暗色 vs 象牙编排浅色（Three.js WebGL2 3D 资本星轨 + Lightweight Charts v5）

![Wealth Cockpit Dark Mode](docs/screenshots/资产总览深色界面.png)

![Wealth Cockpit Light Mode](docs/screenshots/资产总览浅色界面.png)

### 2. 量化预测与回测实验室 — 暗色 vs 浅色（Bayesian+LGBM / HMM / CVXPY Hard-CVaR / HRP / 156W Walk-Forward）

![Quant ML Lab Dark Mode](docs/screenshots/量化回测深色界面.png)

![Quant ML Lab Light Mode](docs/screenshots/量化回测浅色界面.png)

### 3. Qwen3.5-4B 模型工场 — 训练路线、65K 12 域数据工场与开源许可防火墙

![Qwen3.5 ModelOps Hub Dark](docs/screenshots/模型与数据深色界面.png)

### 4. BGE-M3 + FAISS + BM25 混合知识库与 PyMuPDF/OCR 财报解析（会计恒等式硬校验闸门）

![Hybrid RAG and Financial Report Parser Dark](docs/screenshots/知识检索与财报解析深色界面.png)

### 5. LangGraph 8 节点状态机编排与 SQLite WAL 长期记忆 / Feedback-to-DPO 闭环

![LangGraph Orchestrator and SQLite Memory Dark](docs/screenshots/投顾流程与记忆深色界面.png)

### 6. 10 项工程验收 KPI 记分卡与 DuckDB + Parquet 数据血缘审计

![10 KPI Scorecard and DuckDB Lineage Dark](docs/screenshots/评测与数据来源深色界面.png)

### 7. 组合实验室 3D — WebGL2 风险-收益-夏普有效前沿曲面（`FrontierSurface3D`）

![Portfolio Lab 3D WebGL2 Frontier Surface](docs/screenshots/有效前沿三维视图深色界面.png)

### 8. 五智能体投研委员会 — 实时 SSE 辩论、风控 `VETO` 回炉与 CIO 投决会决议书

![Five-Agent Investment Committee Council](docs/screenshots/投研讨论深色界面.png)

### 9. 动态闭环仿真沙盒 — 4 体制 Markov + GARCH(1,1) + Student-$t$ 三轨同路径对照

![Closed-Loop Simulation Sandbox](docs/screenshots/市场模拟沙盒深色界面.png)

### 10. 智能再平衡与税务优化 — 偏离度雷达、一键调仓与 30 天洗售合规 TLH 收割

![Smart Rebalance and TLH Center](docs/screenshots/组合调整深色界面.png)

<details>
<summary><strong>查看更多渲染截图（组合实验室 2D / 浅色组合实验室 / 行为风险 DNA 测评 / 390px 移动端适配）</strong></summary>

#### 组合实验室（MVO / Black-Litterman / Risk Parity + 10×10 相关性热力图）
![Portfolio Lab Split Dark](docs/screenshots/投资组合分析深色界面.png)

#### 组合实验室（Alabaster Editorial 浅色模式）
![Portfolio Lab Light](docs/screenshots/投资组合分析浅色界面.png)

#### 行为金融 KYC 风险 DNA 测评与多目标资金桶
![Behavioral Risk DNA Studio](docs/screenshots/风险承受能力深色界面.png)

#### 390×844 移动端响应式适配（零横向溢出）
![Mobile Cockpit Dark](docs/screenshots/资产总览移动端深色界面.png)

</details>
</details>

---

## 企业级全栈架构 · Enterprise Architecture

```mermaid
flowchart TB
    subgraph FE["Frontend — React 19 + TypeScript + Vite + Tailwind CSS v4 (src/)"]
        Shell["AppShell / Sidebar (3 组 10 工作区) / TopBar (PyEngine Live) / Ctrl+K CommandPalette / ErrorBoundary"]
        Pages["10 大交互工作区<br/>核心配置: Cockpit · Risk DNA · Portfolio Lab · Rebalance & TLH · Assets & Ledger<br/>智能体与仿真: Simulation Lab · Agent Council · AI Copilot<br/>量化与模型: Quant ML Lab · Qwen3.5 ModelOps Hub"]
        Viz["专业渲染引擎 (src/components/viz/)<br/>Three.js WebGL2 3D · TradingView Lightweight Charts v5 · Apache ECharts v6"]
        LocalQuant["纯 TypeScript 零延迟量化引擎 + Zustand 状态源<br/>(后端离线时自动平滑回退 Local Quant Engine)"]
    end

    subgraph BE["Backend — Python FastAPI + SciPy/CVXPY/LightGBM/LangGraph (backend/)"]
        API["FastAPI REST + SSE API (:8000, 18 Endpoints)<br/>/api/health · /api/quant/* · /api/agents/* · /api/simulation/* · /api/enterprise/*"]
        QuantML["Quant ML 计量与优化引擎 (backend/quant_ml/)<br/>Bayesian+LGBM 风险画像 · Causal HMM · Purged CV Elastic Net+LGBM<br/>GARCH+HAR-RV+DCC-GARCH · CVXPY Hard-CVaR · HRP · 156W Walk-Forward DSR"]
        LG["LangGraph 8 节点 StateGraph & 5-Agent 投委会<br/>VETO 闭环回炉 · Qwen3.5-4B Local Adapter (External LLM = 0)"]
        Data["数据与知识底座<br/>DuckDB+Parquet (100% SHA-256) · BGE-M3+FAISS+BM25 RRF RAG<br/>SQLite WAL 长期记忆+DPO · PyMuPDF+RapidOCR+会计恒等式校验闸门"]
    end

    subgraph MLOPS["Qwen3.5-4B 离线训练与评测闭环 (training/ · evaluation/ · scripts/)"]
        Train["11 阶段训练流水线<br/>NF4 QLoRA (RTX 4060 8GB) / BF16 DoRA (HP P900) · Fin-R1 GRPO · XGrammar"]
        Factory["65K 12 域零泄漏数据工场<br/>许可证防火墙 (EVAL-ONLY 隔离) · SHA-256 去重"]
        Eval["历史工程检查与业务题分开记录<br/>HP P900 20 目录一键初始化脚本"]
    end

    Pages --> Viz
    Pages <--> LocalQuant
    Shell <-->|"Vite /api 代理 (REST + SSE)"| API
    API --> QuantML
    API --> LG
    API --> Data
    LG --> QuantML
    LG --> Data
    Train --> Factory
    Train --> Eval
    Eval -.->|"Artifact 聚合"| API
```

### 十大核心交互工作区 · 10 Interactive Workspaces

| 分组 | 路由模块 | 核心功能与技术亮点 |
| :--- | :--- | :--- |
| **核心配置** | **1. 总览驾驶舱 (`Cockpit`)** | 4 客群画像一键切换、动画净值与风险指标条、**Three.js WebGL2 3D 资本星轨**、**TradingView Lightweight Charts v5** 多基准收益与水下回撤图、CIO 日报 |
| **核心配置** | **2. 行为风险 DNA 测评 (`Risk DNA`)** | 8 维行为金融 KYC 问卷、前景理论浮亏耐受度推演、**Min-Cap 信义护栏**、实时仪表盘、6 维雷达图、多目标财富资金桶 |
| **核心配置** | **3. 组合实验室 (`Portfolio Lab`)** | **Markowitz MVO**、**Black-Litterman** 6 维宏观观点、**Risk Parity (ERC)**、2D 有效前沿与 **WebGL2 3D 夏普曲面 (`FrontierSurface3D`)**、10×10 相关性热力图 |
| **核心配置** | **4. 智能再平衡与税务优化 (`Rebalance & TLH`)** | 实时偏离度监测、全量/新增现金流无摩擦双模式再平衡、**30 天洗售合规 TLH 税务亏损收割**、10 年费率拖累对比 |
| **核心配置** | **5. 资产与精选 ETF 池 (`Assets & Ledger`)** | 10 只全球大类 ETF 全景穿透（`TanStack Table` + `MiniSparkline` + ESG 与成本剖析）、完整审计模拟交易与 TLH 台账 |
| **智能体与仿真** | **6. 闭环仿真与压力测试 (`Simulation Lab`)** | **4 体制 Markov + GARCH(1,1) + Student-$t$** 三轨对照（Play/Pause/Step/冲击注入 + 反事实 Alpha 归因）、后端 **5,000 路径** NumPy 蒙特卡洛、6 大历史危机压力测试 |
| **智能体与仿真** | **7. 五智能体投研委员会 (`Agent Council`)** | 5 智能体 **SSE 实时流式辩论**、真实 SciPy 工具调用轨迹、严格审计触发 **`VETO` 一票否决回炉**、一键应用投决会共识配置 |
| **智能体与仿真** | **8. AI 投顾专家 (`AI Copilot`)** | 独立工作台 + 全局浮动抽屉 + `Ctrl+K` 命令面板，实时感知持仓/偏离/夏普/TLH 状态，输出可执行指令卡与可选 BYOK LLM 润色 |
| **量化与模型** | **9. 量化预测与回测 (`Quant ML Lab`)** | **Bayesian + LightGBM** 风险与恐慌倾向画像（含 TreeSHAP 归因）、**Causal Gaussian HMM** 体制预测、**Purged CV Elastic Net + LightGBM** 收益预测、**GARCH(1,1)+HAR-RV** 与 **DCC-GARCH** 动态相关性、**CVXPY Hard-CVaR + HRP + 体制元配置器**、**156 周样本外滚动回测（含 DSR）** |
| **量化与模型** | **10. Qwen3.5 模型工场 (`ModelOps Hub`)** | **4 标签页企业级控制台**：① Qwen3.5-4B 模型锁定、65K 12 域数据工场、许可证防火墙、11 阶段路线与 20 目录映射；② **实时 BGE-M3+FAISS+BM25 混合 RAG 检索与入库 + PyMuPDF/OCR 财报解析与会计恒等式硬校验**；③ **实时 LangGraph 8 节点编排（含 VETO 闭环）+ SQLite WAL 长期记忆与 Feedback-to-DPO 闭环**；④ **业务题复核、历史工程报告与数据来源** |

### 历史工程和界面检查

下表记录早期版本的结果。当前版本的运行条件、失败记录和验证范围见[图表与任务复核](docs/图表与任务复核.md)。

| 验证维度 | 验收结果 | 验证命令 |
| :--- | :--- | :--- |
| **TypeScript & 生产构建** | `tsc -b && vite build` 退出码 `0`（`3523 modules`，0 errors，0 warnings，Vendor 智能分包） | `npm.cmd run build` |
| **量化跨语言数值精度** | TS 求解器 vs Python `scipy.optimize` (SLSQP) 全面通过（核心误差 `< 1e-4` / `< 1e-6`，Cholesky 严格正定） | `python scripts/quant.py` |
| **FastAPI 全栈后端测试** | **42 / 42 PASSED**（`test_api.py` 10/10、`test_data_rag_memory.py` 14/14、`test_quant_ml_langgraph.py` 10/10、`test_enterprise_api.py` 8/8） | `python -m pytest backend/tests/ -v` |
| **10 项工程 KPI 自动验收** | **10 / 10 PASS**（`ALL_10_KPI_PASS`，涵盖工具调用、数值接地、引文溯源、CVaR 硬约束、RAG、压力测试等） | `python evaluation/benchmark.py` |
| **Playwright 全栈视觉 QA** | **37 / 37 视图 PASSED**（1440×900 暗/浅 + 1920×1080 + 390×844 移动端）、**73 / 73 Canvas 非空白通过**、**8 / 8 真实 E2E 交互流通过**、`0 console.error`、`0 pageerror`、`0 HTTP >= 400`、`0px` 横向溢出 | `python scripts/visual.py` |

---

## 目录结构 · Project Structure

```text
├── backend/                          # Python FastAPI 全栈量化、智能体、数据与编排后端
│   ├── main.py                       # FastAPI 主入口（健康检查、量化/投委会/仿真 + 挂载企业级路由）
│   ├── routers/enterprise.py         # 11 个 /api/enterprise/* 接口 (Warehouse/RAG/Memory/Parser/QuantML/LangGraph/ModelOps)
│   ├── quant_ml/                     # Bayesian+LGBM / HMM / ElasticNet+LGBM / GARCH+HAR-RV+DCC / CVXPY+HRP / 156W Backtest
│   ├── langgraph_engine/graph.py     # 8 节点 LangGraph StateGraph 编排器 + Qwen3.5-4B Local Adapter
│   ├── agents/                       # 5-Agent 投研委员会 (committee/tools/chat/llm_client)
│   ├── simulation/                   # 4 体制 Markov+GARCH+Student-t 市场生成器与三轨闭环仿真
│   ├── warehouse/duckdb_store.py     # DuckDB + Parquet 仓（100% SHA-256 血缘校验）
│   ├── rag/hybrid_kb.py              # BGE-M3 + FAISS + BM25 RRF 混合知识库
│   ├── memory/sqlite_memory.py       # SQLite WAL 长期记忆与 Feedback-to-DPO 导出
│   ├── parser/report_parser.py       # PyMuPDF + RapidOCR 财报解析与会计恒等式硬校验闸门
│   ├── tests/                        # 4 套测试套件（42/42 PASSED）
│   └── requirements.txt              # Python 后端完整依赖
├── training/                         # Qwen3.5-4B 11 阶段训练、65K 12 域数据工场与 15 个 XGrammar Schema
│   ├── environment.py .. export.py
│   ├── config/qwen.yaml
│   ├── data_factory/                 # 零泄漏数据构建与许可证防火墙
│   └── artifacts/                    # 环境报告、模型锁、训练计划、GRPO 审计与 15 个工具 Schema
├── evaluation/                       # 10 项工程 KPI 自动验收基准与最新评测报告
│   ├── benchmark.py
│   └── latest_eval_report.json
├── src/                              # React 19 + TypeScript + Tailwind v4 前端应用
│   ├── pages/                        # 10 大核心交互工作区
│   ├── components/                   # viz (Three.js/ECharts/Lightweight Charts) / ui / layout / copilot
│   ├── quant/                        # 纯 TypeScript 量化引擎（离线无缝兜底）
│   ├── services/                     # apiClient.ts + enterpriseApi.ts
│   ├── store/useWealthStore.ts       # Zustand 统一全局财富状态源
│   └── types/                        # wealth.ts / agentsSim.ts / enterprise.ts
├── scripts/
│   ├── quant.py               # TS 量化引擎 vs Python SciPy 数值一致性验证
│   ├── visual.py                  # Playwright + WebGL2 全栈 37 视图自动化视觉 QA
│   └── layout.py     # HP P900 20 目录企业级架构一键初始化脚本
└── docs/
    ├── 开源项目调研.md
    ├── 产品架构.md
    ├── 界面设计规范.md
    ├── 投顾流程与市场模拟.md
    ├── 本地模型训练与部署方案.md
    └── screenshots/                  # 16 张高分辨率双主题、3D 与企业级控制台实景截图
```

---

## 快速启动与验证 · Quick Start

### 环境要求
- **Node.js** `>= 20`（推荐 `22+` / `24+`）
- **Python** `>= 3.11`（推荐 `3.12+` / `3.13+`）
- *Windows PowerShell 提示*：若系统策略限制 `.ps1` 执行，请统一使用 `npm.cmd` 与 `npx.cmd`。

### 1. 启动全栈应用（Backend + Frontend）

终端 1 — 启动 Python FastAPI 后端（监听 `http://127.0.0.1:8000`）：
```powershell
pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

终端 2 — 安装依赖并启动 Vite 前端（自动将 `/api` 代理至 `http://127.0.0.1:8000`）：
```powershell
npm.cmd install
npm.cmd run dev
```

后端在线时，顶栏状态胶囊显示翡翠绿 **`PyEngine Live`**；仅启动前端时，自动平滑回退至 **`Local Quant Engine`**。

### 2. 运行全套自动化验证与评测

```powershell
# 1) 42 项后端全栈测试 (Quant / Agent Council / Simulation / Warehouse / RAG / Memory / Parser / QuantML / LangGraph)
python -m pytest backend/tests/ -v

# 2) 工程指标评测
python evaluation/benchmark.py

# 3) TS 量化引擎 vs Python SciPy SLSQP 数值交叉验证
python scripts/quant.py

# 4) 构建生产包并运行 37 视图 + 73 Canvas + 8 真实 E2E 交互流 Playwright WebGL2 视觉 QA
npm.cmd run build
python scripts/visual.py
```

### 3. HP P900 20 目录企业级系统一键初始化

```powershell
python scripts/layout.py --target "E:\智能投顾系统"
```

---

## 风险与合规提示 · Disclaimer

> 本平台所有历史回测、有效前沿曲线、压力测试情境、蒙特卡洛路径、马尔可夫闭环仿真、计量预测与多智能体投研决议均基于资本市场长期假设（CMAs）与量化数学模型生成，交易与税务亏损收割（TLH）均处于 **`Paper Advisory Execution`（模拟投顾沙盒执行）** 模式，仅供产品研究、量化演示与教育参考，不构成任何实际证券投资建议或收益保证。
