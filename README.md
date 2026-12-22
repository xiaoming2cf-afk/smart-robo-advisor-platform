# Aurelia Wealth · 曜金智投

> **Swiss Private Wealth Discipline × Institutional Quantitative AI**  
> 私人银行级 AI 智能投顾平台 —— 集机构级量化配置引擎、WebGL2 三维交互渲染、五智能体投研委员会（含真实风控一票否决回炉机制）与 4 体制 Markov-GARCH 动态闭环仿真沙盒于一体的全栈财富管理工作台。

[![React 19](https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=white)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6?style=flat-square&logo=typescript&logoColor=white)](https://www.typescriptlang.org)
[![Vite](https://img.shields.io/badge/Vite-Tailwind_v4-646CFF?style=flat-square&logo=vite&logoColor=white)](https://vitejs.dev)
[![FastAPI](https://img.shields.io/badge/FastAPI-SciPy_SLSQP-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Three.js WebGL2](https://img.shields.io/badge/Three.js-WebGL2_3D-D6B36A?style=flat-square&logo=threedotjs&logoColor=white)](https://threejs.org)
[![Playwright QA](https://img.shields.io/badge/Playwright_QA-27%2F27_Views_Passed-10B981?style=flat-square&logo=playwright&logoColor=white)](scripts/visual_qa.py)

---

## 品牌定位与核心价值 · Brand & Positioning

**Aurelia Wealth · 曜金智投** 定位为面向进阶新中产、高净值私人财富、稳健退休养老与新生代全球配置客群的**机构级买方智能投顾平台**。

- **绝对买方立场与费率透明（Fiduciary Alignment）**：底层穿透 10 只全球高流动性低费率 ETF（美股大盘/科技、沪深 300、恒生科技、发达市场、美债、中国国债、黄金、REITs、美元短债现金），实时追踪加权管理费（TER）与 10 年费率拖累节省。
- **机构级量化民主化（Institutional Quant）**：内建实时可交互的 **Markowitz 均值-方差有效前沿（MVO）**、**Black-Litterman 宏观观点叠加** 与 **全天候风险平价（ERC）**，前端纯 TypeScript 求解器与 Python `scipy.optimize.minimize` (SLSQP) 严格交叉验证（数值精度达 `< 1e-6` / 跨语言误差 `< 1e-4`）。
- **多智能体投研制衡（5-Agent Investment Committee）**：模拟顶级私行投决会流程，5 名职责正交的智能体通过 SSE 实时流式辩论、调用真实 SciPy 量化工具，并在 `RiskGuardian`（空头风控官）触及硬红线时触发真实 **`VETO` 一票否决 → 第 2 轮带约束重算 → 第 3 轮复审通过** 闭环。
- **动态闭环行为金融仿真（Closed-Loop SimLab）**：在 **4 体制马尔可夫切换 + GARCH(1,1) 波动聚类 + Student-$t$ 肥尾** 市场环境中，同路径实时对比 `Autonomous Agent（曜金智能体）` vs `Buy & Hold（静态持有）` vs `Panic/FOMO Investor（情绪追涨杀跌）`，提供可审计的反事实 Alpha 归因。
- **博物馆级双主题视觉工艺**：支持 **Obsidian Private Vault（曜黑私行暗色）** 与 **Alabaster Editorial（象牙编排浅色）** 一键切换，所有数值采用 `tabular-nums` 等宽金融排版。

### 架构与研究文档 · Architecture & Research Docs

| 文档 | 内容概述 |
| :--- | :--- |
| [`docs/01-github-research.md`](docs/01-github-research.md) | 开源智能投顾与量化金融生态调研、许可证防线分析、本地环境审计与技术栈选型规范 |
| [`docs/02-product-architecture.md`](docs/02-product-architecture.md) | 品牌定位、4 类目标客群画像、10 资产全球 ETF 宇宙（Cholesky 正定验证相关矩阵）、全链路量化方法论与功能蓝图 |
| [`docs/03-design-system.md`](docs/03-design-system.md) | 曜黑/象牙双主题 Design Tokens、字体层级、WebGL2 / ECharts / Lightweight Charts 专业渲染规范与 Playwright 视觉验收标准 |
| [`docs/04-agents-and-simulation-architecture.md`](docs/04-agents-and-simulation-architecture.md) | 5-Agent 投研委员会状态机、真实工具集与 VETO 机制、4 体制 Markov-GARCH-Student-$t$ 闭环仿真架构及 REST/SSE 接口契约 |

---

## 精选渲染展示 · Visual Showcase

> 以下截图均由 `scripts/visual_qa.py` 在 **硬件 WebGL2（`device_scale_factor=2`）** 真实全栈环境中渲染并经过逐帧人工与自动化视觉审计。

### 1. 总览驾驶舱 — 曜黑私行暗色 vs 象牙编排浅色（Three.js WebGL2 3D 资本星轨 + TradingView Lightweight Charts v5）

![Wealth Cockpit Dark Mode](docs/screenshots/01-cockpit-dark.png)

![Wealth Cockpit Light Mode](docs/screenshots/08-cockpit-light.png)

### 2. 组合实验室 — WebGL2 3D 风险-收益-夏普有效前沿曲面（`FrontierSurface3D`）

![Portfolio Lab 3D WebGL2 Frontier Surface](docs/screenshots/03-frontier-3d-dark.png)

### 3. 五智能体投研委员会 — 实时 SSE 辩论、风控 `VETO` 回炉与 CIO 投决会决议书

![Five-Agent Investment Committee Council](docs/screenshots/05-agent-council-dark.png)

### 4. 动态闭环仿真沙盒 — 4 体制 Markov + GARCH(1,1) + Student-$t$ 三轨同路径对照

![Closed-Loop Simulation Sandbox](docs/screenshots/04-simulation-sandbox-dark.png)

### 5. 智能再平衡与税务优化 — 偏离度雷达、一键调仓与 30 天洗售合规 TLH 收割

![Smart Rebalance and TLH Center](docs/screenshots/07-rebalance-tlh-dark.png)

<details>
<summary><strong>查看更多渲染截图（组合实验室 2D 视图 / 行为风险 DNA 测评 / 浅色组合实验室 / 390px 移动端适配）</strong></summary>

#### 组合实验室（MVO / Black-Litterman / Risk Parity + 10×10 相关性热力图）
![Portfolio Lab Split Dark](docs/screenshots/02-portfolio-lab-dark.png)

#### 组合实验室（Alabaster Editorial 浅色模式）
![Portfolio Lab Light](docs/screenshots/09-portfolio-lab-light.png)

#### 行为金融 KYC 风险 DNA 测评与多目标资金桶
![Behavioral Risk DNA Studio](docs/screenshots/06-risk-dna-dark.png)

#### 390×844 移动端响应式适配（零横向溢出）
![Mobile Cockpit Dark](docs/screenshots/10-mobile-cockpit-dark.png)

</details>

---

## 全栈技术架构 · Full-Stack Architecture

```mermaid
flowchart TB
    subgraph FE["Frontend — React 19 + TypeScript + Vite + Tailwind CSS v4 (src/)"]
        Shell["AppShell / TopBar (PyEngine Live 探测) / Sidebar / Ctrl+K CommandPalette / ErrorBoundary"]
        Pages["8 大核心交互工作区<br/>Cockpit · Risk DNA · Portfolio Lab · Simulation Lab<br/>Rebalance & TLH · Assets & Ledger · Agent Council · AI Copilot"]
        Viz["专业金融与三维渲染层 (src/components/viz/)<br/>Three.js WebGL2 3D · TradingView Lightweight Charts v5 · Apache ECharts v6"]
        LocalQuant["纯 TypeScript 零延迟量化引擎 + Zustand 统一状态源<br/>(后端离线时自动无缝回退 Local Quant Engine)"]
    end

    subgraph BE["Backend — Python FastAPI + NumPy/SciPy (backend/)"]
        API["FastAPI REST + SSE Streaming API (:8000)<br/>/api/health · /api/quant/* · /api/agents/* · /api/simulation/*"]
        SciPy["SciPy SLSQP 量化求解器<br/>MVO · He-Litterman BL · ERC Risk Parity · 5,000-Path Vectorized MC"]
        Council["Aurelia Agent Council (5-Agent 状态机)<br/>Macro → Quant → Risk (Hard VETO) → Execution/Tax → CIO"]
        SimLab["Aurelia SimLab (闭环仿真引擎)<br/>4-Regime Markov + GARCH(1,1) + Student-t (df=5) 三轨对照"]
        LLM["可选 BYOK LLM 增强层<br/>OpenAI / Gemini / DeepSeek (Tool-First 确定性兜底)"]
    end

    Pages --> Viz
    Pages <--> LocalQuant
    Shell <-->|"Vite /api 代理 (REST + SSE)"| API
    API --> SciPy
    API --> Council
    API --> SimLab
    Council --> SciPy
    Council -.->|"可选自然语言润色"| LLM
    SimLab --> SciPy
```

### 八大核心交互工作区 · 8 Interactive Workspaces

| 路由模块 | 核心功能与量化渲染能力 |
| :--- | :--- |
| **1. 总览驾驶舱 (`Wealth Cockpit`)** | 4 客群画像一键切换、动画净值与风险指标条、**Three.js WebGL2 3D 资本星轨 (`CapitalConstellation3D`)**、**TradingView Lightweight Charts v5** 多基准收益与水下回撤图、资产偏离预警与 CIO 日报 |
| **2. 行为风险 DNA 测评 (`Risk DNA Studio`)** | 8 维行为金融 KYC 问卷、前景理论浮亏耐受度推演、**Min-Cap 信义保护护栏**（客观承载力自动封顶主观偏好）、实时评分仪表盘、6 维行为雷达图、多目标财富资金桶管理 |
| **3. 组合实验室 (`Portfolio Lab`)** | **Markowitz MVO**（GMVP / 最大夏普 / 风险效用）、**Black-Litterman** 6 维宏观观点滑块、**风险平价（ERC）**、2D 有效前沿与 **WebGL2 3D 夏普曲面 (`FrontierSurface3D`)**、权重 vs 风险贡献归因、10×10 相关性热力图 |
| **4. 闭环仿真与压力测试 (`Simulation Lab`)** | **Tab 1 动态闭环沙盒**：4 体制 Markov + GARCH(1,1) + Student-$t$ 市场生成器，支持播放/暂停/单步/倍速与中途危机冲击注入，三轨对比并输出反事实 Alpha 归因；**Tab 2 蒙特卡洛推演**：后端 5,000 路径 NumPy（本地 1,200 路径 TS）置信锥、通胀真实/名义切换与目标达成概率；**Tab 3 历史压力测试**：6 大危机/宏观情境（2008 金融危机、2015 A 股股灾、2020 疫情冲击、2022 激进加息、滞胀、AI 生产力繁荣） |
| **5. 智能再平衡与税务优化 (`Rebalance & TLH`)** | 实时持仓偏离度监测、全量再平衡与**新增现金流无摩擦再平衡**双模式调仓单生成、**30 天洗售规则合规 TLH 税务亏损收割**（自动匹配替代 ETF 锁定节税 Alpha）、10 年费率拖累对比 |
| **6. 资产与精选 ETF 池 (`Assets & Ledger`)** | 10 只全球大类 ETF 全景穿透（`TanStack Table` 排序/筛选 + 高清 `MiniSparkline` + ESG 与成本剖析）、完整审计追踪的模拟交易与 TLH 执行台账 |
| **7. 五智能体投研委员会 (`Agent Council`)** | `MacroStrategist`、`QuantAllocator`、`RiskGuardian`、`ExecutionTax`、`CIO` 五智能体 **SSE 实时流式辩论**，真实调用 SciPy 工具并透明展示工具轨迹；支持 **严格风控审计模式** 触发真实 `VETO` 一票否决与第 2 轮重算，一键应用投决会共识配置 |
| **8. AI 投顾专家 (`AI Wealth Copilot`)** | 独立工作台 + 全局抽屉 + `Ctrl+K` 命令面板，实时感知当前持仓/偏离/夏普/TLH 状态，输出量化归因与一键可执行指令卡，并支持可选 BYOK LLM（OpenAI / Gemini / DeepSeek） |

### 工程质量与自动化验收矩阵 · Quality & Verification Summary

| 验证维度 | 验收结果 | 验证命令 |
| :--- | :--- | :--- |
| **TypeScript & 生产构建** | `tsc -b && vite build` 退出码 `0`（`3520 modules`，0 errors，0 warnings，Vendor 智能分包） | `npm.cmd run build` |
| **量化跨语言数值精度验证** | TS 求解器 vs Python `scipy.optimize` (SLSQP) 全面通过（GMVP / Max-Sharpe / Utility / BL / ERC 均 `< 1e-4`，核心优化精度 `< 1e-6`，相关矩阵 Cholesky 严格正定） | `python scripts/verify_quant.py` |
| **FastAPI 后端测试套件** | **10 / 10 PASSED**（覆盖 `/api/health`、SLSQP 优化、5-Agent 同步 & SSE 流式 VETO 闭环、Markov-GARCH 三轨仿真、5,000 路径蒙特卡洛、AI 投顾问答） | `python -m pytest backend/tests/test_api.py -v` |
| **Playwright 全栈 WebGL2 视觉 QA** | **27 / 27 视图 PASSED**（1440×900 暗/浅 + 1920×1080 + 390×844 移动端）、**50 / 50 Canvas 非空白渲染通过**、**4 / 4 端到端交互流通过**、`0 console.error`、`0 pageerror`、`0px` 横向溢出 | `python scripts/visual_qa.py` |

---

## 目录结构 · Project Structure

```text
├── backend/                          # Python FastAPI 机构级量化、多智能体与闭环仿真后端
│   ├── main.py                       # FastAPI 入口与 7 个 REST/SSE 接口
│   ├── schemas.py                    # Pydantic v2 请求/响应模型
│   ├── data_universe.py              # 与前端 100% 对齐的 10-ETF 宇宙、相关性矩阵与客群预设
│   ├── quant_service.py              # SciPy SLSQP (MVO/BL/ERC) + 5,000 路径向量化蒙特卡洛
│   ├── agents/                       # 5-Agent 投研委员会 (committee/tools/chat/llm_client)
│   ├── simulation/                   # Markov+GARCH+Student-t 市场生成器与三轨闭环仿真
│   ├── tests/test_api.py             # 10 项端到端后端测试
│   └── requirements.txt              # Python 后端依赖
├── src/                              # React 19 + TypeScript + Tailwind v4 前端应用
│   ├── pages/                        # 8 大核心交互页面
│   ├── components/
│   │   ├── viz/                      # Three.js WebGL2 (3D 星轨/前沿曲面)、Lightweight Charts v5、ECharts v6
│   │   ├── ui/                       # 奢华玻璃态基础组件 (GlassCard/KpiMetric/GoldButton/LuxurySlider 等)
│   │   ├── layout/                   # AppShell / Sidebar / TopBar / CommandPalette / ErrorBoundary
│   │   └── copilot/                  # 升级版全局浮动 AI 投顾抽屉
│   ├── quant/                        # 纯 TypeScript 机构级量化引擎 (离线无缝兜底)
│   ├── services/apiClient.ts         # FastAPI REST + SSE 流式客户端与优雅降级层
│   ├── store/useWealthStore.ts       # Zustand 统一全局财富状态源
│   ├── data/assets.ts                # 10 只全球 ETF、历史净值、客群与税务批次数据
│   └── types/                        # 完整严格 TypeScript 类型系统
├── scripts/
│   ├── verify_quant.py               # TS 量化引擎 vs Python SciPy 数值一致性验证脚本
│   └── visual_qa.py                  # Playwright + WebGL2 全栈 27 视图自动化视觉 QA 脚本
└── docs/
    ├── 01-github-research.md
    ├── 02-product-architecture.md
    ├── 03-design-system.md
    ├── 04-agents-and-simulation-architecture.md
    └── screenshots/                  # 10 张高分辨率双主题与 3D 渲染实景截图
```

---

## 快速启动 · Quick Start

### 环境要求
- **Node.js** `>= 20`（推荐 `22+` / `24+`）
- **Python** `>= 3.11`（推荐 `3.12+` / `3.13+`）
- *Windows PowerShell 提示*：若系统策略限制 `.ps1` 执行，请统一使用 `npm.cmd` 与 `npx.cmd`。

### 1. 启动 Python FastAPI 智能体与量化后端

```powershell
# 安装 Python 后端依赖（若尚未安装）
pip install -r backend/requirements.txt

# 启动 FastAPI 服务（默认监听 http://127.0.0.1:8000）
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

> **可选 BYOK 大模型润色**：后端默认采用 **Tool-First 确定性量化推理**，无需任何 API Key 即可完整运行 5-Agent 投研委员会与 AI 投顾。如需开启 LLM 报告润色，可在启动后端前配置环境变量 `AURELIA_LLM_PROVIDER`（`openai` / `gemini` / `deepseek`）、`AURELIA_LLM_API_KEY`、`AURELIA_LLM_MODEL`，或在前端页面中动态传入。

### 2. 安装并启动前端开发服务器

打开新终端窗口：

```powershell
# 安装依赖并启动 Vite 开发服务器（自动将 /api 代理至 http://127.0.0.1:8000）
npm.cmd install
npm.cmd run dev
```

启动后访问终端输出的地址（默认 `http://localhost:5173`）。当后端在线时，顶栏状态胶囊将点亮为 **`PyEngine Live`**；若仅启动前端，系统会自动平滑降级至 **`Local Quant Engine`** 并保持全部交互可用。

### 3. 运行全套量化、后端与全栈视觉验证

```powershell
# 1) 交叉验证 TypeScript 量化引擎 vs Python SciPy SLSQP 数值精度
python scripts/verify_quant.py

# 2) 运行 FastAPI 后端 10 项 API / Multi-Agent / Simulation 自动化测试
python -m pytest backend/tests/test_api.py -v

# 3) 构建生产包并运行 Playwright 全栈 WebGL2 + 27 视图端到端视觉 QA
npm.cmd run build
python scripts/visual_qa.py
```

---

## 风险与合规提示 · Disclaimer

> 本平台所有历史回测、有效前沿曲线、压力测试情境、蒙特卡洛路径、马尔可夫闭环仿真及多智能体投研决议均基于资本市场长期假设（CMAs）与量化数学模型生成，交易与税务亏损收割（TLH）均处于 **`Paper Advisory Execution`（模拟投顾沙盒执行）** 模式，仅供产品研究、量化演示与教育参考，不构成任何实际证券投资建议或收益保证。
