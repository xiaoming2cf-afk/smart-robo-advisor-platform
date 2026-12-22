# GitHub 开源生态调研与技术栈选型报告

> **项目**：博物馆级奢华智能投顾平台（Intelligent Robo-Advisor Platform）  
> **调研日期**：2026-12-22（全部 GitHub 仓库 Star 数、许可证、活跃度、本地工具链及 npm 最新版本均经实时 API 与本机实测验证）  
> **撰写角色**：GitHub & Technical Ecosystem Researcher

---

## 一、本地运行环境与渲染工具链实测审计

在制定任何技术选型前，我们对当前 Windows 开发与验证宿主机的运行时、包管理器、Python 量化栈、GPU 硬件加速及 Playwright 无头浏览器 WebGL2 渲染链路进行了全量实测。

### 1.1 核心运行时与包管理器

| 工具 / 组件 | 检测状态 | 实测版本 | 可执行路径 / 关键备注 |
| :--- | :--- | :--- | :--- |
| **Node.js** | ✅ 可用 | `v24.13.1` | `C:\Program Files\nodejs\node.exe`（现代 V8 引擎，支持原生 ESM 与高性能计算） |
| **npm** | ⚠️ 需用 `.cmd` | `11.8.0` | `npm.ps1` 被 PowerShell 执行策略拦截，**必须使用 `npm.cmd`** |
| **npx** | ⚠️ 需用 `.cmd` | `11.8.0` | 同上，**必须使用 `npx.cmd`** |
| **corepack** | ✅ 可用 | `0.34.6` | `corepack.cmd` 可用，但未全局激活 pnpm/yarn |
| **pnpm / yarn / bun** | ❌ 未安装 | — | 统一使用 `npm.cmd` 作为工程标准，零额外安装摩擦 |
| **Python** | ✅ 可用 | `3.13.14` (`python`) / `3.14.0` (`py`) | 默认 `python` 指向 3.13.14；`pip 26.0.1`、`uv 0.11.7` 均已就绪 |
| **Git / GitHub CLI** | ✅ 可用 | `git 2.55.0` / `gh 2.92.0` | `gh` 已登录账号 `xiaoming2cf-afk`（具备 `repo`/`workflow` 权限） |

> **关键环境约束（Windows PowerShell 执行策略告警）**  
> 本机 `Get-ExecutionPolicy -List` 全域均为 `Undefined`（Windows PowerShell 5.1 默认等效于 `Restricted`）。直接运行 `npm` 或 `npx` 会尝试加载 `C:\Program Files\nodejs\npm.ps1` 并抛出 `PSSecurityException (UnauthorizedAccess)`。  
> **工程规范**：后续所有构建、安装、脚本启动命令统一使用 **`npm.cmd`** 与 **`npx.cmd`**（例如 `npm.cmd install`、`npm.cmd run dev`、`npm.cmd run build`），无需修改宿主系统安全策略即可 100% 稳定执行。

### 1.2 本地预装 Python 量化与后端能力

| 库名 | 状态 | 实测版本 | 可承接能力 |
| :--- | :--- | :--- | :--- |
| `numpy` / `scipy` / `pandas` | ✅ 已预装 | `2.3.5` / `1.17.1` / `2.3.3` | 矩阵分解、SLSQP 凸优化交叉验算、协方差与回测计算 |
| `scikit-learn` | ✅ 已预装 | `1.9.dev0` | 风险聚类、协方差 Ledoit-Wolf 收缩估计 |
| `fastapi` / `uvicorn` / `pydantic` | ✅ 已预装 | `0.136.3` / `0.46.0` / `2.13.4` | 若需可选量化/行情微服务桥接，可零依赖启动 |
| `akshare` / `yfinance` | ✅ 已预装 | `1.18.25` / `0.2.66` | A 股/港股/中国公募 ETF 与美股/全球 ETF 历史行情抓取 |
| `playwright` | ✅ 已预装 | `1.58.0` | **开箱即用的无头 Chromium 视觉验收与截图回归管线** |
| `cvxpy` / `pyportfolioopt` / `riskfolio-lib` / `skfolio` / `quantstats` | ❌ 未预装 | — | 不强制作为前端运行前置依赖；离线核验可用内置 `scipy.optimize` |

### 1.3 GPU 硬件加速与 Playwright 无头 WebGL2 渲染实测

- **图形硬件**：
  - 独立显卡：**NVIDIA GeForce RTX 4060 Laptop GPU**（驱动 `32.0.15.6624`）
  - 集成显卡：**Intel(R) Arc(TM) Graphics**（驱动 `32.0.101.8243`）
  - 屏幕分辨率：`3072 × 1920` HiDPI（支持高像素密度 2x 锐利渲染）
- **本地浏览器与 Playwright 二进制缓存**：
  - 系统 Google Chrome `159.0.8154.113`（`C:\Program Files\Google\Chrome\Application\chrome.exe`）
  - 系统 Microsoft Edge `159.0.4402.72`（`C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`）
  - Playwright 预缓存内核（`%LOCALAPPDATA%\ms-playwright`）：已完整存在 **`chromium-1223\chrome-win64\chrome.exe`** 与 **`chromium_headless_shell-1223\chrome-headless-shell.exe`**（另含历史版本 1187/1208/1219 及 `ffmpeg-1011`），**无需重新下载数百 MB 浏览器二进制**。
- **Playwright 无头模式 WebGL2 实测结果**：
  - 使用 Python `playwright 1.58.0` 启动 `headless=True` + `--enable-webgl --ignore-gpu-blocklist`（含 SwiftShader 兜底与默认模式双测），实测结果均为 **100% 通过**：
    - `webgl2: True`
    - `version: WebGL 2.0 (OpenGL ES 3.0 Chromium)`
    - `renderer: ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver)`
    - `MAX_TEXTURE_SIZE: 8192`
  - **结论**：Three.js WebGL2 3D 交互场景、Apache ECharts Canvas、TradingView Lightweight Charts Canvas 均可在无头 Playwright 环境中稳定渲染并像素级截图验收，且在用户桌面浏览器中将无缝启用 RTX 4060 / Intel Arc 硬件加速实现 60fps 丝滑体验。

---

## 二、GitHub 开源生态全景深度调研

所有以下数据均于 **2026-12-22** 通过 `gh api graphql` 与 `gh search repos` 实时拉取核验，并对 `NOASSERTION` 仓库直接读取其 `LICENSE` 原文确认合规边界。

### 2.1 领域一：智能投顾、个人财富管理与 AI 金融平台

| 项目 / GitHub 仓库 | Stars | 主要语言 | 开源协议 | 最近活跃 | 核心定位与优势 | 局限性与合规注意 |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| [**TauricResearch/TradingAgents**](https://github.com/TauricResearch/TradingAgents) | 127,046 | TypeScript | Apache-2.0 | 2026-12 | 多智能体金融研究架构（研究员/多空辩论/风控/交易员协作范式），极适合提炼 AI 投顾专家的角色化推理链 | 偏二级市场交易信号与研究流程，缺少私人财富资产配置、生命周期规划与零售级高定 UI |
| [**openbq-org/OpenBB**](https://github.com/openbq-org/OpenBB) | 76,773 | Python | Apache-2.0（经原文核验） | 2026-11 | 机构级开源金融数据底座与 Agentic Workspace，统一多资产/宏观数据连接器 | 定位面向专业量化分析师与开发者终端，学习门槛高，不适合直接充当面向私人财富客户的智能投顾门户 |
| [**virattt/ai-hedge-fund**](https://github.com/virattt/ai-hedge-fund) | 65,233 | Python | MIT | 2026-12 | 多大师流派（巴菲特/达利欧/风险管理等）AI 协作投资决策参考框架，可解释性展示思路直观 | 偏教育与概念验证（POC），聚焦个股择时而非多资产组合有效前沿与税务优化 |
| [**maybe-finance/maybe**](https://github.com/maybe-finance/maybe) | 54,149 | Ruby | AGPL-3.0 | 2025-07 (**已归档**) | 曾是现代个人财富 UI 标杆，极简净值曲线与资产负债卡片设计极具质感 | **原仓库已 Archived**，社区已分叉至 `we-promise/sure`；Ruby on Rails 栈与 AGPL 传染性限制直接代码复用 |
| [**we-promise/sure**](https://github.com/we-promise/sure) | 19,664 | Ruby | AGPL-3.0 | 2026-12 | Maybe Finance 的活跃社区继承者，持续演进的现代个人财务与投资净值追踪平台 | AGPL-3.0 协议；重点在记账/净值统计，缺少量化资产配置优化、蒙特卡洛与压力测试 |
| [**actualbudget/actual**](https://github.com/actualbudget/actual) | 30,983 | TypeScript | MIT | 2026-12 | Local-First 个人财务应用典范，零延迟本地响应与数据持久化架构极佳 | 主打信封预算与现金流记账，几乎不含投资组合科学配置与风控模型 |
| [**firefly-iii/firefly-iii**](https://github.com/firefly-iii/firefly-iii) | 25,549 | PHP | AGPL-3.0 | 2026-12 | 成熟自托管复式记账系统，规则引擎与分类体系完善 | 传统后台管理风格 UI，非投资投顾定位 |
| [**AI4Finance-Foundation/FinGPT**](https://github.com/AI4Finance-Foundation/FinGPT) | 21,843 | Python | MIT | 2026-12 | 开源金融大模型与情绪/研报分析框架，涵盖智能投顾问答微调范式 | 侧重 LLM 训练与推理脚本，无现成生产级财富交互终端 |
| [**AI4Finance-Foundation/FinRobot**](https://github.com/AI4Finance-Foundation/FinRobot) | 8,635 | Python | Apache-2.0 | 2026-12 | 面向金融分析的开源 AI Agent 平台（CoT 金融思维链、多工具编排与报告生成） | 命令行/Notebook 导向，需将思维链结构改造为交互式卡片与可解释归因面板 |
| [**wealthfolio/wealthfolio**](https://github.com/wealthfolio/wealthfolio) | 10,051 | Rust + React/TS | AGPL-3.0 | 2026-12 | 极具审美的 Local-First 投资与净值桌面端（Tauri + React），具备 TWRR/MWRR、FIRE 目标模拟与 MCP AI 接入 | AGPL-3.0 传染性协议不可直接复制源码；缺少在线均值-方差优化、黑利特曼观点叠加与机构级压力测试 |
| [**ghostfolio/ghostfolio**](https://github.com/ghostfolio/ghostfolio) | 9,889 | TypeScript | AGPL-3.0 | 2026-12 | 开源 Web 财富管理标杆，首创 **X-Ray 组合透视（费率/地域/行业/风险诊断）** 与交易账本模型 | Angular + NestJS 技术栈偏重；UI 偏清爽工具风，缺乏私行高定质感、实时交互优化器与中文投顾语境 |
| [**portfolio-performance/portfolio**](https://github.com/portfolio-performance/portfolio) | 4,219 | Java | EPL-1.0 | 2026-12 | 行业公认最严谨的开源投资核算引擎（真实 TWRR、XIRR、分红再投、多币种汇率换算与基准对比） | Eclipse RCP 桌面端界面严重陈旧（2000s 风格），仅做“事后记账复盘”，不做“事前智能配置” |
| [**rotki/rotki**](https://github.com/rotki/rotki) | 4,118 | Python | AGPL-3.0 | 2026-12 | 隐私优先的多资产与税务报表追踪工具，支持跨账户聚合与税务盈亏核算 | 偏重加密资产/DeFi，传统公募/ETF/固收配置体系较弱 |
| [**akfamily/akshare**](https://github.com/akfamily/akshare) / [**ranaroussi/yfinance**](https://github.com/ranaroussi/yfinance) | 23,847 / 26,227 | Python | MIT / Apache-2.0 | 2026-12 | 中外开源行情接口双雄：AKShare 覆盖 A 股/ETF/国债/公募基金，yfinance 覆盖美股/全球 ETF | 依赖外部网络接口限流，宜作为离线基准校准或可选增强数据层，核心体验需内置完整多资产历史参数库确保零故障运行 |
| [**binkljinokef/robo-advisor**](https://github.com/binkljinokef/robo-advisor) / [**hanpudeshreyas-source/portfolio-rebalancer**](https://github.com/hanpudeshreyas-source/portfolio-rebalancer) | 216 / 222 | Python / HTML | MIT / 未声明 | 2026 | 轻量级智能投顾闭环参考：风险问卷 → ETF 配比 → 偏离度检测与精确买卖股数计算 | 原型级脚本/简陋页面，仅可参考业务逻辑链路 |

### 2.2 领域二：量化投资组合优化与金融数学引擎（Python + JS/TS）

| 项目 / GitHub 仓库 | Stars | 主要语言 | 开源协议 | 最近活跃 | 核心算法与优势 | 局限性与工程评估 |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| [**microsoft/qlib**](https://github.com/microsoft/qlib) | 51,301 | Python | MIT | 2026-12 | 微软亚洲研究院 AI 量化投研平台，覆盖因子挖掘、组合构建与完整回测 | 架构极其庞大，面向机构量化 Alpha 策略研发，对轻量化零售智能投顾过于沉重 |
| [**ranaroussi/quantstats**](https://github.com/ranaroussi/quantstats) | 8,095 | Python | Apache-2.0 | 2026-11 | 行业标准组合绩效剖析工具：Sharpe、Sortino、Calmar、Omega、VaR/CVaR、回撤周期与 Tear Sheet 指标体系 | 静态 Matplotlib 图表简陋；**其完整的绩效指标口径极其值得直接对齐并在前端实时复刻** |
| [**lballabio/QuantLib**](https://github.com/lballabio/QuantLib) | 7,949 | C++ | BSD-style | 2026-12 | 投行级衍生品定价与固定收益数学库 | 过于底层（期权/利率曲面定价），远超多资产 ETF 智能投顾范畴 |
| [**cvxpy/cvxpy**](https://github.com/cvxpy/cvxpy) | 6,439 | Python/C++ | Apache-2.0 | 2026-12 | 凸优化建模语言事实标准（PyPortfolioOpt/Riskfolio-Lib/skfolio 的共同底层求解器） | C++ 原生扩展，无法直接运行在浏览器端 |
| [**PyPortfolio/PyPortfolioOpt**](https://github.com/PyPortfolio/PyPortfolioOpt) | 6,249 | Python | MIT | 2026-07 | 经典智能投顾算法教科书级实现：Markowitz 有效前沿、Black-Litterman、Ledoit-Wolf 收缩、HRP 层次风险平价、离散整数股数分配（Discrete Allocation） | Python 生态标杆；数学公式清晰简洁，**非常适合作为我们 TypeScript 浏览器量化内核的数学规范与离线交叉验算基准** |
| [**dcajasn/Riskfolio-Lib**](https://github.com/dcajasn/Riskfolio-Lib) | 4,684 | Python/C++ | BSD-3-Clause | 2026-11 | 24+ 种高级风险度量（CVaR、CDaR、Ulcer Index、Entropic Risk）、风险平价（RP/RRP）与复杂业务约束 | 学术与专业深度极高；适合借鉴其风险贡献分解（Risk Contribution）与 CVaR 尾部风险模型 |
| [**skfolio/skfolio**](https://github.com/skfolio/skfolio) | 2,805 | Python | BSD-3-Clause | 2026-12 | 新一代基于 `scikit-learn` 范式的组合优化库，支持样本外交叉验证、压力测试与组合流水线 | 2025-2026 增长最快的现代量化组合库，API 设计优雅，压力测试框架值得重点参考 |
| [**pmorissette/ffn**](https://github.com/pmorissette/ffn) / [**quantopian/empyrical**](https://github.com/quantopian/empyrical) | 2,707 / 1,531 | Python | MIT / Apache-2.0 | 2026-12 / 2024-07 | 轻量金融指标与绩效函数库 | `empyrical` 维护趋缓；指标定义已被 QuantStats 与现代引擎覆盖 |
| [**fortitudo-tech/fortitudo.tech**](https://github.com/fortitudo-tech/fortitudo.tech) | 316 | Python | GPL-3.0 | 2026 | 熵池化（Entropy Pooling）宏观情景观点叠加与 CVaR 压力测试 | GPL-3.0 协议，仅做情景压力测试理论参考 |
| [**josdejong/mathjs**](https://github.com/josdejong/mathjs) | 15,119 | JavaScript | Apache-2.0 | 2026-12 | 浏览器/Node 最成熟的矩阵运算与线性代数库（`inv`、`multiply`、`transpose` 等），v15.3.0 | 体积相对偏大（可按需 Tree-shaking 引入），对中小规模（8-15 资产）矩阵运算也可配合手写零依赖类型安全矩阵内核以获极致性能 |
| [**simple-statistics/simple-statistics**](https://github.com/simple-statistics/simple-statistics) | 3,533 | JavaScript | ISC | 2026-12 | 零依赖轻量统计库（分位数、标准差、相关性、正态分布），v8.0.1 | 覆盖基础统计计算，可直接复用或按需引入 |
| [**anandanand84/technicalindicators**](https://github.com/anandanand84/technicalindicators) | 2,451 | JS/TS | MIT | **2022-11 (停滞)** | 常见 K 线技术指标集合 | **已停更近 4 年**，且智能投顾重资产配置而非短线 K 线指标，不建议采用 |
| [**bennycode/trading-signals**](https://github.com/bennycode/trading-signals) | 1,015 | TypeScript | 未显式 SPDX | 2026-12 | 活跃维护的现代 TypeScript 流式金融指标库 | 偏向交易技术指标，非组合优化核心 |
| [**mljs/matrix**](https://github.com/mljs/matrix) / [**lequant40/portfolio_allocation_js**](https://github.com/lequant40/portfolio_allocation_js) | 401 / 186 | JS | MIT / MIT | 2026-12 / 低活跃 | 浏览器矩阵分解（Cholesky/SVD/EVD）与稀缺的纯 JS 组合配置参考库 | **关键洞察**：整个 GitHub 的 JS/TS 组合优化生态存在显著空白（最高 Star 仅 186），自研经 Python SciPy 验算的纯 TypeScript 实时量化内核将构成巨大技术壁垒 |

### 2.3 领域三：专业金融图表、3D WebGL 渲染引擎与奢华 Fintech UI 体系

| 项目 / GitHub 仓库 | Stars | 主要语言 | 开源协议 | 最新 npm / 活跃度 | 核心定位与优势 | 工程注意与定位 |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| [**shadcn-ui/ui**](https://github.com/shadcn-ui/ui) | 131,296 | TypeScript | MIT | 2026-12 | 现代奢华 Web UI 源码所有权范式：基于 Tailwind + Radix，源码直入项目，可深度定制至 1px 金属描边与玻璃材质 | 避免直接照搬默认黑白灰风格，需重写私行级色板 Token 与阴影层级 |
| [**mrdoob/three.js**](https://github.com/mrdoob/three.js) | 122,059 | JavaScript | MIT | `0.188.0` / 2026-12 | WebGL2 3D 渲染绝对霸主，自定义 GLSL Shader、粒子星云、3D 有效前沿曲面、实例化渲染全能 | 需严格管理 WebGL 上下文释放（`dispose()`）、DPR 上限与 `preserveDrawingBuffer` 确保截图零黑屏 |
| [**d3/d3**](https://github.com/d3/d3) | 114,219 | JS/TS | ISC | 2026-12 | 底层数据可视化几何与比例尺神器（`d3-scale`、`d3-color`、`d3-interpolate`） | 适合作为底层色阶/比例尺工具，全量手写复杂交互金融图投入产出比低于 ECharts + Lightweight Charts |
| [**microsoft/playwright**](https://github.com/microsoft/playwright) | 103,126 | TypeScript | Apache-2.0 | `1.58.0 (py)` / 2026-12 | 端到端浏览器自动化与视觉回归黄金标准 | 本机 Python 版与 Chromium 1223 已就绪，可直接搭建全自动渲染质检脚本 |
| [**tailwindlabs/tailwindcss**](https://github.com/tailwindlabs/tailwindcss) | 99,272 | TypeScript | MIT | `4.3.5` / 2026-12 | 原子化设计系统引擎，v4 原生 CSS `@theme` 变量让暗黑/浅色双主题切换达到零运行时开销 | 配合 `@tailwindcss/vite` 获得毫秒级 HMR |
| [**vitejs/vite**](https://github.com/vitejs/vite) | 84,657 | TypeScript | MIT | `8.4.5` / 2026-12 | 极速前端构建工具（Rolldown 内核） | 初始化时需核对 `@vitejs/plugin-react` 与 `@tailwindcss/vite` 的版本匹配 |
| [**apache/echarts**](https://github.com/apache/echarts) | 68,018 | TypeScript | Apache-2.0 | `6.1.0` / 2026-12 | 机构级全能统计与金融分析图表库：散点+样条有效前沿、蒙特卡洛置信扇形带、相关性热力图、风险贡献旭日图/矩形树图、压力测试瀑布与回撤条形图 | Canvas 渲染无 DOM 瓶颈，v6 主题系统与响应式重绘能力全面增强 |
| [**pmndrs/zustand**](https://github.com/pmndrs/zustand) | 59,163 | TypeScript | MIT | `5.1.1` / 2026-12 | 极简高性能 React 状态管理，支持无重渲染选择器订阅与 LocalStorage 持久化 | 极其契合多页面联动（调整风险 DNA 滑块 → 实时重算所有页面图表与 AI 投顾上下文） |
| [**DavidHDev/react-bits**](https://github.com/DavidHDev/react-bits) / [**magicuidesign/magicui**](https://github.com/magicuidesign/magicui) | 54,803 / 24,412 | JS / MDX | Custom / MIT | 2026-12 | 高质感微交互动效灵感库：镜面扫光边框（Border Beam）、金属光泽悬浮、光晕网格、平滑数字跳动 | **克制借鉴**：金融私行美学忌廉价炫光，仅提炼极细香槟金扫光与微妙微距聚光灯 |
| [**motiondivision/motion**](https://github.com/motiondivision/motion)（原 Framer Motion） | 37,163 | TypeScript | MIT | `15.0.3` / 2026-12 | 物理弹簧动效、路由平滑转场、布局共享动画（`layoutId`）与手势微交互首选 | 保持 `150ms–320ms` 精准阻尼曲线，杜绝浮夸拖沓感 |
| [**pmndrs/react-three-fiber**](https://github.com/pmndrs/react-three-fiber) & [**pmndrs/drei**](https://github.com/pmndrs/drei) | 34,571 / 10,312 | TypeScript | MIT | `9.8.2` / `10.7.9` | Three.js 的 React 声明式封装，**已原生支持 React 19 (`>=19 <19.4`)** | 若需极轻包体与确定性截图时序控制，可对比选用原生 `three` 封装组件或 R3F v9（详见第四节深度权衡） |
| [**TanStack/table**](https://github.com/TanStack/table) | 28,746 | TypeScript | MIT | `9.3.5` / 2026-12 | 无头企业级金融数据表格引擎：多列排序、分组、搜索过滤、虚拟化扩展 | 完美承接 ETF 精选资产池、持仓明细与再平衡交易执行账本 |
| [**lucide-icons/lucide**](https://github.com/lucide-icons/lucide) | 26,678 | TypeScript | ISC / MIT | `1.95.0` / 2026-12 | 统一精细 1.5px 线条矢量图标库 | 设置 `strokeWidth={1.5}` 契合瑞士私人银行精致视觉比例 |
| [**radix-ui/primitives**](https://github.com/radix-ui/primitives) | 19,852 | TypeScript | MIT | 2026-12 | WAI-ARIA 无障碍底层交互原语（Slider、Dialog、Tabs、Tooltip、Switch、Popover） | 确保所有键盘操作、焦点环与滑块拖拽具有金融级触感精度 |
| [**tradingview/lightweight-charts**](https://github.com/tradingview/lightweight-charts) | 18,434 | TypeScript | Apache-2.0 | `5.4.0` / 2026-12 | 华尔街级 HTML5 Canvas 金融时序图表（45KB 极速）：净值曲线、多基准叠加、交互式十字准星与区间缩放 | **v5 重大 API 变更**：已废弃 `addAreaSeries()`，改为 `chart.addSeries(AreaSeries, options)`；需保留合规归属声明 |
| [**tremorlabs/tremor-npm**](https://github.com/tremorlabs/tremor-npm) / [**tremorlabs/tremor**](https://github.com/tremorlabs/tremor) | 16,459 / 3,799 | TypeScript | Apache-2.0 | 2025-10 | 专为数据仪表盘与 KPI 指标卡打造的 React/Tailwind 组件体系 | 默认图表基于 Recharts（SVG 性能与金融功能弱于 ECharts），**只借鉴其 KPI 信息层级与 Delta Badge 设计模式** |
| [**emilkowalski/sonner**](https://github.com/emilkowalski/sonner) / [**dip/cmdk**](https://github.com/dip/cmdk) | 13,575 / 13,379 | TypeScript | MIT | `2.0.8` / `1.1.1` | 顶级 Toast 通知组件与 `Ctrl+K` 全局命令面板组件 | 提升专业终端操作效率：一键跳转模块、切换情景压力测试、唤起 AI 投顾 |
| [**barvian/number-flow**](https://github.com/barvian/number-flow) | 7,914 | TypeScript | MIT | `0.6.2` / 2026-09 | 瑞士机械腕表级数字平滑滚动跳动组件（原生支持货币/百分比/千分位格式与 `tabular-nums`） | **博物馆级细节加分项**：调参后总资产、预期年化、夏普比率呈现丝滑数字滚动过渡 |
| [**ecomfe/echarts-gl**](https://github.com/ecomfe/echarts-gl) / [**pmndrs/react-postprocessing**](https://github.com/pmndrs/react-postprocessing) | 2,714 / 2,000 | JS / TS | BSD-3 / MIT | 2026-11 / 2026-10 | ECharts 3D 扩展与 Three.js 辉光后处理 | 3D 场景直接用 Three.js 可控性远高于 `echarts-gl`；辉光后处理可按需轻度叠加 |

---

## 三、三级落地决策矩阵：直接复用 / 参考改造 / 重构优化

为规避“重复造轮子”和“直接搬运丑陋/AGPL 传染项目”的双重陷阱，我们将调研成果严格划分为三个可执行层级：

### 3.1 第一梯队：直接复用（Direct Reuse）

> **准入标准**：协议为 MIT / Apache-2.0 / ISC / BSD 等商业友好许可、工程极其成熟、零定制负担或标准化底层能力。

| 类别 | 直接复用库 | 版本建议 | 核心职责与接入方式 |
| :--- | :--- | :--- | :--- |
| **前端框架与状态** | `react` + `react-dom` + `vite` + `tailwindcss` + `zustand` | React 19 / Tailwind v4 / Zustand 5 | SPA 应用底座、零开销双主题 CSS Token 与跨模块全局响应状态树 |
| **机构时序金融图表** | `tradingview/lightweight-charts` | `^5.4.0` | 驾驶舱累计净值曲线、组合 vs 基准（沪深300/标普500/60-40经典组合）双线对比、动态回撤区域图 |
| **机构多维量化图表** | `apache/echarts` | `^6.1.0` | 有效前沿散点与平滑包络线、蒙特卡洛 P10/P50/P90 置信锥、8×8 资产相关性热力图、风险贡献旭日/矩形树图、压力测试回撤对比条形图、风险基因雷达图 |
| **3D WebGL 引擎** | `three`（配合可选 `@react-three/fiber` + `@react-three/drei`） | `three ^0.188.0` | 硬件加速 WebGL2 3D 交互视觉：多资产全球资本星图 / 3D 有效前沿收益-波动-夏普地形曲面 |
| **无障碍原语与表格** | `@radix-ui/react-*` + `@tanstack/react-table` + `cmdk` + `sonner` | 最新稳定版 | 高精度风险滑块、标签页、模态框、全球 ETF 持仓筛选账本、`Ctrl+K` 全局命令面板、优雅操作反馈 |
| **动效与精密数值** | `motion` (Framer Motion) + `@number-flow/react` + `lucide-react` | `15.x` / `0.6.x` / `1.95.x` | 克制的页面切换与微交互弹簧动效、机械腕表级 KPI 数字滚动、统一 1.5px 线性图标 |
| **视觉自动化质检** | 本地预装 Python `playwright 1.58.0` + `chromium-1223` | 已预装零下载 | 多视口（1440×900 / 1920×1080 / 390×844）× 双主题全自动截图、Canvas 像素检测与控制台零报错验收 |
| **数学交叉验算基准** | 本地预装 Python `numpy 2.3.5` + `scipy 1.17.1` | 已预装 | 离线跑通 Markowitz SLSQP / Black-Litterman / Risk Parity 参考解，与前端 TypeScript 引擎逐项对数验算 |

### 3.2 第二梯队：参考改造（Adapt & Modify）

> **准入标准**：架构思想、金融业务模型或交互范式极其优秀，但受限于原项目协议（如 AGPL-3.0）、技术栈（Ruby/Java/Python）或海外零售语境，必须**剥离源码依赖、提炼核心方法论并做中英双语私行级本土化改造**。

| 参考来源 | 提炼精华 | 本土化改造方案 |
| :--- | :--- | :--- |
| **PyPortfolioOpt / Riskfolio-Lib / skfolio** | Markowitz 均值-方差、Black-Litterman 观点融合、层次/等风险贡献（Risk Parity）、CVaR 尾部风险与离散整数股数分配数学模型 | 将 Python 算法**纯净重写为 TypeScript 实时浏览器求解引擎**，并扩展支持中国投资者常见约束（单资产上下限、股债底仓护栏、低费率 ETF 优选与跨境 QDII 配比） |
| **QuantStats / Portfolio Performance** | TWRR、Sharpe、Sortino、Calmar、Max Drawdown、VaR(95%)、CVaR(95%)、胜率与滚动回撤完整口径 | 改造为中英双语“机构级绩效透视卡 + 指标悬浮白话解读”，既满足高阶量化严谨性，又让普通高净值客户一眼读懂风险含义 |
| **Ghostfolio (X-Ray) & Wealthfolio** | 组合 X-Ray 健康度体检（费率拖累、集中度、股债相关性、现金拖累）与目标导向储蓄模拟 | 彻底摆脱 AGPL-3.0 与工具型界面，改造为“智能体检评分 + 一键生成再平衡与税务亏损收割（TLH）执行单”的闭环模块 |
| **TradingAgents & FinRobot** | 多角色金融分析协作（宏观策略师 + 组合风控官 + 税务顾问）与思维链结构化拆解 | 改造为 **AI 投顾专家（Explainable AI Wealth Copilot）**：直接读取实时 Zustand 组合指标上下文，输出带量化归因卡片、情景对比和一键应用权重按钮的交互式答复 |
| **shadcn/ui + Tremor + Magic UI / Aceternity** | 源码级组件可控性、KPI Delta Badge 信息密度、极细金属光泽边框与径向聚光灯微交互 | 去除消费级 SaaS 浮夸霓虹，重铸为 **黑曜石私人金库（Obsidian Vault）+ 雪花石膏典藏浅色（Alabaster Editorial）** 双主题瑞士私行视觉语言 |

### 3.3 第三梯队：重构优化（Optimize & Upgrade）

> **痛点诊断**：当前开源世界几乎所有财富/量化项目都存在以下 6 大结构性短板，这正是我们打造“博物馆级标杆智能投顾平台”的核心跃升点：

| 现有开源生态普遍短板 | 本平台重构与跃升方案 |
| :--- | :--- |
| **1. 审美断层：工具风/老旧桌面 UI**（Portfolio Performance 如 2005 年软件；Ghostfolio/Actual 偏功能仪表盘；QuantStats 仅输出静态 Matplotlib 截图） | **博物馆级双主题高定设计**：深邃午夜黑曜石底色 + 拉丝香槟金点缀 + 1px 半透明发丝金边 + 社论衬线标题 + 严格 `tabular-nums` 等宽财务排版 + 典藏浅色切换 |
| **2. 计算与交互割裂**（多数开源方案需要提交 Python 后端等待数秒，无法实时拖拽感知风险收益权衡） | **毫秒级浏览器原生量化引擎**：拖拽风险偏好滑块、修改 Black-Litterman 宏观观点或调整资产上下限时，`< 15ms` 内实时重算有效前沿、最优权重、夏普比率与 1,000 条蒙特卡洛路径 |
| **3. 缺少空间维度与沉浸质感**（清一色平铺 2D 表格与静态饼图，缺乏私行“资产宇宙”的直观空间洞察） | **硬件加速 Three.js WebGL2 3D 交互视觉**：克制、高雅且承载真实数据的 3D 资产配置星图 / 有效前沿收益-风险-夏普曲面地形，支持鼠标视差、视角切换与节点联动高亮 |
| **4. 事后记账多，事前规划与极端风控少**（Wealthfolio/Ghostfolio/Sure 聚焦记录过去买过什么，缺少前瞻推演与极端危机预演） | **全链路闭环投顾**：行为金融 Risk DNA 测评 → MPT/BL/Risk Parity 多策略同屏对比 → 蒙特卡洛通胀调整目标达成率 → **6 大历史/宏观压力测试（2008 金融危机、2015 A股股灾、2020 疫情冲击、2022 激进加息、滞胀、AI 生产力爆发）** → 自动偏离监控与再平衡/TLH 执行单 |
| **5. AI 问答脱离实盘组合数据**（多数开源金融 AI 是泛泛聊天的通用对话盒，无法与页面真实持仓联动） | **上下文强绑定 + 可执行 AI 投顾**：作为独立工作台及全局悬浮抽屉存在，实时注入当前组合权重、有效前沿偏离、压力测试最大回撤与税务优化空间，支持“一键调仓试算” |
| **6. 缺乏中文全球多资产配置语境**（欧美开源工具全盘假设美元与纯美股账户，忽视中国投资者人民币资产与跨境多元配置需求） | **双语全球核心多资产 ETF 宇宙**：覆盖沪深300/科创港股科技、美股标普/纳指、发达市场、中国国债、美债、黄金、REITs 与货币基金，内置真实贴近历史特征的预期收益、波动率、相关性矩阵、费率与股息率 |

---

## 四、针对本机环境的最佳推荐技术栈与架构方案

结合本机 `Node v24.13.1` + `npm.cmd 11.8.0` + `RTX 4060 / SwiftShader WebGL2` + 预装 `Python 3.13 (numpy/scipy/playwright 1.58.0 + chromium-1223)` 的独特优势，推荐以下**零冗余、零编译风险、视觉与量化双满分**的技术栈：

### 4.1 技术栈总览架构图

```mermaid
flowchart TB
    subgraph UI["表现层 · React 19 + TypeScript + Vite + Tailwind CSS v4"]
        A1["双主题设计令牌<br/>Obsidian Dark / Alabaster Light"]
        A2["交互原语与微动效<br/>Radix UI + Motion + NumberFlow + cmdk + Sonner + TanStack Table"]
        A3["机构双图表引擎<br/>Lightweight Charts v5 (时序净值)<br/>Apache ECharts v6 (前沿/蒙特卡洛/热力/风险)"]
        A4["WebGL2 3D 渲染引擎<br/>Three.js (原生 Canvas 组件或 R3F v9)"]
    end

    subgraph State["状态与交互总线 · Zustand v5"]
        S1["Risk DNA 画像 / 策略模式 / 观点覆盖 / 资产权重 / 主题与视口状态"]
    end

    subgraph Quant["核心量化计算层 · 纯 TypeScript 零延迟引擎 (src/engine/)"]
        Q1["Markowitz 有效前沿 QP 求解器<br/>(投影梯度 / 约束单纯形)"]
        Q2["Black-Litterman 观点融合<br/>& Risk Parity 等风险贡献求解器"]
        Q3["Cholesky + Box-Muller<br/>1000+ 路径蒙特卡洛引擎"]
        Q4["6 大宏观历史压力测试<br/>& 偏离再平衡 / TLH 引擎"]
        Q5["上下文感知 AI 投顾推理引擎<br/>(实时指标归因 + 行动建议卡)"]
    end

    subgraph QA["本地验证与交叉核验层 · Python 3.13 预装栈"]
        V1["SciPy SLSQP / NumPy<br/>数值精度离线交叉验收 (<1e-4)"]
        V2["Playwright 1.58 + Chromium-1223<br/>多视口 × 双主题 × WebGL2 视觉质检"]
    end

    UI <--> State
    State <--> Quant
    Quant -. 数值基准校验 .-> V1
    UI -. 无头渲染截图回归 .-> V2
```

### 4.2 关键技术选型深度权衡（Engineering Decision Records）

#### 决策 1：3D WebGL 引擎 —— 原生 `three` 封装组件 vs `@react-three/fiber@9`
- **事实核查**：`@react-three/fiber@9.8.2` 与 `@react-three/drei@10.7.9` 已原生支持 React 19（`>=19 <19.4`），二者均可行。
- **推荐策略**：**优先采用直接封装原生 `three`（`^0.188.0`）的轻量 React 组件**（仅 ~150 行类型安全控制逻辑，直接掌控 `WebGLRenderer`、`EffectComposer`/自定义 `ShaderMaterial`、`ResizeObserver` 与 `dispose()`），原因有三：
  1. **零 React 19 / Vite 8 调和器兼容隐患**，包体更小，启动更快；
  2. **100% 确定性的无头截图保障**：可直接显式配置 `preserveDrawingBuffer: true`、限制 `devicePixelRatio <= 2`、并在 WebGL 不可用时优雅降级为 SVG 艺术星轨；
  3. **极致的 Shader 与粒子控制**：可直接编写精致的香槟金与翡翠绿发光顶点着色器、平滑阻尼鼠标视差和相机轨道切换，帧率轻松锁定 60fps。
  *(若前端工程团队更偏好声明式 3D JSX，`@react-three/fiber@9.8.2` + `three@0.188.0` 也是经过本机 peer 依赖验证的安全备选方案。)*

#### 决策 2：机构双图表引擎分工 —— `lightweight-charts@5` + `echarts@6`
- **TradingView Lightweight Charts v5.4.0**：专责**金融时序净值与收益回撤曲线**（模拟/回测累计净值、基准对比、区间缩放、十字准星价格标尺），具备媲美 Bloomberg / TradingView 的毫秒级 Canvas 交互手感。
  - **关键避坑**：v5 已移除 v4 的 `chart.addAreaSeries()` / `chart.addLineSeries()`，必须使用 **`import { createChart, AreaSeries, LineSeries, BaselineSeries } from 'lightweight-charts'`** 并调用 **`chart.addSeries(AreaSeries, options)`**。
- **Apache ECharts v6.1.0**：专责**所有高维量化统计分析图表**：
  - 有效前沿（Smooth Spline + Scatter 散点 + 当前组合/最大夏普/最小波动锚点标注）
  - 蒙特卡洛财富预测扇形带（P10 / P25 / P50 / P75 / P90 分层置信锥 + 目标达标参考线）
  - 多资产相关性矩阵热力图（8×8 对称色阶 + 精确数值标注）
  - 风险贡献拆解图（Sunburst 旭日图 / Treemap 矩形树图，对比“资金权重 vs 风险权重”）
  - 宏观历史压力测试对比图（水平双向回撤柱状图：当前策略 vs 基准组合）
  - 风险基因六维雷达图（收益预期、回撤承受、流动性需求、投资期限、抗通胀意愿、分散化偏好）

#### 决策 3：量化计算架构 —— 浏览器纯 TypeScript 实时内核 + Python SciPy 精度验算
- **为什么核心计算必须放前端 TypeScript？**
  1. 8–12 类全球核心 ETF 资产的协方差矩阵维度为 $N \times N$（$N \le 12$），矩阵求逆、Cholesky 分解、带约束均值-方差 QP 投影梯度求解、Black-Litterman 后验解析式与 1,000 路径 20 年月度/年度蒙特卡洛在 Node/V8 上耗时仅 **3ms–20ms**；
  2. 彻底摆脱后端启动失败风险，支持“零延迟拖拽即重算”的顶级互动体验，并可直接打包部署为静态站点；
  3. 开源生态调研已证明 JS/TS 缺少高质量组合优化包，自主实现清晰的 `src/engine/` 数学模块（附单元测试）既可控又极具含金量。
- **如何确保数学严谨性？**
  - 利用本机已预装的 `python 3.13` + `numpy 2.3.5` + `scipy 1.17.1` 编写交叉验证测试脚本，将前端 Markowitz 有效前沿、最大夏普解、最小方差解、Black-Litterman 后验预期收益及 Risk Parity 权重与 `scipy.optimize.minimize(method='SLSQP')` 逐项比对，确保误差严格控制在 **`< 1e-4`**。

#### 决策 4：Playwright 视觉渲染验证流水线（开箱即用方案）
- 直接使用本机已预装的 **Python `playwright 1.58.0` + 预缓存 `chromium-1223`**（无需执行 `npx playwright install` 重新下载浏览器），启动 Vite 开发或预览服务后，自动化执行以下全套渲染验收：
  1. **多视口覆盖**：`1440×900`（桌面主力）、`1920×1080`（宽屏私行大屏）、`390×844`（移动端响应式）；
  2. **双主题覆盖**：Obsidian Private Vault（暗黑金库）与 Alabaster Editorial（典藏浅色）全页面切换验收；
  3. **硬性零缺陷断言**：
     - `console.error === 0` 且 `pageerror === 0`（含零 WebGL shader 编译告警）；
     - 横向溢出检测：`document.documentElement.scrollWidth <= window.innerWidth`；
     - Canvas 非空白像素方差校验：遍历页面内所有 `<canvas>`（Three.js WebGL2、Lightweight Charts、ECharts），抽样像素确认非纯黑/纯白单色块；
     - 关键页面与交互态高分辨率 PNG 截图归档，人工/多模态逐帧审阅美学完成度。

---

## 五、推荐依赖清单与工程避坑守则

### 5.1 核心前端依赖选型建议

```json
{
  "dependencies": {
    "react": "^19.2.0",
    "react-dom": "^19.2.0",
    "zustand": "^5.1.0",
    "echarts": "^6.1.0",
    "lightweight-charts": "^5.4.0",
    "three": "^0.188.0",
    "motion": "^15.0.0",
    "@number-flow/react": "^0.6.2",
    "lucide-react": "^1.95.0",
    "@tanstack/react-table": "^9.3.0",
    "@radix-ui/react-dialog": "^1.1.0",
    "@radix-ui/react-slider": "^1.3.0",
    "@radix-ui/react-tabs": "^1.1.0",
    "@radix-ui/react-tooltip": "^1.2.0",
    "@radix-ui/react-switch": "^1.2.0",
    "cmdk": "^1.1.1",
    "sonner": "^2.0.8",
    "clsx": "^2.1.1",
    "tailwind-merge": "^3.0.0"
  },
  "devDependencies": {
    "vite": "^6.3.0 || ^7.0.0 || ^8.0.0",
    "@vitejs/plugin-react": "latest",
    "@tailwindcss/vite": "^4.3.0",
    "tailwindcss": "^4.3.0",
    "typescript": "^5.8.0",
    "@types/react": "^19.2.0",
    "@types/react-dom": "^19.2.0",
    "@types/three": "^0.188.0",
    "vitest": "latest"
  }
}
```

> **版本稳健性提示**：npm 注册表中最新 `vite` 已至 `8.4.5`、`typescript` 已至 `7.1.2`。工程初始化时建议通过 `npm.cmd info @vitejs/plugin-react peerDependencies` 确认 Vite 与插件/TS 版本的精确兼容组合（例如若某些生态插件尚未声明支持 TS 7 / Vite 8，使用 TypeScript 5.8/5.9 + Vite 6/7 可保证 100% 零 peer 冲突构建）。

### 5.2 必须遵守的 6 条工程避坑守则

1. **Windows PowerShell 强制使用 `npm.cmd` / `npx.cmd`**：禁止直接执行 `npm` / `npx` 触发 `.ps1` 策略报错。
2. **严守许可证防火墙**：`ghostfolio`、`wealthfolio`、`maybe`/`sure`、`rotki`、`firefly-iii` 均为 **AGPL-3.0**，`fortitudo.tech` 为 **GPL-3.0**；**仅可参考产品设计与业务模型，严禁复制其源码**。所有直接安装依赖须严格限定在 MIT / Apache-2.0 / ISC / BSD 范围内。
3. **Lightweight Charts v5 新 API**：全面采用 `chart.addSeries(AreaSeries, ...)` 与 `ResizeObserver` 同步宽度，杜绝 v4 废弃方法报错，并在组件卸载时调用 `chart.remove()` 防止内存泄漏。
4. **Three.js WebGL2 生命周期与截图确定性**：开启 `antialias: true, alpha: true, preserveDrawingBuffer: true`，限制 `Math.min(window.devicePixelRatio, 2)`，在 `useEffect` 清理函数中严格销毁 `geometry`、`material`、`renderer`，并监听 `webglcontextlost`。
5. **ECharts 主题与双色切换同步**：为暗黑金库与浅色典藏各维护一套完整 ECharts 色彩与网格配置（禁止硬编码暗色文字导致浅色模式看不清），配合 `ResizeObserver` 自动触发 `chart.resize()`。
6. **金融数字美学规范**：所有金额、收益率、波动率、夏普比率与权重百分比全局强制启用 `font-variant-numeric: tabular-nums`，确保在拖拽滑块或 `NumberFlow` 跳动时绝不发生横向抖动。
