# Aurelia Wealth · 曜金智投 — 多智能体投研委员会（Aurelia Agent Council）与动态闭环仿真引擎（Aurelia SimLab）架构规范

> **文档版本**：v1.0  
> **文档定位**：后端 FastAPI（Python `numpy`/`scipy`）与前端 React/TypeScript 的统一架构契约。定义真实的 **5-Agent 投研决策智能体系统（含真实风控一票否决回炉机制）**、**马尔可夫体制切换 + GARCH(1,1) + 肥尾动态市场仿真器**、**Agent-in-the-Loop 闭环执行与行为金融对比仿真** 以及全部 REST / SSE API 协议。  
> **统一标的池约定**：前后端严格共用 `docs/02-product-architecture.md` 与 `src/types/wealth.ts` 中的 10 只全球大类 ETF ID：  
> `["US_EQ", "US_TECH", "CN_A", "HK_TECH", "DEV_INTL", "US_BOND", "CN_BOND", "GOLD", "REITS", "CASH"]`。

---

## 1. 总体架构：前端展示层 × 后端智能体与仿真双引擎

本平台不仅具备博物馆级前端量化交互，更构建了真实的 **Python 机构级量化、多智能体与动态仿真后端（`FastAPI` @ `http://127.0.0.1:8000`）**：

```mermaid
flowchart TB
    subgraph FE["Frontend Workspace (React 19 + Vite Proxy /api -> 127.0.0.1:8000)"]
        UI1["多智能体投研室<br/>/agent-council (SSE 实时流式观摩)"]
        UI2["实时闭环仿真与压力测试<br/>/simulation (Play/Pause/Step/Speed)"]
        UI3["组合实验室 / 驾驶舱 / AI专家<br/>状态联动 & 一键落地执行"]
        Store["Zustand Unified Wealth Store"]
    end

    subgraph BE["FastAPI Quant, Agent & Simulation Backend (backend/)"]
        API["FastAPI Router (/api/*)<br/>CORS + Pydantic v2 + SSE StreamingResponse"]
        Q["Quant Service (scipy.optimize SLSQP)<br/>MVO / Black-Litterman / Risk Parity / 5,000-path MC"]
        AC["Aurelia Agent Council (5-Agent 状态机)<br/>Macro -> Quant -> Risk(VETO) -> Exec/Tax -> CIO"]
        SIM["Aurelia SimLab (动态仿真引擎)<br/>4-Regime Markov + GARCH(1,1) + Student-t<br/>Autonomous Agent vs Buy&Hold vs Panic Investor"]
        LLM["Optional BYOK LLM Adapter<br/>OpenAI / Gemini / DeepSeek + Deterministic Fallback"]
    end

    UI1 <-->|"SSE Stream / REST"| API
    UI2 <-->|"Closed-Loop Sim / 5k MC"| API
    UI3 <--> Store
    API --> Q
    API --> AC
    API --> SIM
    AC -->|"Real Quant Tool Calls"| Q
    AC -.->|"Optional Prose Enhancement"| LLM
    SIM --> Q
```

### 优雅降级与连接探测原则
- 前端 `TopBar` 挂载时静默探测 `GET /api/health`（短超时 `2000ms`，异常静默捕获，**绝不在控制台输出未捕获红色报错**）；
- 后端在线时顶栏状态胶囊点亮为翡翠绿 **`PyEngine Live`**，启用 `scipy` 5,000 路径蒙特卡洛、SSE 多智能体实时推演与 Markov+GARCH 闭环仿真；
- 后端离线时显示 **`Local Quant Engine`**，前端本地 TypeScript 引擎无缝兜底核心计算。

---

## 2. 五智能体投研委员会 (`Aurelia Agent Council`)

借鉴瑞士私人银行与顶级多策略对冲基金的 **Investment Committee (投决会)** 制衡机制，构建 **5 名职责正交、真实调用量化工具、可爆发多空辩论且具备真实风控否决权（VETO）** 的多智能体协作状态机。

### 2.1 五大智能体角色矩阵与工具权限

| 智能体 ID | 中文称号 | 英文角色名 | 核心职责与立场 | 可调用的真实后端工具（Tools） | 决策权力 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `macro-agent` | **宏观策略官** | `MacroStrategistAgent` | 研判宏观周期（通胀、利率路径、美债曲线、中美增长差、地缘避险），识别 4 大体制概率，提出 **Black-Litterman 宏观观点提案**（多头与对冲假设）。 | `assess_macro_regime`<br/>`build_bl_views` | 提出宏观方向与观点置信度 |
| `quant-agent` | **量化配置官** | `QuantAllocatorAgent` | 承接宏观观点与客户风险 DNA，调用真实 `scipy.optimize` SLSQP 求解器计算 MVO、Black-Litterman 与 Risk Parity 候选组合，输出精确夏普、波动率、CVaR 与风险贡献拆解。 | `solve_mvo_slsqp`<br/>`solve_black_litterman`<br/>`solve_risk_parity`<br/>`compute_risk_attribution` | 生成候选目标权重 $\mathbf{w}_{\text{cand}}$；接收 VETO 后带硬约束重算 |
| `risk-agent` | **风控与合规官** | `RiskGuardianAgent` | 扮演**空头挑战者（Bear Challenger）与信义守护者**：审计候选组合的波动率上限、单资产集中度、风险贡献过度倾斜、2008/2022/滞胀极端回撤及 30 天洗售合规。 | `audit_suitability_limits`<br/>`run_crisis_stress_audit`<br/>`check_wash_sale_compliance` | **真实一票否决权（`VETO`）**：任一硬指标越界时强制打回 `quant-agent` 回炉修订 |
| `execution-agent` | **交易与税务官** | `ExecutionTaxAgent` | 将过审目标权重转化为低摩擦可执行订单，估算真实买卖价差与平方根市场冲击滑点，扫描浮亏批次生成 **TLH 税务亏损收割换仓方案**。 | `plan_sliced_rebalance`<br/>`estimate_market_impact`<br/>`scan_tlh_opportunities` | 生成精准调仓票据、滑点成本与节税 Alpha |
| `cio-agent` | **首席投资官共识官** | `CIOSynthesizerAgent` | 综合多空辩论要点、风控否决及修正过程、交易成本与节税收益，签发结构化中文**《曜金投决会纪要》**与**一键可执行配置票据**。 | `synthesize_ic_memo`<br/>`issue_advisory_ticket` | 最终共识签发（`APPROVED` / `APPROVED_WITH_CONDITIONS`） |

### 2.2 多轮多空辩论与真实 VETO 回炉状态机

```mermaid
stateDiagram-v2
    [*] --> Round1_Macro: 1. 接收组合状态、Risk DNA、宏观情景与用户议题
    Round1_Macro --> Round1_Quant: macro-agent 输出体制概率 & BL 观点提案
    Round1_Quant --> Round2_RiskAudit: quant-agent 调用 scipy 求解初始候选权重 w_0

    Round2_RiskAudit --> Round2_VetoRevision: 硬风控越界 -> risk-agent 签发 [VETO] + 约束清单
    Round2_VetoRevision --> Round3_RiskReAudit: quant-agent 施加紧缩约束重新求解 w_rev
    Round3_RiskReAudit --> Round4_Execution: risk-agent 复核通过 [APPROVED]

    Round2_RiskAudit --> Round4_Execution: 全部硬约束达标 -> risk-agent 签发 [APPROVED]
    Round4_Execution --> Round5_CIO: execution-agent 输出滑点、拆单与 TLH 方案
    Round5_CIO --> [*]: cio-agent 签发投决会纪要 + 一键执行票据
```

#### 真实 VETO 触发规则（`RiskGuardianAgent` 硬红线）
只要候选组合 $\mathbf{w}_{\text{cand}}$ 触犯以下任意一条红线，`risk-agent` 必须发出 **`verdict: "VETO"`** 并给出量化绑定约束，驱动 `quant-agent` 进入 **Round 2 修订求解**：
1. **波动率超限红线**：$\sigma_p > \sigma_{\text{tier\_max}} + 0.5\%$（C1: 5.5%, C2: 8.5%, C3: 12.0%, C4: 15.5%, C5: 19.5%）；
2. **单一资产集中度红线**：$\max_i w_i > 0.35$（或单只高波科技资产 `US_TECH` / `HK_TECH` 权重 $> 0.22$）；
3. **单一资产风险贡献支配红线**：在非进取 C1–C3 客群中，单一资产风险贡献占比 $\text{RC}\%_i > 48\%$；
4. **极端危机回撤失守红线**：2008 金融危机或 2022 股债双杀压力测试回撤深度超过客户 `maxDrawdownTolerance × 1.18`；
5. **避险缓冲不足红线**：若 `macro-agent` 判定 `STAGFLATION` 或 `CRISIS` 概率 $\ge 35\%$，而防御资产（`US_BOND + CN_BOND + GOLD + CASH`）总权重 $< 28\%$（对 C1–C4 客群），强制否决并要求提升避险垫层。

> **修订求解机制**：收到 VETO 后，`quant-agent` 自动将 `risk-agent` 返回的 `bindingConstraints`（如 `maxSingleWeight = 0.28`, `minDefensiveWeight = 0.32`, `maxVolatility = tierMax`）注入 `scipy.optimize.minimize` 的线性/非线性不等式约束中重新求解 $\mathbf{w}_{\text{rev}}$，展示“修正前 vs 修正后”的精确权重与风控指标改善对比！

### 2.3 智能体消息与工具调用追踪 Schema（REST & SSE 共用）

```ts
export type CouncilAgentId =
  | 'macro-agent'
  | 'quant-agent'
  | 'risk-agent'
  | 'execution-agent'
  | 'cio-agent';

export type AgentStance = 'BULLISH' | 'NEUTRAL' | 'DEFENSIVE' | 'BEAR_CHALLENGE' | 'CONSENSUS';
export type AuditVerdict = 'APPROVED' | 'VETO' | 'APPROVED_WITH_CONDITIONS';

export interface AgentToolCall {
  callId: string;
  toolName: string;              // e.g. "solve_black_litterman", "run_crisis_stress_audit"
  inputs: Record<string, unknown>;
  outputs: Record<string, unknown>;
  durationMs: number;
  status: 'ok' | 'warning' | 'breach';
}

export interface AgentStepEvent {
  stepIndex: number;             // 1, 2, 3, ...
  round: number;                 // 1 = 初始提案, 2 = 多空辩论/风控否决, 3 = 修正复核, 4 = 执行税务, 5 = CIO签发
  agentId: CouncilAgentId;
  agentNameCn: string;
  agentRoleEn: string;
  timestamp: string;             // ISO-8601
  stance: AgentStance;
  headlineCn: string;            // 一句话核心观点标题
  reasoningCn: string;           // 结构化专业研判正文（支持 Markdown）
  keyMetrics: Array<{
    labelCn: string;
    value: string;
    tone: 'gold' | 'emerald' | 'crimson' | 'sapphire' | 'neutral';
  }>;
  toolCalls: AgentToolCall[];
  verdict?: AuditVerdict;        // 仅 risk-agent / cio-agent 输出
  vetoReasonsCn?: string[];      // 触发 VETO 时的具体越界项说明
  bindingConstraints?: Record<string, number>; // 传递给 quant-agent 修订轮的数学约束
  candidateWeights?: Record<string, number>;   // quant-agent 产出的候选 10 资产权重
}

export interface CommitteeRunResponse {
  sessionId: string;
  mode: 'deterministic-quant' | 'llm-enhanced';
  llmProvider?: string | null;
  startedAt: string;
  completedAt: string;
  totalDurationMs: number;
  vetoTriggered: boolean;
  revisionCount: number;
  regimeAssessment: {
    dominantRegime: 'EXPANSION' | 'STAGFLATION' | 'CRISIS' | 'RECOVERY';
    probabilities: Record<'EXPANSION' | 'STAGFLATION' | 'CRISIS' | 'RECOVERY', number>;
  };
  steps: AgentStepEvent[];
  finalConsensus: {
    verdict: AuditVerdict;
    memoTitleCn: string;
    executiveSummaryCn: string;
    bullVsBearSummaryCn: string;
    recommendedEngine: 'mvo' | 'black-litterman' | 'risk-parity';
    recommendedWeights: Record<string, number>;
    preMetrics: Record<string, number>;
    postMetrics: Record<string, number>;
    executionSummary: {
      orderCount: number;
      totalTurnoverCny: number;
      estimatedSlippageBps: number;
      estimatedCostCny: number;
      tlhTaxSavingsCny: number;
    };
    executableTicket: {
      ticketId: string;
      actionType: 'APPLY_COUNCIL_ALLOCATION';
      labelCn: string;
      targetWeights: Record<string, number>;
      tlhSwaps: Array<{
        assetId: string;
        sellTicker: string;
        buyTicker: string;
        estimatedTaxSavedCny: number;
      }>;
    };
  };
}
```

### 2.4 双模式推理：确定性实算引擎 + 可选 BYOK LLM 增强

1. **模式 A — 确定性实算机构推理（Default, Zero API Key Required）**：
   - 每个智能体调用真实的 `scipy` / `numpy` 量化工具函数，根据精确求解结果组装高密度的私人银行级中文辩论词、量化归因与风控 VETO 说明；
   - 优势：无需任何外部密钥、0 幻觉数字、单次完整 5-Agent 投决会仅耗时 150–400ms（SSE 模式下通过克制的 `180ms–320ms` 节律流式推送每步，提供极具仪式感的“实时推演观摩体验”）。
2. **模式 B — 可选 BYOK 大模型深度增强（OpenAI / Gemini / DeepSeek）**：
   - 支持服务端环境变量（`OPENAI_API_KEY`、`GEMINI_API_KEY`、`DEEPSEEK_API_KEY`）或前端透传请求头（`X-LLM-Provider: openai|gemini|deepseek`、`X-LLM-Api-Key`、`X-LLM-Model`）；
   - **严苛防幻觉架构（Tool-First Grounding）**：数值权重、夏普、VETO 判定与交易滑点**100% 仍由 Python `scipy` 工具函数确定性计算**，仅将工具 JSON 结果喂给 LLM 生成更丰富的深度宏观叙事与 CIO 纪要润色；若外部 API 超时（>8s）或鉴权失败，自动无缝回退至模式 A 并在 `mode` 字段透明标注，保证业务永不中断。

---

## 3. 多维动态闭环仿真引擎 (`Aurelia SimLab`)

传统静默回测只能看后视镜，普通静态蒙特卡洛忽略了**波动聚集、危机相关性崩塌、实盘交易滑点、动态再平衡与人性情绪恐慌**。`Aurelia SimLab` 构建三层耦合的真实动态金融仿真系统。

### 3.1 四体制马尔可夫切换 + GARCH(1,1) + 肥尾 Student-$t$ 市场生成器 (`market_sim.py`)

按月步进（默认 `horizonMonths = 60`，支持 `24–120` 个月，对应 2–10 年实时推演），每一步 $t$ 生成 10 维多资产联合收益率向量 $\mathbf{r}_t \in \mathbb{R}^{10}$：

#### Step 1：4 体制离散马尔可夫链（Markov Regime Switching）
定义 4 个宏观体制状态 $s_t \in \{\text{EXPANSION}, \text{STAGFLATION}, \text{CRISIS}, \text{RECOVERY}\}$：

| 当前体制 $s_{t-1}$ \ 下一体制 $s_t$ | `EXPANSION` (繁荣扩张) | `STAGFLATION` (滞胀紧缩) | `CRISIS` (流动性危机) | `RECOVERY` (复苏修复) | 典型持续均值 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`EXPANSION`** | **0.92** | 0.05 | 0.03 | 0.00 | ~12.5 月 |
| **`STAGFLATION`** | 0.06 | **0.82** | 0.08 | 0.04 | ~5.6 月 |
| **`CRISIS`** | 0.00 | 0.06 | **0.74** | 0.20 | ~3.8 月 |
| **`RECOVERY`** | 0.24 | 0.04 | 0.02 | **0.70** | ~3.3 月 |

> 支持**用户主动危机冲击注入（Shock Injection）**：可配置 `injectShock: { stepMonth: 18, regime: "CRISIS" | "STAGFLATION", durationMonths: 6 }`，让用户亲眼在时间轴中段人为制造一场流动性危机或滞胀风暴，实时观察智能体如何应激防卫！

#### Step 2：体制条件漂移 $\boldsymbol{\mu}(s_t)$、波动缩放与相关性崩塌矩阵 $\mathbf{R}(s_t)$
- **`EXPANSION`**：基线 CMA 收益率 $\times 1.18$（权益偏强），波动缩放系数 $k_{\text{vol}} = 0.86$，相关性矩阵维持基线 $\mathbf{R}_0$（股债负相关 `-0.18`）；
- **`STAGFLATION`**：权益预期年化下调 `-14%`（科技 `-20%`）、美债下调 `-10%`、**黄金上调 `+18%`**、货币上调 `+1.5%`，波动缩放 $k_{\text{vol}} = 1.35$，**股债相关性翻正（`+0.32`）** 复刻 2022 股债双杀；
- **`CRISIS`**：权益预期年化下调 `-42%`、REITs `-38%`、**美债上调 `+18%`**、中债 `+8%`、黄金 `+12%`，波动缩放 $k_{\text{vol}} = 2.05$，权益间相关性向 `0.85` 压缩（$\mathbf{R}_{\text{eq}} \leftarrow 0.55\mathbf{R}_0 + 0.45\mathbf{1}\mathbf{1}^T$）并投影至最近正定矩阵；
- **`RECOVERY`**：权益预期年化上调 `+24%`（科技 `+32%`），波动缩放 $k_{\text{vol}} = 1.15$，相关性逐步回归基线。

#### Step 3：GARCH(1,1) 波动率聚集动态（Volatility Clustering）
对每个资产 $i$ 维护条件月方差 $h_{i,t}$，确保危机退去后波动不会瞬间归零而是呈现真实衰减余震：
$$h_{i,t} = \omega_i(s_t) + \alpha \cdot \epsilon_{i,t-1}^2 + \beta \cdot h_{i,t-1}$$
其中 $\alpha = 0.09, \; \beta = 0.86$（持续度 $\alpha + \beta = 0.95 < 1$ 保证平稳），$\omega_i(s_t) = (1 - \alpha - \beta)\cdot \frac{(k_{\text{vol}}(s_t)\sigma_i)^2}{12}$。

#### Step 4：相关肥尾多维 Student-$t$ 冲击（$\nu = 5$）
1. 对当前体制相关性矩阵做 Cholesky 分解：$\mathbf{L}_t = \text{cholesky}(\mathbf{R}(s_t))$；
2. 抽取独立标准正态向量 $\mathbf{z}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{10})$ 与卡方随机标量 $v_t \sim \chi^2_\nu$；
3. 构造单位方差校准的多维肥尾创新向量：$\boldsymbol{\eta}_t = \sqrt{\frac{\nu - 2}{v_t}} \cdot \mathbf{L}_t \mathbf{z}_t$；
4. 得到当月资产收益率：
   $$r_{i,t} = \frac{\mu_i(s_t)}{12} + \sqrt{h_{i,t}} \cdot \eta_{i,t}, \qquad \epsilon_{i,t} = \sqrt{h_{i,t}} \cdot \eta_{i,t}$$

---

### 3.2 闭环三轨平行对比仿真 (`closed_loop.py`)

在同一条随机种子锁定、毫秒级可复现的市场行情路径 $\{\mathbf{r}_1, \dots, \mathbf{r}_T\}$ 与完全一致的生命周期现金流（月定投 + 可选人生事件大额收支，如第 18 月年终奖 `+¥200,000`、第 36 月置业/学费支出 `-¥300,000`）下，**同步运行三条策略轨道**：

| 对比轨道 | 核心行为机制 | 交易成本与税负建模 | 核心揭示价值 |
| :--- | :--- | :--- | :--- |
| **轨道 A：`Autonomous Agent`<br/>(曜金全自动智能体)** | 1. **漂移监测**：任一资产 $|\Delta w_i| \ge \text{driftThreshold}$（默认 `3.5%`）触发智能再平衡；<br/>2. **体制动态防卫**：检测到进入 `CRISIS` 或 `STAGFLATION`（含 1 个月真实信号确认延迟，拒绝未来函数！）时自动向目标防御权重（增配中债/美债/黄金/现金）平滑切换 `35%` 风险敞口，进入 `RECOVERY` / `EXPANSION` 后分步回补；<br/>3. **自动 TLH 税务收割**：追踪各资产持仓成本与 30 天防洗售锁定期，未实现浮亏 $> 6\%$ 且亏损额 $> ¥3,000$ 时自动换仓收割亏损，节税现金即时再投入组合；<br/>4. **行为护栏**：在回撤超 `-10%` 时自动向用户发出“纪律定投防割肉”干预事件。 | 每笔调仓扣除真实**双边成本**：<br/>• 佣金 `2.5 bps`<br/>• 买卖价差 `3–8 bps`（按资产流动性分级，如 VOO `2 bps`, HK_TECH `7 bps`）<br/>• 平方根冲击滑点 $c_{\text{imp}} = 12 \cdot \sqrt{\frac{\text{OrderNotional}}{\text{ADV}}}$ bps | 量化证明扣除真实交易滑点后，智能体仍能通过**再平衡 + 防御择时 + 节税复利**创造正向净超额 Alpha。 |
| **轨道 B：`Buy & Hold`<br/>(被动买入持有基准)** | 按相同初始目标权重建仓、按相同月定投与人生事件现金流同比例进出，但**从不再平衡、不择时、不做 TLH**。 | 仅建仓与现金流申赎产生基础费率，零再平衡换手。 | 作为理性被动基准，直观展现长期不调仓带来的权益漂移集中与危机期回撤放大。 |
| **轨道 C：`Panic / FOMO Investor`<br/>(情绪化追涨杀跌投资者)** | 模拟经典行为金融散户弱点：<br/>• **恐慌割肉（Panic Sell）**：当组合从高点回撤超过 `-12%` 时，因损失厌恶将 50% 权益仓位恐慌斩仓转入现金，并在危机中暂停月定投；<br/>• **踏空追高（FOMO Re-Entry）**：直到权益市场从底部强劲反弹 `+15%`、情绪转暖后，才高位重新满仓杀回并恢复定投。 | 承受高换手滑点 + 卖在谷底、买在半山腰的巨额隐性择时损耗。 | 精准量化行为金融学中的 **Behavior Gap（行为损益差）**，直观呈现 **AI 行为护栏** 为投资者守住的真金白银（`behavioralSavingsCny`）。 |

#### 仿真归因拆解指标（Alpha Attribution Decomposition）
仿真完成后输出精确到基点（bps）与人民币（CNY）的四维收益归因：
- `rebalanceAlphaBps`：低买高卖再平衡相对 Buy & Hold 贡献的超额年化基点；
- `tlhTaxAlphaBps` & `totalTaxSavedCny`：税务亏损收割再投资产生的复利节税收益；
- `regimeProtectionBps`：体制风控降波在 `CRISIS`/`STAGFLATION` 期间少亏的回撤防御价值；
- `executionCostBps` & `totalExecutionCostCny`：全周期扣除的真实滑点、价差与佣金总成本（显式扣减，体现绝对透明）；
- `behavioralSavingsCny`：轨道 A 终值相对轨道 C（情绪追涨杀跌）多守护的绝对人民币财富。

---

## 4. FastAPI 后端 API 完整契约 (`http://127.0.0.1:8000/api/*`)

后端服务运行在 `uvicorn backend.main:app --host 127.0.0.1 --port 8000`，开启 `CORSMiddleware`（允许 `http://localhost:5173`、`http://127.0.0.1:5173` 及本地开发端口），全部接口使用严格 Pydantic v2 Schema 校验。

### 4.1 `GET /api/health`
检查 Python 量化、多智能体与仿真后端运行状态及可选 LLM 配置。
- **Response `200 OK`**:
```json
{
  "status": "ok",
  "service": "aurelia-quant-agent-sim-backend",
  "version": "1.0.0",
  "pythonVersion": "3.13.14",
  "engines": {
    "scipyQuant": true,
    "agentCouncil": true,
    "markovGarchSim": true
  },
  "llmProvidersConfigured": {
    "openai": false,
    "gemini": false,
    "deepseek": false
  },
  "timestamp": "2026-12-22T07:10:00Z"
}
```

### 4.2 `POST /api/quant/optimize`
调用机构级 Python `scipy.optimize.minimize` (SLSQP) 求解 MVO、有效前沿、Black-Litterman 或 Risk Parity。
- **Request Body**:
```json
{
  "engine": "mvo | black-litterman | risk-parity",
  "riskScore": 64,
  "l2Reg": 0.008,
  "frontierPoints": 35,
  "blViews": [
    {
      "id": "ai-tech-boom",
      "enabled": true,
      "type": "relative",
      "longAssets": [{"assetId": "US_TECH", "weight": 1.0}],
      "shortAssets": [{"assetId": "US_EQ", "weight": 1.0}],
      "expectedDelta": 0.025,
      "confidence": 0.70
    }
  ],
  "constraints": {
    "maxSingleWeight": 0.35,
    "maxVolatility": null
  }
}
```
- **Response `200 OK`**: 返回 `weights` (`Record<AssetId, number>`), `metrics` (`expectedReturn, volatility, sharpe, sortino, var95, cvar95, diversificationRatio, weightedTer, dividendYield`), `riskContributions` (10 资产 MRC/RC%), `frontier` (当 `engine="mvo"` 时返回前沿点阵), `solverMeta` (`method: "SLSQP"`, `converged: true`, `solveTimeMs`).

### 4.3 `POST /api/agents/committee/run`（同步完整推演）
触发完整 5-Agent 投研委员会会议，返回结构化 `CommitteeRunResponse`（见 2.3 节 Schema）。
- **Request Body**:
```json
{
  "personaId": "affluent-growth",
  "riskScore": 64,
  "totalCapitalCny": 2480000,
  "currentWeights": {"US_EQ": 0.24, "US_TECH": 0.184, "...": 0.0},
  "targetWeights": {"US_EQ": 0.23, "US_TECH": 0.14, "...": 0.0},
  "macroScenario": "auto | ai_boom | stagflation | rate_cut | crisis_defense",
  "userPrompt": "当前美股科技超配且市场担忧滞胀反复，请投决会审议我的配置方案并提出再平衡与节税建议。",
  "forceStrictRiskAudit": true,
  "marginalTaxRate": 0.20,
  "taxLots": [
    {"lotId": "LOT-TLT-01", "assetId": "US_BOND", "ticker": "TLT", "costBasisCny": 286000, "currentValueCny": 261000}
  ],
  "llmConfig": {
    "provider": "none | openai | gemini | deepseek",
    "model": null
  }
}
```
- **Optional Headers**: `X-LLM-Provider`, `X-LLM-Api-Key`, `X-LLM-Model`（BYOK 密钥仅存在于本次请求内存，绝不落盘或写入日志）。

### 4.4 `POST /api/agents/committee/stream`（SSE 实时流式推送）
接收与 `/api/agents/committee/run` 完全相同的 Request Body，返回 `Content-Type: text/event-stream; charset=utf-8`，按真实状态机推进实时推送事件，前端可逐帧点亮智能体状态灯、展开工具调用日志与 VETO 警报：
- **SSE Event Types**：
  1. `event: session_start` — `{ sessionId, regimeAssessment, mode }`
  2. `event: agent_thinking` — `{ agentId, agentNameCn, round, statusCn }`
  3. `event: tool_call` — `{ agentId, round, toolCall: AgentToolCall }`
  4. `event: agent_step` — 完整 `AgentStepEvent`（若 `verdict === "VETO"` 则额外触发前端绯红脉冲警示与自动开启修订轮！）
  5. `event: consensus` — 完整 `finalConsensus` 投决会纪要与一键执行票据
  6. `event: done` — `{ sessionId, totalDurationMs, vetoTriggered, revisionCount }`

### 4.5 `POST /api/agents/chat`（实时持仓绑定对话）
供 `AI Wealth Copilot` 工作区与悬浮抽屉使用：传入用户自然语言问题与当前组合快照，由后端量化工具校验后返回与 `CopilotMessage` 兼容的结构化回复（`summaryCn`, `contentCn`, `metrics`, `methodologyNoteCn`, `actions`）。

### 4.6 `POST /api/simulation/closed-loop`（多维动态闭环仿真）
运行 **4-Regime Markov + GARCH(1,1) + Student-$t$** 市场路径，并在同一路径下平行对比 `Autonomous Agent` vs `Buy & Hold` vs `Panic/FOMO Investor`。
- **Request Body**:
```json
{
  "initialCapitalCny": 2480000,
  "monthlyContributionCny": 20000,
  "horizonMonths": 60,
  "targetWeights": {"US_EQ": 0.23, "US_TECH": 0.14, "...": 0.0},
  "riskScore": 64,
  "driftThreshold": 0.035,
  "enableRegimeDefense": true,
  "enableTlh": true,
  "marginalTaxRate": 0.20,
  "fatTailDf": 5,
  "initialRegime": "EXPANSION",
  "injectShock": {
    "enabled": true,
    "stepMonth": 18,
    "regime": "CRISIS",
    "durationMonths": 6
  },
  "lifeEvents": [
    {"month": 12, "labelCn": "年度股权/奖金注入", "amountCny": 180000},
    {"month": 36, "labelCn": "家庭置业/教育阶段提取", "amountCny": -250000}
  ],
  "seed": 202612
}
```
- **Response `200 OK`**:
```json
{
  "simId": "sim-202612-60m",
  "seed": 202612,
  "horizonMonths": 60,
  "steps": [
    {
      "month": 1,
      "dateLabel": "2027-01",
      "regime": "EXPANSION",
      "marketVolatilityAnn": 0.124,
      "agentNavCny": 2534200,
      "buyHoldNavCny": 2531800,
      "panicNavCny": 2531800,
      "agentDrawdown": 0.0,
      "buyHoldDrawdown": 0.0,
      "panicDrawdown": 0.0,
      "agentDrift": 0.011,
      "buyHoldDrift": 0.014,
      "agentWeights": {"US_EQ": 0.232, "...": 0.0},
      "cumulativeTaxSavedCny": 0,
      "cumulativeCostCny": 124
    }
  ],
  "events": [
    {
      "id": "evt-18-regime",
      "month": 18,
      "dateLabel": "2028-06",
      "track": "agent | panic | cashflow",
      "eventType": "REGIME_DERISK | REGIME_RERISK | DRIFT_REBALANCE | TLH_HARVEST | PANIC_SELL | FOMO_REENTRY | GUARDRAIL_INTERVENTION | LIFE_EVENT_CASHFLOW",
      "titleCn": "检测到流动性危机体制：智能体启动防御降波",
      "detailCn": "条件波动率跃升至 26.8%，智能体将权益风险敞口平滑下调 18% 并增配中美国债与黄金，预估单次滑点 4.8 bps。",
      "impactCny": 94500,
      "tone": "gold | emerald | crimson | sapphire"
    }
  ],
  "summary": {
    "agent": { "finalWealthCny": 4682500, "cagr": 0.098, "volatility": 0.094, "sharpe": 0.77, "maxDrawdown": -0.118, "totalTurnoverCny": 1420000, "totalTaxSavedCny": 36400, "totalExecutionCostCny": 4820 },
    "buyHold": { "finalWealthCny": 4361200, "cagr": 0.084, "volatility": 0.126, "sharpe": 0.47, "maxDrawdown": -0.214, "totalTurnoverCny": 0, "totalTaxSavedCny": 0, "totalExecutionCostCny": 680 },
    "panicInvestor": { "finalWealthCny": 3594800, "cagr": 0.049, "volatility": 0.112, "sharpe": 0.21, "maxDrawdown": -0.242, "totalTurnoverCny": 2180000, "totalTaxSavedCny": 0, "totalExecutionCostCny": 7450 }
  },
  "attribution": {
    "rebalanceAlphaBps": 68,
    "tlhTaxAlphaBps": 34,
    "regimeProtectionBps": 52,
    "executionCostBps": -14,
    "netAgentAlphaBps": 140,
    "behavioralSavingsCny": 1087700
  },
  "regimeBreakdown": {
    "EXPANSION": 34,
    "STAGFLATION": 10,
    "CRISIS": 7,
    "RECOVERY": 9
  }
}
```

### 4.7 `POST /api/simulation/montecarlo`（高精度 5,000 路径向量化蒙特卡洛）
利用 NumPy 向量化 Cholesky 矩阵运算在 `< 80ms` 内完成 **5,000 条 10 资产联合路径** 推演（支持正态与 Student-$t$ 肥尾、通胀平减与退休提取），返回与前端 `MonteCarloResult` 100% 兼容的分位数锥、样本路径、终值直方图与 85% 达成率逆向定投建议。

---

## 5. 前端页面交互与视觉呈现契约

为确保这两大核心能力呈现与全站一致的 **Obsidian Private Vault / Alabaster Editorial** 博物馆级质感：

### 5.1 新增主页面：`7. 多智能体投研室 (/agent-council)`
- **顶部投决会指挥台**：宏观议题预设胶囊（`当前组合综合诊断` / `滞胀防御重配` / `AI 生产力进攻` / `极端危机压力演习`）+ 自定义投研指令输入框 + `严格风控审计` 开关 + 可选 `BYOK LLM 设置` 折叠按钮 + 香槟金主按钮 **`召开 5-Agent 投决会`**。
- **5-Agent 实时席位拓扑条**：5 张精奢席位卡横向排列，SSE 流式推进时当前发言智能体浮现香槟金脉冲光环与实时状态标签（`分析中` / `调用 scipy 工具` / `签发 VETO` / `已签批`），上方呈现体制概率微条（繁荣/滞胀/危机/复苏）。
- **多轮辩论与工具调用时间线（核心主区）**：
  - 按 Round 1 → Round 2 (VETO 修订) → Round 3 → Round 4 → Round 5 展开卡片流；
  - 若触发 **`VETO`**，呈现极具仪式感的绯红发丝边框警报卡，清晰列出被否决的具体数学红线，紧接着展示 `quant-agent` 施加紧缩约束后的修订对比表格；
  - 每个智能体卡片内置可折叠的 **`Tool Call Trace`（真实 `scipy` 工具入参/出参等宽数字芯片）**，彻底做到可审计、可解释。
- **右侧/底部《CIO 投决会共识纪要与执行票据》**：展示推荐新权重 vs 当前权重对比条形图、夏普/波动/滑点/节税对比卡片，并提供 **`一键采纳并应用至组合`** 按钮（实时写入全局 `useWealthStore` 并可跳转再平衡中心执行！）。

### 5.2 升级主页面：`实时闭环仿真与压力测试 (/simulation)`
采用顶部分段 Tab 优雅整合三大机构级仿真能力：
1. **Tab 1 — `闭环动态仿真沙盒 (Closed-Loop SimLab)`（默认首屏）**：
   - **仿真导演控制条**：`Play / Pause` 播放按钮、`单步前进 / 后退`、`倍速 (1x / 2x / 4x / 瞬间完成)`、时间轴拖拽滑块、随机种子重置、以及 **`注入危机冲击 (Crisis / Stagflation)`** 交互按钮 + 人生大额事件开关；
   - **主动态 ECharts 图表**：同步实时生长的 **三条财富曲线（香槟金实线 `Autonomous Agent` vs 蓝宝石虚线 `Buy & Hold` vs 绯红点划线 `Panic/FOMO Investor`）** + 背景半透明宏观体制色带（繁荣淡绿 / 滞胀琥珀 / 危机淡绯红 / 复苏淡蓝）+ 关键触发事件标记点（再平衡 / 体制降波 / TLH / 恐慌割肉）；
   - **实时 Alpha 归因瀑布卡 + 智能体动作直播流（Live Agent Trigger Feed）**：随播放进度逐条弹出智能体真实决策日志（含滑点 bps、节税金额与行为护栏拯救资金）。
2. **Tab 2 — `高精度蒙特卡洛财富推演`**：后端在线时一键解锁 **5,000 条 NumPy 向量化路径** 扇形置信锥与达成概率。
3. **Tab 3 — `6 大历史危机与宏观情景压力测试`**：穿透 2008 / 2015 / 2020 / 2022 / 滞胀 / AI 爆发全组合表现与避风港拆解。
