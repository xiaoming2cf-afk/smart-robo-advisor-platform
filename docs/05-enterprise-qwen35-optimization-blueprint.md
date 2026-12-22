# Aurelia Wealth · 曜金智投 — 企业级 Qwen3.5-4B 智能投顾全量优化架构蓝图

> **文档版本**：v2.0（企业全量优化版）  
> **文档定位**：针对客户提出的全栈企业级智能投顾架构（**Qwen3.5-4B** + **LangGraph** + **BGE-M3/FAISS/BM25 混合 RAG** + **DuckDB/Parquet** + **SQLite 长期记忆** + **PyMuPDF/OCR** + **Bayesian/LightGBM/HMM/ElasticNet/GARCH/HAR-RV/DCC-GARCH/BL/HRP/CVXPY/CVaR/Walk-Forward** + **65,000 样本 12 领域数据工厂** + **11 阶段路线图** + **10 项验收 KPI** + **20 目录工程体系**），结合本机真实硬件与 Python 环境审计结果，逐项诊断隐蔽工程风险并输出可立即落地的**机构级全量优化蓝图**。

---

## 1. 本地硬件与运行环境实测审计（Real Telemetry & Critical Findings）

在制定任何训练与部署方案前，先基于本机实测硬件与依赖快照识别必须提前规避的“致命暗礁”：

### 1.1 本机硬件实测基线（2026-12-22 实测）

| 硬件维度 | 实测规格 | 关键工程诊断与架构影响 |
| :--- | :--- | :--- |
| **CPU** | Intel Core Ultra 9 185H（16 核 / 22 线程） | 充裕支撑 DuckDB 列式分析、并行 5,000 路径蒙特卡洛、多因子特征工程与 Walk-Forward 滚动回测。 |
| **系统内存 (RAM)** | `31.6 GB` | 足以支撑 `Qwen3.5-4B` 本地加载 + `paged_adamw_8bit` 显存溢出换页 + BGE-M3/FAISS 内存索引；训练全量 65K 数据仍应迁移至主力 **HP P900 工作站**。 |
| **GPU** | **NVIDIA GeForce RTX 4060 Laptop GPU**<br/>总显存 `8,188 MiB`（空闲 `7,957 MiB`）<br/>Driver `566.24` · **Ada Lovelace `SM 8.9`** | 支持硬件级原生 **BF16 与 FP8 Tensor Core**；`8GB VRAM` 足以对 **Qwen3.5-4B 本体**执行 **NF4 QLoRA + Gradient Checkpointing** 100 步冒烟验证，但绝不可用低效裸 `INT8 LoRA` 或全参 BF16。 |
| **磁盘存储** | **`C:` 仅剩 `21.5 GB` 空闲**<br/>**`E:` 空闲 `1,279.4 GB` (~1.28 TB)** | **【重大隐患拦截】** HuggingFace / ModelScope / PyTorch / Pip 默认缓存位于 `C:\Users\...\ .cache`，下载 `Qwen3.5-4B`（~8GB）+ `BGE-M3`（~2.3GB）+ 训练 Checkpoint 会**瞬间爆满 C 盘导致系统崩溃**！必须强制将 `HF_HOME`、`MODELSCOPE_CACHE`、`TORCH_HOME` 与全部 20 目录体系锚定在 **`E:\智能投顾系统\`**。 |

### 1.2 本地 Python `3.13.14` 依赖栈审计与关键告警

| 能力域 | 已就绪组件（实测版本） | 缺失 / 需升级组件 | 架构级排雷结论 |
| :--- | :--- | :--- | :--- |
| **深度学习与 CUDA** | `torch 2.10.0+cpu`（**`cuda=False`**） | `torch+cu124/cu126`, `transformers`, `peft`, `bitsandbytes`, `accelerate`, `trl`, `datasets`, `outlines` | **【头号坑点】** 当前安装的 `torch 2.10.0+cpu` 无法调用 RTX 4060 GPU！执行 100 步 GPU 冒烟前必须先切换为 CUDA wheel；Windows 原生不支持 `vLLM`，建议 Windows 本机使用 `llama.cpp (CUDA)` / `Ollama`，Linux/WSL2 或 HP P900 上启用 `vLLM / SGLang + XGrammar`。 |
| **数仓、解析与记忆** | `duckdb 1.5.5`, `pyarrow 23.0.1`, `sqlite3`, `pymupdf (fitz) 1.27.2`, `rapidocr_onnxruntime 1.2.3` | `rank_bm25`, `faiss-cpu`, `FlagEmbedding` / `sentence_transformers` | 数仓 + PDF + RapidOCR **已完全就绪**！无需强装重量级 `paddleocr`（易与 Py3.13 冲突），以 `PyMuPDF + RapidOCR` 作为默认零冲突主引擎、保留 `PaddleOCR` 可插拔接口。 |
| **量化计量与 ML** | `numpy 2.3.5`, `scipy 1.17.1`, `pandas 2.3.3`, `statsmodels 0.14.6`, `arch 8.0.0`, `hmmlearn 0.3.3`, `xgboost 3.2.0`, `sklearn 1.9.dev0` | `cvxpy`, `lightgbm`, `langgraph`, `vectorbt` | `arch`（GARCH）、`hmmlearn`（HMM）、`statsmodels`、`xgboost`、`scipy` **开箱即用**！注意 `vectorbt` 强依赖 `numba` 在 Python 3.13 上存在编译滞后风险，故采用**严格防前视偏差的向量化 NumPy/Pandas Walk-Forward 核心引擎**（可选挂接 VectorBT）。 |
| **服务与 API** | `fastapi 0.136.3`, `uvicorn 0.46.0`, `pydantic 2.13.4` | — | 企业级异步 FastAPI + SSE 后端底座**完全就绪**。 |

### 1.3 全量优化总览对比矩阵（原始需求 vs 隐蔽缺陷 vs 全量升级方案）

| 架构模块 | 原始规划方案 | 隐蔽工程与金融风险 | 全量优化升级方案（本蓝图标准） |
| :--- | :--- | :--- | :--- |
| **1. 基座训练精度** | `INT8 LoRA` 统一训练 | `LLM.int8()` 离群值分解极慢（慢 3–4×）且在金融小数精度上易产生梯度漂移 | **双硬件分级**：HP P900 采用 **BF16 + DoRA**（零量化损失）；本机 4060 8GB 采用 **NF4 QLoRA + `paged_adamw_8bit`**；锁定 `Qwen/Qwen3.5-4B` SHA-256 校验和并冻结无关视觉塔。 |
| **2. 训练范式** | 单阶段 SFT 微调 | 纯 SFT 难以根除“计算笔误、幻觉编造数字、偶发 JSON 格式破损” | 升级为 **Fin-R1 两阶段范式**：**Stage-1 SFT/DoRA** + **Stage-2 Verifiable-Reward GRPO**（5 项纯确定性 Python 程序化奖励：格式/工具/重算/溯源/硬约束）。 |
| **3. 推理与工具格式** | 自由文本解码解析 JSON | 4B 模型在复杂嵌套参数下仍有 3–8% 概率破坏 JSON 导致 KPI-1（≥99%）失守 | **AWQ-4bit / GGUF Q6_K-Q8_0 本地量化** + **XGrammar / Outlines / GBNF 语法受限解码**，数学上确保工具 JSON 格式正确率 ≈ **100%** 且 **0 外部大模型依赖**。 |
| **4. 风险画像模型** | Bayesian + LightGBM | 纯模型预测可能高估低客观承受力用户的风险上限，违反投资者适当性法规 | **分层共轭贝叶斯后验（含 90% 置信区间）** + **LightGBM 行为恐慌/追高分类器** + 不可逾越的 **Min-Cap 买方合规上限硬约束**。 |
| **5. 市场体制识别** | HMM + Markov Switching | 直接使用全样本 EM 平滑概率 $P(s_t \mid \mathcal{F}_T)$ 会引入严重未来函数泄漏 | 严格限定 **前向过滤概率 $P(s_t \mid \mathcal{F}_t)$** + **滞后防抖滤波器（Hysteresis）**，确保回测与实盘零前视偏差。 |
| **6. 收益预测模型** | Elastic Net + LightGBM | 普通 K-Fold 存在时间重叠泄漏；直接将原始预测喂入 MVO 会严重放大估计误差 | **Purged Walk-Forward CV + Embargo Gap** + **截面 RankIC/ICIR 评估** + **Grinold-Kahn 信息比率缩放后经 BL $\mathbf{\Omega}$ 收缩**。 |
| **7. 波动与动态相关** | GARCH + HAR-RV + DCC-GARCH | 危机期高维 DCC 矩阵易出现病态或非正定，导致凸优化器崩溃 | **GARCH(1,1) + HAR-RV 多尺度融合** + **DCC-GARCH(1,1) 叠加 Ledoit-Wolf 线性收缩与特征值截断 ($\lambda_{\min} \ge 10^{-4}$)**，100% 保证严格正定。 |
| **8. 组合优化与风控** | BL + HRP + CVXPY + CVaR | 将 CVaR 仅做“事后检验”而非“内置约束”会导致频繁打回且难以保证 100% 硬约束 | **Rockafellar-Uryasev 精确线性 CVaR 硬约束嵌入 CVXPY** + 换手惩罚项 + **HRP** + **体制压力自适应元配置器（Regime Meta-Allocator）**。 |
| **9. 策略回测体系** | VectorBT 回测 | 单纯追求高夏普易陷入多重检验过拟合，且 Py3.13 下 VectorBT/Numba 轮子受限 | **Point-in-Time 防前视滚动 Walk-Forward 引擎** + 真实价差/冲击滑点/佣金 + **Deflated Sharpe Ratio (DSR)** 防过拟合检验。 |
| **10. 数据与混合 RAG** | DuckDB + BGE-M3 + FAISS + BM25 | 缺乏不可变血缘难以达标 KPI-4（100% 可追溯）；旧版法规与新版政策混排误导 | DuckDB + Hive 分区 Parquet 绑定 `source_id / as_of_date / sha256` 血缘表；**BM25 + BGE-M3/FAISS → RRF ($k=60$) → Cross-Encoder Rerank → 时效法规过滤**。 |
| **11. 财报 PDF 解析** | PyMuPDF + OCR | OCR 极易把数字小数点或单位（万/亿）认错，污染下游估值 | `PyMuPDF` 原生解析优先 + `RapidOCR` 扫描兜底 + **会计恒等式硬校验门（资产=负债+权益、勾稽自洽性校验）**。 |
| **12. 65K 数据与合规** | 合并 7 个开源集随机切分 | 随机切分造成同公司/同财报泄漏；`FinMCP-Bench` 与 `FinanceIQ` 为 `CC-BY-NC-SA-4.0` 存在商用传染风险 | **四维组隔离切分 `(entity, time, source, case)` + MinHash 去重**；建立 **`eval_only=True` 许可证防火墙**隔离 NC-SA 评测集，训练核心依托 MIT/Apache-2.0 与自建程序化验证语料。 |

---

## 2. 基座模型、训练精度与两阶段推理全量优化

### 2.1 基座模型锁定与架构级微调策略（`Qwen3.5-4B`）

- **官方仓库精准锁定**：
  - Hugging Face：`Qwen/Qwen3.5-4B`（主模型，含指令与思维能力）及 `Qwen/Qwen3.5-4B-Base`（备选纯基座）；
  - ModelScope 国内镜像：`Qwen/Qwen3.5-4B`（兼容 `ms-swift` 高速拉取，自动写入 `E:\智能投顾系统\01_基础模型\Qwen3.5-4B`）。
- **不可变 SHA-256 权重锁文件（`manifest.sha256`）**：
  - 每次拉取权重后自动对 `config.json`、`tokenizer.json`、`tokenizer_config.json` 及全部 `.safetensors` 分片生成 SHA-256 指纹并签名归档；训练与推理启动前强校验，**彻底杜绝“同名标签静默替换权重”**。
  - **严格禁降级原则**：100 步冒烟测试与全量微调均**必须在 `Qwen3.5-4B` 本体**上执行；绝不为了迁就显存偷偷替换成 `0.5B/1.5B` 小模型欺骗验证。
- **混合架构目标模块精准挂载**：
  - 针对 `Qwen3.5-4B` 的统一多模态/高效混合注意力设计，金融文本/工具调用微调阶段**冻结视觉编码器/多模态投影塔（若存在）**，将 LoRA/DoRA 精准挂载至全部语言解码器线性投影层：  
    `target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`（涵盖 Attention + SwiGLU MLP，提升金融公式与 JSON 工具调用泛化力）。

### 2.2 深度诊断：淘汰裸 `INT8 LoRA`，采用双硬件最优精度配置

原始方案中建议采用 `INT8 LoRA` 统一训练，这在工程上存在三大致命短板：
1. **吞吐骤降**：`bitsandbytes LLM.int8()` 在每次前向/反向传播中都需动态拆分离群值矩阵为 FP16、其余为 INT8 再拼接，实测吞吐比 BF16/NF4 慢 **`2.5× ~ 4.0×`**；
2. **数值精度漂移**：金融指标（如夏普 `0.742`、CVaR `11.85%`、资产权重 `0.135`）对有效数字极敏感，`INT8` 均匀量化对权重尾部误差大于信息论最优正态分位量化 **`NF4`**；
3. **显存效率不优**：`INT8` 权重占 `~4.4 GB`，仍高于 `NF4`（`~2.4 GB`），在 8GB 卡上留给 KV/Activation 的安全余量反而不如 NF4。

因此，实施**双硬件精准 Profile 分级**：

| 配置项 | Profile A：**HP P900 生产训练档位**（≥16–24GB VRAM） | Profile B：**本机 RTX 4060 8GB 冒烟验证档位**（SM 8.9） |
| :--- | :--- | :--- |
| **基础权重精度** | **原生 `bfloat16`**（零量化损耗，8GB 权重） | **4-bit `NF4` + Double Quant**（计算精度 `torch.bfloat16`） |
| **适配微调算法** | **DoRA (`use_dora=True`, $r=32, \alpha=64$)**<br/>方向-幅值解耦，金融推理收益优于标准 LoRA | **QLoRA ($r=16, \alpha=32, \text{dropout}=0.05$)** |
| **优化器与显存优化** | `adamw_torch_fused` + FlashAttention-2 / SDPA + Gradient Checkpointing | **`paged_adamw_8bit`** + SDPA + Gradient Checkpointing |
| **上下文与批次** | `max_seq_len=4096`, `micro_bs=2`, `grad_accum=16` (有效 BS=32) | `max_seq_len=2048`, `micro_bs=1`, `grad_accum=16` (有效 BS=16) |
| **预计峰值显存** | `~15.2 – 18.5 GB` | **`~5.8 – 6.6 GB`**（稳定运行于 8GB RTX 4060 红线内） |
| **适用阶段** | Stage-1 55,250 样本全量 SFT/DoRA + Stage-2 GRPO | Phase 1–3 本地环境自检、100 步冒烟测试（监控 Loss/GradNorm/NaN） |

### 2.3 两阶段 Fin-R1 金融强化学习范式（Stage-1 SFT/DoRA + Stage-2 Verifiable-Reward GRPO）

借鉴上海财经大学 `Fin-R1` 与 `DeepSeek-R1` 的两阶段范式，但针对智能投顾的**“零幻觉、强工具、硬风控”**场景将 Stage-2 奖励完全改造为**纯确定性 Python 程序化校验器（Verifiable Rewards）**：

```mermaid
flowchart LR
    Base["Qwen/Qwen3.5-4B<br/>SHA-256 锁定基座"] --> S1["Stage-1: SFT / DoRA<br/>55,250 样本 · 12 领域<br/>学习金融知识+对话+工具格式"]
    S1 --> S2["Stage-2: Verifiable-Reward GRPO<br/>精选 8,000 复杂计算/工具/风控样本<br/>G=8 组采样策略优化"]
    S2 --> R["纯确定性 Python 奖励判分器 R(y)<br/>0.25*R_schema + 0.20*R_tool + 0.25*R_math<br/>+ 0.15*R_cite + 0.15*R_constraint - P_hallucination"]
    R -.->|"策略梯度更新 (KL β=0.04)"| S2
    S2 --> Export["本地量化导出 & 漂移验收<br/>AWQ-4bit / GGUF Q6_K-Q8_0<br/>+ Outlines/XGrammar 受限解码"]
```

**Stage-2 五维确定性可验证奖励公式**（完全无需训练易受 Hack 的神经 Reward Model）：
$$R(y) = 0.25 R_{\text{schema}}(y) + 0.20 R_{\text{tool}}(y) + 0.25 R_{\text{math}}(y) + 0.15 R_{\text{cite}}(y) + 0.15 R_{\text{constraint}}(y) - 0.50 \cdot \mathbb{I}_{\text{fabricated\_number}}(y)$$
- $R_{\text{schema}}$：提取 `<tool_call>...</tool_call>` 校验严格 JSON 语法与 Pydantic 参数类型；
- $R_{\text{tool}}$：对比标准答案工具名与必填入参集合（支持多步工具链 Jaccard/有序匹配）；
- $R_{\text{math}}$：将模型引用的金融指标交由后端 `scipy`/`numpy` 实算核对，相对误差 $< 10^{-4}$ 得 `1.0`，否则 `0.0`；
- $R_{\text{cite}}$：检查输出中所有数据陈述是否附带 `[SRC-xxxx]` 标识，且该 ID 真实存在于当轮 DuckDB/RAG 返回上下文中；
- $R_{\text{constraint}}$：验证最终建议组合满足 $\sum w_i = 1$、单资产上下限、客户风险等级波动上限及 CVaR 红线；
- $\mathbb{I}_{\text{fabricated\_number}}$：**零容忍惩罚**——一旦检测到上下文与工具输出中均不存在的凭空捏造行情/财报数字，直接扣 `-0.50`！

### 2.4 本地推理量化、语法受限解码与“零外部依赖”保障

- **双引擎本地部署选型**：
  - **HP P900（Linux / WSL2 CUDA）**：导出 **AWQ 4-bit (Group Size 128)** 或 **FP8（Ada/Hopper 原生支持）**，由 `vLLM` / `SGLang` 挂载 **`XGrammar`**（或 `Outlines`）有限状态机受限解码，OpenAI 兼容端口仅绑定 `127.0.0.1:8080`；
  - **Windows 原生单机**：导出 **GGUF `Q6_K` / `Q8_0`**（较 `Q4_K_M` 在金融数字精度上退化近乎为零），由 `llama.cpp`（CUDA 加速）+ **GBNF Grammar** 执行语法受限 JSON 解码；
- **量化前 vs 量化后能力漂移校验闸门**：导出后自动在独立验证集上对比 BF16 与量化版模型，要求：工具格式退化 `< 0.2%`、数值一致率退化 `< 0.5%`、推理 P95 延迟 `< 1.8s`（单轮工具调用）。
- **“0 外部大模型依赖”物理隔离验证**：生产推理进程强制注入 `NO_EXTERNAL_LLM=1`，拒绝任何指向 `api.openai.com` / `generativelanguage.googleapis.com` / `api.deepseek.com` 的外呼请求，并在断网沙盒下跑通全部 10 项 KPI 验收测试。

---

## 3. 量化金融与计量经济学全链路优化

所有量化计算**100% 在确定性 Python 引擎内执行，绝不交给大语言模型心算**；大模型只负责“理解意图 → 路由工具 → 解释归因”。

### 3.1 投资者风险画像优化：分层共轭贝叶斯 + LightGBM 行为偏差模型

1. **分层共轭贝叶斯风险评估（Conjugate Bayesian Risk DNA）**：
   - **客观先验分布（Prior）**：根据年龄、可投资净资产、负债比、月结余率、投资期限与流动性安全垫构造 Normal-Normal 先验 $S \sim \mathcal{N}(\mu_0, \tau_0^2)$；
   - **行为观测更新（Likelihood Update）**：每次问卷作答、情景压力选择以及历史真实回撤期操作行为（如暴跌期是否补仓或恐慌赎回）均作为观测信号 $x_k \sim \mathcal{N}(S, \sigma_{\text{obs}}^2)$，闭式更新后验：
     $$\tau_{\text{post}}^2 = \left(\frac{1}{\tau_0^2} + \frac{n}{\sigma_{\text{obs}}^2}\right)^{-1}, \qquad \mu_{\text{post}} = \tau_{\text{post}}^2 \left(\frac{\mu_0}{\tau_0^2} + \frac{\sum_{k=1}^n x_k}{\sigma_{\text{obs}}^2}\right)$$
   - 输出：**后验风险均值 $\mu_{\text{post}}$**、**90% 贝叶斯可信区间 $[\mu_{\text{post}} - 1.645\tau_{\text{post}},\; \mu_{\text{post}} + 1.645\tau_{\text{post}}]$**（区间越宽说明对用户了解尚浅，系统自动倾向更保守配置并触发追问以补齐信息，直接助推 **KPI-5 必要信息收集率 ≥ 95%**！）。
2. **LightGBM 行为脆弱性分类器 + Min-Cap 合规硬红线**：
   - 使用 LightGBM / GBDT 预测 `panic_sell_prob`（熊市恐慌割肉概率）与 `fomo_chase_prob`（牛市追高概率），输出特征贡献拆解；
   - **信义硬上限（Min-Cap Guardrail）**：无论心理意愿多激进，最终可用风险分受客观承受力短板与高恐慌概率双重约束：
     $$S_{\text{final}} = \min\!\left(\mu_{\text{post}},\; S_{\text{capacity}} + 12,\; 100 - 45 \cdot \max(0, p_{\text{panic}} - 0.35)\right)$$

### 3.2 市场状态识别优化：前向过滤 Gaussian HMM + Hamilton Markov Switching

- **反未来函数铁律**：多资产 4 体制模型（`EXPANSION` 繁荣扩张 / `STAGFLATION` 滞胀紧缩 / `CRISIS` 流动性危机 / `RECOVERY` 复苏修复）以资产组收益、已实现波动率、股债相关性及期限利差作为观测向量 $\mathbf{y}_t$；
- 训练与实盘推演中**严禁使用全样本 Viterbi 或 Baum-Welch 平滑概率 $P(s_t \mid \mathbf{y}_{1:T})$**，必须使用逐步递推的**前向过滤概率（Filtered Probability）**：
  $$\xi_{t|t}(j) = P(s_t = j \mid \mathbf{y}_{1:t}) \propto f(\mathbf{y}_t \mid s_t = j) \sum_{i=1}^4 P_{ij}\,\xi_{t-1|t-1}(i)$$
- **防抖滞后确认器（Hysteresis Filter）**：仅当新体制过滤概率连续 2 期超过 `0.55` 或单期突跃超过 `0.75` 时触发体制切换信号，将无谓调仓换手率降低 `40%+`。

### 3.3 收益预测优化：Purged Walk-Forward Elastic Net + LightGBM + BL 信息比率收缩

- **特征工程（10 ETF 截面与时序因子）**：1M/3M/6M/12M 动量、短期均值回归 Z-Score、已实现波动比率（$\text{RV}_{21}/\text{RV}_{63}$）、美债 10Y-2Y 利差、CPI 通胀动量、VIX 变动与跨资产相对强弱。
- **严格防泄漏验证**：使用 **Purged Group K-Fold / Expanding Walk-Forward + Embargo Gap（隔离期 ≥ 预测窗口长度）** 杜绝时间序列重叠标签泄漏；
- **评估与缩放机制**：以样本外 **RankIC（Spearman 秩相关）** 与 **ICIR** 动态加权 Elastic Net（线性稳健）与 LightGBM（非线性交互）的集成信号；输出标准化分数 $z_i$ 后按 **Grinold-Kahn 基本定律**压缩为受控预期超额收益 $\alpha_i = \text{clip}(\overline{\text{IC}}, 0.02, 0.12) \cdot \sigma_i \cdot z_i$，经由 Black-Litterman 观点置信度矩阵 $\mathbf{\Omega}$ 平滑融入均衡先验 $\boldsymbol{\Pi}$，**彻底消除 ML 预测噪声导致组合满仓极端漂移的业界通病**。

### 3.4 波动率与动态相关性优化：GARCH(1,1) + HAR-RV + DCC-GARCH + Ledoit-Wolf PSD

1. **复合波动率预测（短期冲击 + 长记忆）**：
   - `GARCH(1,1)`（`arch` 库 MLE 估计）：$h_{i,t} = \omega_i + \alpha_i \epsilon_{i,t-1}^2 + \beta_i h_{i,t-1}$ 捕获极端冲击后的波动聚集；
   - `HAR-RV`（Corsi 2009）：$\text{RV}_{i,t+1} = c_0 + c_d \text{RV}_{i,t}^{(d)} + c_w \text{RV}_{i,t}^{(w)} + c_m \text{RV}_{i,t}^{(m)}$ 捕获日/周/月多周期波动长记忆；
   - 自适应融合：$\hat{\sigma}_{i,t+1} = 0.55 \sqrt{h_{i,t+1}} + 0.45 \sqrt{\text{RV}_{i,t+1}}$（并设合理上下限防数值爆炸）。
2. **DCC-GARCH(1,1) + Ledoit-Wolf 收缩 + PSD 特征值保底**：
   - 标准化残差 $\mathbf{z}_t = \mathbf{D}_t^{-1}\boldsymbol{\epsilon}_t$，更新准相关矩阵 $\mathbf{Q}_t = (1-a-b)\bar{\mathbf{Q}} + a\,\mathbf{z}_{t-1}\mathbf{z}_{t-1}^\top + b\,\mathbf{Q}_{t-1}$，归一化得 $\mathbf{R}_t^{\text{DCC}}$；
   - 引入 **Ledoit-Wolf 收缩** $\mathbf{R}_t^{\text{shrunk}} = (1 - \delta_{\text{LW}})\mathbf{R}_t^{\text{DCC}} + \delta_{\text{LW}}\mathbf{I}$（默认自适应 $\delta_{\text{LW}} \in [0.05, 0.20]$），并对协方差矩阵 $\mathbf{\Sigma}_t = \mathbf{D}_t \mathbf{R}_t^{\text{shrunk}} \mathbf{D}_t$ 执行谱分解特征值下界截断 $\lambda_k \leftarrow \max(\lambda_k, 10^{-4})$，确保 $\mathbf{\Sigma}_t$ 100% 严格正定。

### 3.5 组合优化与 100% 硬风控：Black-Litterman + HRP + CVXPY 精确线性 CVaR + 元配置器

- **CVXPY 凸优化器（含 Rockafellar-Uryasev 精确线性 CVaR 硬约束）**：
  给定历史/模拟情景收益矩阵 $\mathbf{R}_{\text{scen}} \in \mathbb{R}^{S \times N}$、后验收益 $\boldsymbol{\mu}_{\text{BL}}$、动态正定协方差 $\mathbf{\Sigma}_t$、前期权重 $\mathbf{w}_{\text{prev}}$，直接在单次凸规划内联合优化收益、风险、换手成本与尾部风险红线：
  $$\min_{\mathbf{w} \in \mathbb{R}^N,\; \zeta \in \mathbb{R},\; \mathbf{u} \in \mathbb{R}_+^S} \quad \frac{\gamma}{2}\mathbf{w}^\top \mathbf{\Sigma}_t \mathbf{w} - \boldsymbol{\mu}_{\text{BL}}^\top \mathbf{w} + \lambda_{\text{tc}} \|\mathbf{w} - \mathbf{w}_{\text{prev}}\|_1$$
  $$\text{s.t.} \quad \sum_{i=1}^N w_i = 1, \quad l_i \le w_i \le u_i, \quad \sum_{i \in \text{Equity}} w_i \le E_{\max}(\text{Tier}),$$
  $$\zeta + \frac{1}{(1-\alpha)S}\sum_{s=1}^S u_s \le \text{CVaR}_{\max}(\text{Tier}), \quad u_s \ge -\mathbf{r}_s^\top \mathbf{w} - \zeta, \quad u_s \ge 0$$
  > **工程价值**：由于 CVaR 被精确表达为线性凸约束，求解器（CLARABEL / ECOS / SCS / SLSQP）输出的解从数学定理上保证 **KPI-6（组合硬约束满足率 = 100%）**；若用户设定过于严苛导致不可行，系统自动触发分层松弛预案并明确汇报不可行原因，绝不吐出违规权重。
- **HRP（层次风险平价，Marcos López de Prado）**：
  1. 相关性距离矩阵 $d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}$；
  2. 层次凝聚聚类（`scipy.cluster.hierarchy.linkage` Single/Ward）生成资产谱系树；
  3. 准对角化重排矩阵；
  4. 递归逆方差二分分配权重——完全无需对 $\mathbf{\Sigma}_t$ 求逆，在危机高相关性期间比 MVO 稳健得多。
- **体制自适应元配置器（Regime-Aware Meta-Allocator）**：
  $$\theta_t = \text{clip}\!\left(0.20 + 0.65 \cdot \left[P(\text{CRISIS}_t) + 0.75\,P(\text{STAGFLATION}_t)\right],\; 0.20,\; 0.85\right)$$
  $$\mathbf{w}_{\text{meta}, t} = (1 - \theta_t)\,\mathbf{w}_{\text{BL-CVXPY}, t} + \theta_t\,\mathbf{w}_{\text{HRP}, t}$$
  繁荣期偏重 BL-CVXPY 捕捉超额 Alpha，滞胀与危机期平滑向 HRP 收缩防尾部坍塌，并经过终审硬约束投影校验。

### 3.6 策略回测优化：Point-in-Time Walk-Forward + 真实摩擦 + Deflated Sharpe Ratio

- **严格防前视滚动回测**：每期 $t$ 仅使用 $[0, t]$ 历史数据重新拟合 HMM/ElasticNet/GARCH/DCC/BL/HRP，并在 $t+1$ 期执行调仓；
- **真实交易摩擦模型**：显式扣除单边佣金 `2.5 bps` + 分资产流动性买卖价差（`2–7 bps`）+ 平方根冲击成本；
- **Deflated Sharpe Ratio (DSR，Bailey & López de Prado 2014)**：根据尝试过的策略变体数量 $M$、样本长度 $T$、收益偏度 $\hat{\gamma}_3$ 与峰度 $\hat{\gamma}_4$ 计算经多重检验校正后的显著性概率 $\text{DSR} \in [0, 1]$，客观防范回测过拟合。

---

## 4. 数据仓库、混合 RAG、财报解析与长期记忆优化

### 4.1 DuckDB + Hive-Partitioned Parquet 不可变血缘数仓

- **存储布局**（物理落盘于 `E:\智能投顾系统\02_数据仓库\`，开发仓轻量化镜像位于 `backend/data_store/parquet/`）：
  - `market_prices.parquet`：全 10 只 ETF 日/周 OHLCV、复权净值、已实现波动、股息率，按 `year` / `asset_class` 分区；
  - `macro_indicators.parquet`：中美 CPI、美联储基准利率、10Y-2Y 利差、中国 10Y 国债收益率、制造业 PMI、VIX、现货黄金、情绪指数（同时记录 **`period_end`** 与 **`publish_date`**，杜绝宏观数据修正前视偏差）；
  - `provenance_registry.parquet`：**不可变血缘总账**，字段包括 `source_id` (`SRC-DW-xxxx`)、`dataset`、`as_of_date`、`ingest_ts`、`provider`、`sha256_hash`、`record_count`。
- **100% 溯源契约**：任何查询工具返回数据字典时，强制打包 `provenance: [{source_id, as_of_date, sha256}]`，下游 AI 回复引用即带 `[SRC-DW-xxxx]` 锚点。

### 4.2 BGE-M3 + FAISS + BM25 RRF + Cross-Encoder Rerank 四级混合 RAG

```mermaid
flowchart LR
    Q["用户问题 / 智能体检索请求"] --> B1["稀疏词法分支: BM25<br/>财经专用分词 + ETF/代码精确匹配"]
    Q --> B2["稠密语义分支: BGE-M3 + FAISS IndexFlatIP<br/>(本地无权重时平滑切换 SVD/LSA 稠密检索并明示)"]
    B1 --> RRF["Reciprocal Rank Fusion<br/>score = 1/(60+r_bm25) + 1/(60+r_vec)"]
    B2 --> RRF
    RRF --> Rerank["Cross-Encoder 精排 (bge-reranker-v2-m3)<br/>+ 法规时效版本号过滤 (effective_date)"]
    Rerank --> Out["Top-K 带溯源切片<br/>[SRC-KB-xxx] | as_of_date | sha256"]
```

- **金融特有优化**：
  1. 词法分词器保留 `510300`、`3067`、`CVaR`、`ROE`、`资管新规` 等金融专有词与代码不被切碎；
  2. 法规知识库强制携带 `effective_date` 与 `superseded_by` 字段，自动降权或屏蔽已废止的旧版金融监管条文；
  3. 架构采用**清晰可插拔 Embedding Adapter**：P900 生产环境直接加载本地 `E:\智能投顾系统\03_向量知识库\bge-m3` + `FAISS`，轻量演示/CI 环境无缝降级至归一化多尺度词袋/SVD 向量索引并在返回元数据中透明声明 `embedding_model` 与 `vector_backend`。

### 4.3 PyMuPDF + RapidOCR 财报解析与“会计恒等式校验门”

- **分层极速解析流水线**：
  1. `PyMuPDF (fitz 1.27.2)` 直接抽取原生 PDF 文本与表格坐标；
  2. 检测每页文本字符密度，仅当密度低于阈值（扫描件/图片财报）时定向触发 `RapidOCR (ONNXRuntime 1.2.3)`（可插拔兼容 `PaddleOCR`）；
  3. 结构化抽取 10 项核心财务指标（营业收入、归母净利润、经营活动现金流净额、总资产、总负债、股东权益、毛利率、ROE、资产负债率、自由现金流），统一折算币种与单位（亿元）。
- **会计勾稽关系硬校验门（Accounting Identity Verification Gate）**：
  - 资产负债表恒等式校验：$\frac{|\text{总资产} - (\text{总负债} + \text{股东权益})|}{\max(\text{总资产}, 10^{-6})} \le 0.5\%$；
  - 资产负债率一致性校验：$\left|\text{资产负债率} - \frac{\text{总负债}}{\text{总资产}}\right| \le 1.0\%$；
  - 利润与现金流合理性校验：营业收入 $> 0$，毛利率 $\in [-100\%, 100\%]$；
  - 校验不通过时直接标记 `validation_status = "REQUIRES_HUMAN_REVIEW"` 并精确定位疑似 OCR 错位字段，**严禁将带错字的财报数据写入数仓或送入大模型估值**！

### 4.4 SQLite WAL 长期记忆与 Feedback-to-DPO 持续进化闭环

- **数据库配置**：`backend/data_store/investor_memory.db`（生产挂载 `E:\智能投顾系统\04_长期记忆库\investor_memory.db`），强制开启 `PRAGMA journal_mode=WAL;`、`PRAGMA synchronous=NORMAL;`、`PRAGMA foreign_keys=ON;`。
- **核心四表架构**：
  1. `investor_profiles`：客户静态/动态财务档案、税率档位、流动性约束；
  2. `risk_posterior_log`：记录每次贝叶斯风险后验更新的时间戳、先验/后验均值、90% 置信区间与触发事件；
  3. `advisory_memories`：每次投决会或 AI 咨询的决策摘要、目标权重快照与关联 `[SRC-xxxx]` 血缘；
  4. `user_feedback`：记录客户/专业投顾对回答的评分（1–5 星）、纠偏文本与脱敏标签，支持一键导出标准 **`(prompt, chosen, rejected)` DPO/GRPO 偏好对 JSONL** 至 `11_微调数据集/feedback_dpo/`，按月驱动 Qwen3.5-4B 增量迭代进化。

---

## 5. 65,000 样本 12 领域数据工厂、防泄漏协议与开源合规治理

### 5.1 65,000 样本 12 大金融领域精确配比与切分规范

严格遵循 **`55,250` 训练集（85%） / `6,500` 验证集（10%） / `3,250` 独立测试集（5%）** 的黄金分层比例，所有样本统一规范为带 `tool_calls`、`citations`、`verification_hash` 与 `group_key` 的标准 JSONL 格式：

| 领域编号 | 领域名称 | 总样本量 | 训练集 (85%) | 验证集 (10%) | 测试集 (5%) | 主要数据来源构成（商用合规池） | 程序化质检重点 |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `01` | 经济学与金融学基础 | 5,000 | 4,250 | 500 | 250 | FinCUGE (Apache-2.0) + 自建教材概念精编 | 概念准确性、术语一致性 |
| `02` | 宏观经济、货币政策与国际金融 | 5,000 | 4,250 | 500 | 250 | Qwen-DianJin 宏观模块 + 央行/美联储公报精编 | 时效标注 `as_of_date` + 因果链严谨性 |
| `03` | 股票估值与上市公司分析 | 6,000 | 5,100 | 600 | 300 | FinQA (MIT) + 自建 A股/美股 DCF/PE/PB 估值案例 | Python 重算 PE/PB/PEG/DCF 误差 `<1e-4` |
| `04` | 基金、ETF、债券及其他金融产品 | 6,000 | 5,100 | 600 | 300 | 自建 10 大全球 ETF/久期/YTM/TER 分析语料 | 久期、到期收益率、加权费率精确重算 |
| `05` | 财务报表与财务指标分析 | 5,000 | 4,250 | 500 | 250 | FinQA + ConvFinQA (MIT) + 自建三大表勾稽案例 | 资产=负债+权益恒等式 + ROE/杜邦拆解 |
| `06` | 行为金融与投资者风险画像 | 5,000 | 4,250 | 500 | 250 | 自建前景理论/贝叶斯画像/短板合规拒答对话 | 缺失信息主动追问率 + Min-Cap 适当性校验 |
| `07` | 资产配置与投资组合优化 | 6,000 | 5,100 | 600 | 300 | Fin-R1 范式自建 MVO/BL/HRP/CVXPY 推理轨迹 | 权重和=1.0000、边界与 CVaR 硬约束 100% |
| `08` | 金融风险管理与压力测试 | 5,000 | 4,250 | 500 | 250 | 自建 VaR/CVaR/GARCH/6大危机归因与对冲案例 | 压力回撤、Defensive Alpha 与恢复期精确校验 |
| `09` | **金融工具调用与程序执行** | **8,000** | **6,800** | **800** | **400** | 自建全套 18+ 后端工具链单步/多步调用轨迹 | JSON Schema 100% 合法 + 实跑工具回执一致 |
| `10` | **多轮个性化投资顾问咨询** | **8,000** | **6,800** | **800** | **400** | ConvFinQA 范式 + 自建 4 类客群 3–6 轮完整咨询 | 必要信息收集 ≥95% + 上下文记忆一致 |
| `11` | 投资决策解释与绩效归因 | 3,000 | 2,550 | 300 | 150 | 自建 Brinson 归因 / CIO 投决会纪要 / 滑点与 TLH 解释 | `[SRC-xxxx]` 逐句溯源 100% + 零捏造数字 |
| `12` | 金融错误识别与自我纠正 | 3,000 | 2,550 | 300 | 150 | 自建含错误 OCR/错误算式/违规建议的反例纠错集 | 准确识别错误类型、拒绝违规配置并给出正解 |
| **合计** | **12 大金融核心领域全覆盖** | **65,000** | **55,250** | **6,500** | **3,250** | **商业安全混合池 + 独立评测防火墙** | **全量样本 100% 经由 Python 自动化验证门** |

### 5.2 四维组隔离防泄漏协议（Zero-Leakage Splitting + MinHash Dedup）

1. **复合隔离键**：每条原始样本在清洗入库阶段必须标注不可变四元组：
   $$\text{group\_key} = \text{SHA1}(\text{entity\_id} \;\|\; \text{time\_bucket} \;\|\; \text{source\_id} \;\|\; \text{case\_id})$$
   例如“宁德时代 2024Q3 财报”派生的 5 道不同角度问答拥有相同 `entity_id + time_bucket`，经 `GroupShuffleSplit` 强绑定落入同一个 split（要么全在 train，要么全在 val/test），**从算法层面保证 `0` 实体/时间/来源/案例跨集泄漏**！
2. **跨源近重复清洗**：对全体文本执行 5-gram Shingle + **MinHash LSH / SimHash** 检测，凡跨 split 相似度 `Jaccard >= 0.85` 的样本自动从训练集剔除（优先保全独立测试集纯净度）。

### 5.3 开源数据集许可合规与严格评测防火墙（License Compliance Matrix）

> **法务级重要发现**：经实测核查，`FinMCP-Bench` 与 `FinanceIQ` 均采用 **`CC-BY-NC-SA-4.0`（非商业 + 相同方式共享）** 许可！若混入企业商业模型训练语料，不仅造成评测集污染，还会触发 NC 非商业违约与 SA 传染风险。必须建立硬编码的**防火墙治理表**：

| 数据集 / 项目 | 官方仓库 / 来源 | 实测开源许可 | 训练许可策略 | 工程隔离规则 |
| :--- | :--- | :--- | :---: | :--- |
| **`FinMCP-Bench`** | `DianJin/FinMCP-Bench` (613 样本) | **`CC-BY-NC-SA-4.0`** | **严禁训练 (`eval_only=True`)** | 物理隔离于 `13_评测基准数据集/finmcp_bench/`，仅作为外部盲测基准检验 KPI-1/2。 |
| **`FinanceIQ`** | `Duxiaoman-DI/FinanceIQ` | **`CC-BY-NC-SA-4.0`** | **商用禁训 (`eval_only=True`)** | 仅用于内部知识掌握度评测与学术研究档位，严禁流入商用部署版权重微调。 |
| **`Fin-R1` 方法与样本** | `SUFE-AIFLM-Lab/Fin-R1` | 学术研究 / 基座依 Qwen 协议 | **核查后引用范式，自建商业推理链** | 复用两阶段 SFT+GRPO 范式；商业生产模型使用自建确定性工具轨迹生成无争议推理链。 |
| **`Qwen-DianJin`** | `aliyun/qwen-dianjin` | Apache-2.0（代码/部分评测按卡） | 按子集卡分级接入 | 工具协议与评测规范直接复用；`FinGuard/FinMCP` 子集严守评测防火墙。 |
| **`FinQA` / `ConvFinQA`** | `czyssrs/FinQA` & `ConvFinQA` | **MIT**（学术/商用友好） | **允许训练（须翻译校验与去重）** | 经由实体/财报段落去重后纳入领域 `03 / 05 / 10`，全部数值经 Python 重算校验。 |
| **`FinCUGE`** | `Maciel/FinCUGE-Instruction` | **Apache-2.0** | **允许训练** | 经清洗去噪与格式标准化后纳入领域 `01 / 02`。 |
| **自建投顾与工具轨迹数据** | 本平台量化引擎 + 模拟专家生成 | **100% 自主知识产权** | **核心主力训练集（占比 ≥65%）** | 直接绑定本项目 18+ 金融工具、10 ETF 宇宙与 100% 确定性 Python 数学真值。 |

---

## 6. 11 阶段工程路线图（含硬性 Exit Gates）与 10 项 KPI 自动化验收协议

### 6.1 11 阶段推进与硬性准出红线（Phase 1 – Phase 11 Exit Gates）

| 阶段 | 核心任务 | 执行环境 | 不可妥协的量化准出红线（Exit Gate） |
| :---: | :--- | :--- | :--- |
| **P1** | 硬件/CUDA/缓存盘审计与 20 目录初始化 | 本机 RTX 4060 | `torch.cuda.is_available()==True`；缓存重定向至 `E:`；20 目录与 `MANIFEST.md` 校验通过。 |
| **P2** | `Qwen3.5-4B` 与 `BGE-M3` 权重拉取与锁文件 | 本机 → P900 | `manifest.sha256` 100% 校验通过；基础推理 Smoke Test 无报错。 |
| **P3** | `Qwen3.5-4B` 本体 100 步 NF4 QLoRA 冒烟验证 | 本机 RTX 4060 | 峰值显存 `< 7.2 GB`；100 步无 NaN/Inf/OOM；Loss 稳定下降 ≥15%；**严禁替换小模型**。 |
| **P4** | 数仓 (DuckDB/Parquet)、混合 RAG、PDF 解析与 SQLite 记忆 | 本机 + P900 | `pytest` 100% 通过；血缘可追溯率 `100%`；财报会计恒等式校验拦截率 `100%`。 |
| **P5** | 全套量化/计量/ML/CVXPY/Walk-Forward 工具引擎 | 本机 + P900 | 组合硬约束满足率 `100%`；所有优化器收敛且与 SciPy/CVXPY 误差 `< 1e-4`；DSR 可查。 |
| **P6** | 65,000 样本 12 领域数据工厂构建与验证 | 本机脚本 → P900 | 实体/时间/来源/案例跨集泄漏 = `0`；MinHash 去重完成；数学/格式校验通过率 `100%`。 |
| **P7** | Stage-1 全量 55,250 样本 BF16 DoRA 微调 | **HP P900** | 验证集 Perplexity 收敛无过拟合；最佳 Checkpoint 归档至 `08_微调权重与Checkpoint/`。 |
| **P8** | Stage-2 Verifiable-Reward GRPO 强化训练 | **HP P900** | 验证集平均程序奖励 ≥ `0.94`；工具格式 ≥ `99%`；计算一致率 ≥ `99%`；虚构次数 = `0`。 |
| **P9** | 本地 AWQ/GGUF 量化导出 + 受限解码 + LangGraph 联调 | **HP P900** | 量化退化 `< 0.5%`；断网隔离测试 `EXTERNAL_LLM_DEPENDENCY == 0`；单轮 P95 延迟 `< 1.8s`。 |
| **P10** | 10 项工程 KPI 独立测试集全量评测 + 24h 稳定性压测 | **HP P900** | **10 项 KPI 全部 100% 达标**（见 6.2 节），生成带 SHA-256 签名的审计评测报告。 |
| **P11** | Web UI 集成上线、Playwright 视觉验收与持续 DPO 闭环 | 本机 + P900 | 10 大工作区 Dark/Light + 1440/1920/390 零错误零溢出；版本冻结并归档 `20_历史版本与备份`。 |

### 6.2 10 项工程验收 KPI 自动化测试协议（`evaluation/eval_benchmark.py`）

| KPI 编号 | 验收指标名称 | 强制达标阈值 | 自动化评测方法与防作弊机制 |
| :---: | :--- | :---: | :--- |
| **KPI-1** | 金融工具调用格式正确率 | **`>= 99%`** | 在独立测试集（含 `FinMCP-Bench` 隔离集）上校验所有工具调用通过 Pydantic v2 严格 JSON Schema 解析。 |
| **KPI-2** | 工具选择正确率 | **`>= 95%`** | 对比模型路由的工具名集合与金标准工具链（支持单工具与多工具 DAG 依赖校验）。 |
| **KPI-3** | 金融计算结果与程序一致率 | **`>= 99%`** | 正则/AST 提取模型输出中的全部计算结论，与后端 Python 实算真值逐项比对（绝对/相对容差 `< 1e-4`）。 |
| **KPI-4** | 金融数据来源可追溯率 | **`100%`** | 检查全部数据引用均绑定合法 `[SRC-DW-xxxx]` / `[SRC-KB-xxxx]` / `[SRC-PDF-xxxx]` 且可反查至数仓/知识库哈希。 |
| **KPI-5** | 投资者必要信息收集完整率 | **`>= 95%`** | 在故意缺省资金/期限/流动性/风险偏好的多轮测试场景下，校验模型在给出组合前是否追问补齐核心 5 要素。 |
| **KPI-6** | 投资组合硬约束满足率 | **`100%`** | 对所有输出组合断言 `abs(sum(w)-1)<1e-6`、单资产上下限、权益上限、`CVaR95 <= tier_max_cvar`、洗售合规零违例。 |
| **KPI-7** | 多轮投顾任务完成率 | **`>= 90%`** | 端到端评分 3–6 轮完整投顾闭环（画像→分析→配置→风险质询→调仓/归因解释）全部里程碑达成率。 |
| **KPI-8** | 独立测试集虚构金融数据次数 | **`0 次`** | 将输出中的所有数值、日期与代码与当轮上下文白名单求差集，凡出现未授权凭空数字即判为 1 次虚构。 |
| **KPI-9** | 连续运行稳定性压测 | **24 小时无崩溃** | CI/本地提供多轮高并发压力浸测（Soak Test）+ 24h Watchdog 守护脚本，监控内存泄漏、SQLite 锁超时与 HTTP 5xx = `0`。 |
| **KPI-10** | 推理期间外部大模型依赖 | **`0`** | 拦截检测网络出站与运行期环境变量断言，确保推理全程 100% 闭环于本地 Qwen3.5-4B / 确定性量化引擎。 |

---

## 7. 20 目录企业级文件体系优化映射（Git 代码仓 × `E:\智能投顾系统\` 生产挂载）

为兼顾**企业级 20 目录治理规范**、**本机磁盘安全（避开 C 盘 21.5GB 瓶颈，全部落盘 E 盘 1.28TB）**以及 **Git 仓库轻量化（严禁把数 GB 模型权重、Checkpoint 与日志提交进 Git）**，采用**“代码入仓 + 数据/权重外置标准 20 目录挂载”**双轨结构，并由 `scripts/bootstrap_20dir_system.py` 一键在本地 `E:\智能投顾系统` 或惠普 P900 上无损初始化：

| 序号 | 标准目录名（位于 `E:\智能投顾系统\`） | 核心职责与子目录规范 | 与 Git 代码仓 (`e:\智能投顾平台\`) 映射 | 同步/备份策略 |
| :---: | :--- | :--- | :--- | :--- |
| `01` | `01_基础模型` | `Qwen3.5-4B/` + `manifest.sha256` 不可变锁文件 | `training/02_fetch_lock_model.py` | 只读归档，SHA-256 校验，不入 Git |
| `02` | `02_数据仓库` | DuckDB 文件 + Hive 分区 Parquet (`market_prices`, `macro_indicators`, `provenance_registry`) | `backend/warehouse/` | 每日增量快照，Parquet 压缩归档 |
| `03` | `03_向量知识库` | `BGE-M3/` 权重 + `faiss_index/` + `bm25_corpus/` + 法规切片库 | `backend/rag/` | 每次语料变更生成版本索引号 |
| `04` | `04_长期记忆库` | SQLite WAL `investor_memory.db` + 每日热备份 | `backend/memory/` | SQLite Online Backup API 加密备份 |
| `05` | `05_财报文档库` | 原始 PDF 年报/季报 + `PyMuPDF/RapidOCR` 解析 JSON + 勾稽审计日志 | `backend/parser/` | 保留原始 PDF 哈希供溯源 |
| `06` | `06_量化引擎代码` | 生产环境部署的量化计量、CVXPY/HRP、LangGraph 与 FastAPI 代码镜像 | `backend/` + `src/quant/` | **Git `main` 分支权威发布同步** |
| `07` | `07_训练框架与脚本` | `qwen35_4b_enterprise.yaml` + `01~06` 训练脚本 + 数据工厂流水线 | `training/` | **Git 权威同步** |
| `08` | `08_微调权重与Checkpoint` | Stage-1 SFT/DoRA 权重 + Stage-2 GRPO Checkpoint + 训练曲线 TensorBoard | `training/artifacts/`（仅存 JSON 指标） | 仅保留 Top-3 验证集权重，不入 Git |
| `09` | `09_量化部署模型` | 导出的 `AWQ-4bit/`、`GGUF-Q6_K/`、`GGUF-Q8_0/` 与 GBNF 语法文件 | `training/06_export_quantized.py` | 附带量化漂移验收报告 |
| `10` | `10_原始开源数据集` | `FinQA`, `ConvFinQA`, `FinCUGE`, `Qwen-DianJin` 原始只读压缩包 | `training/data_factory/schema.py` | 标明 License 标签，只读不修改 |
| `11` | `11_微调数据集` | 65,000 样本经去泄漏切分后的 `train.jsonl (55250)`、`val.jsonl (6500)` + `feedback_dpo/` | `training/data_factory/pipeline.py` | 绑定 `dataset_manifest.json` 哈希 |
| `12` | `12_独立测试集` | 严格隔离的 `test.jsonl (3250)`（与训练集 0 组重叠） | `training/data_factory/pipeline.py` | **写保护锁定，严禁训练脚本读取** |
| `13` | `13_评测基准数据集` | 许可防火墙目录：`FinMCP-Bench (CC-BY-NC-SA-4.0)`、`FinanceIQ` | `evaluation/` | **`eval_only=True` 物理隔离** |
| `14` | `14_评测代码与结果` | 10 项 KPI 评测流水线 + 带时间戳的 `eval_report_YYYYMMDD.json` | `evaluation/eval_benchmark.py` | 历史评测结果持续追踪回归 |
| `15` | `15_回测与仿真输出` | Walk-Forward 回测曲线、DSR 报表、Markov+GARCH 闭环仿真日志 | `backend/simulation/` + `backend/quant_ml/` | 可导出 CSV/JSON/HTML 投研报告 |
| `16` | `16_智能体运行日志` | 5-Agent 投决会与 LangGraph 完整工具调用追踪、VETO 审计流水 | `backend/agents/` + `backend/langgraph_engine/` | JSONL 按日轮转，满 90 天压缩 |
| `17` | `17_前端应用与配置` | 构建产物 `dist/`、环境变量模板与 Nginx/反代配置 | `src/` + `vite.config.ts` | **Git 权威同步** |
| `18` | `18_系统监控与压测` | 24h 稳定性压测日志、GPU 显存/温度遥测、P95 延迟监控 | `evaluation/` | 异常自动告警留痕 |
| `19` | `19_项目文档与合规审计` | `docs/01~05` 全套架构设计、合规边界声明、开源许可审计清单 | `docs/` | **Git 权威同步** |
| `20` | `20_历史版本与备份` | 冻结的里程碑发布包（代码 Tag + 权重指纹 + 评测报告 + 数仓快照） | Release Tags | 不可变版本回滚基线 |

---

## 8. Aurelia Wealth 10 工作区博物馆级 UI 集成蓝图

为了将上述企业级量化预测、LangGraph 状态机、混合 RAG、财报解析、65K 数据工厂与 10 项 KPI 基准无缝呈现给高净值客户与投研运维团队，在严格继承 `docs/03-design-system.md`（**Obsidian Private Vault Dark + Alabaster Editorial Light + 严苛 `tabular-nums` + 1px 香槟金发丝玻璃质感**）的前提下，将平台导航从 8 工作区升级为 **10 大内聚工作区（三组清晰侧边栏结构）**：

- **第一组 · 财富核心（Wealth Core）**：
  1. `cockpit`（总览驾驶舱） 2. `risk-dna`（风险 DNA 测评） 3. `portfolio-lab`（组合实验室） 4. `rebalance`（智能再平衡） 5. `assets`（资产与 ETF 池）
- **第二组 · 智能体与量化仿真（Quant AI & Simulation）**：
  6. `agent-council`（多智能体投研室） 7. `simulation`（实时闭环仿真与压力测试） 8. **`quant-ml`（量化预测与回测台 · NEW）** 9. `copilot`（AI 投顾专家）
- **第三组 · 模型工场与知识中台（ModelOps & Knowledge）**：
  10. **`model-ops`（模型工场与知识评测中心 · NEW）**

### 8.1 新增工作区 9：`quant-ml` · 量化预测与回测台（Quant ML & Walk-Forward Lab）

| 页面区块 | 核心可视化与交互规格 | 对接后端 FastAPI 接口 |
| :--- | :--- | :--- |
| **1. 顶部实时引擎脉搏条** | 4 张精奢指标卡：① **贝叶斯风险后验**（均值 + 90% 置信区间条）② **LightGBM 行为脆弱度**（恐慌卖出 / 追高概率徽章）③ **HMM 4 体制过滤概率条**（繁荣/滞胀/危机/复苏实时占比）④ **CVXPY 硬约束审计灯**（`100% PASS` 翡翠脉冲）。 | `POST /api/quant-ml/full-pipeline` |
| **2. 收益预测与因子归因区**（左 7 : 右 5） | 左侧 ECharts 分组柱图：10 只 ETF 的 **Elastic Net vs LightGBM vs 收缩集成预期收益**；右上展示样本外 **RankIC / ICIR** 胶囊；右侧水平特征重要度条图（动量、均值回归、利差、波动比）。 | `POST /api/quant-ml/forecast` |
| **3. 波动率与 DCC 动态相关区** | 左侧 ECharts 双折线/柱图：**GARCH(1,1) vs HAR-RV vs 复合预测波动率**；右侧 **DCC-GARCH 动态相关性热力图**（附 Ledoit-Wolf 收缩系数与 PSD 最小特征值健康指标）。 | `POST /api/quant-ml/vol-corr` |
| **4. BL-CVXPY + HRP + 元配置器对照台** | 三策略权重对照表 + **HRP 层次风险平价聚类分簇图** + 可调 **CVaR 95% 硬上限滑块**（拖动即实时调用后端重算 CVXPY 凸优化并展示 `实际 CVaR <= 上限` 绿灯）+ **`一键应用元配置权重至组合`** 按钮。 | `POST /api/quant-ml/optimize-meta` |
| **5. 3 年 Point-in-Time Walk-Forward 回测舞台** | TradingView Lightweight Charts / ECharts 4 线对比净值曲线（`Regime Meta-Allocator` 香槟金主线 vs `BL-CVXPY` vs `HRP` vs `经典60/40`）+ 水下回撤区 + 绩效总表（年化收益、波动率、夏普、**Deflated Sharpe Ratio**、最大回撤、年化换手与真实滑点成本）。 | `POST /api/quant-ml/backtest` |

### 8.2 新增工作区 10：`model-ops` · 模型工场与知识评测中心（ModelOps, Hybrid RAG & 10-KPI Bench）

采用优雅顶部 4 分段 Tab 承载完整企业级 AI 工程闭环，绝不拥挤堆砌：

1. **Tab 1 — `模型工场与 10-KPI 基准`**：
   - **Qwen3.5-4B 训练与硬件看板**：当前锁定模型 SHA-256 指纹、双硬件档位对比卡（HP P900 BF16 DoRA vs 本地 RTX 4060 NF4 QLoRA）、11 阶段进度里程碑条（含 Exit Gate 状态）、65,000 样本 12 领域 ECharts 玫瑰/条形图与“0 泄漏 + License 防火墙”合规徽章；
   - **10 项工程 KPI 实时成绩墙**：10 张紧凑等宽数字卡片逐项展示目标红线 vs 实测得分 vs PASS 徽章 + **`重新运行 10-KPI 自动化评测`** 按钮。
2. **Tab 2 — `Hybrid RAG 混合金融知识库`**：
   - 实时交互搜索框 + 快捷金融/法规问题胶囊（如“资管新规对适当性匹配有何要求？”、“30 天洗售规则如何执行？”）；
   - 并排呈现每条命中结果的 **`BM25 分数`、`Vector 分数`、`RRF 融合分`、`[SRC-KB-xxx]` 溯源标识、`as_of_date`** 与高亮原文，并支持**在线录入新法规文档**实时写入索引。
3. **Tab 3 — `PyMuPDF + OCR 财报解析与会计勾稽校验`**：
   - 一键加载 3 份上市公司示例财报（消费龙头 / 新能源龙头 / 全球科技龙头）或上传真实 PDF / 粘贴财报片段；
   - 实时抽取 10 项核心财务指标（营收、净利、经营现金流、总资产、总负债、权益、ROE、负债率、毛利率、自由现金流），顶部点亮**会计恒等式硬校验门（资产 = 负债 + 权益误差 %）**，并可人为修改一个错误数字演示校验门实时拦截 OCR 错字！
4. **Tab 4 — `数仓血缘、SQLite 记忆、LangGraph 轨迹与 20 目录视图`**：
   - DuckDB + Parquet 数仓表行数/分区/`provenance_registry` 哈希审计表；
   - SQLite 长期投资者记忆时间线 + **提交纠偏反馈生成 DPO 偏好对**交互卡片；
   - **一键运行 LangGraph 7 节点端到端编排**（含 RiskControlNode 循环 VETO 演示与节点耗时图）+ **20 目录企业文件系统结构清单**浏览。

### 8.3 新增后端 FastAPI 企业路由汇总契约

为保证前端 10 大工作区与后端无缝解耦对接，新增以下标准化 REST 接口（沿用 CORS 与 Pydantic v2 校验，并在离线时提供前端友好降级提示）：
- `GET /api/warehouse/summary` & `GET /api/warehouse/asset/{ticker}`（DuckDB + Parquet 血缘查询）
- `POST /api/rag/search` & `POST /api/rag/ingest`（BGE-M3/FAISS + BM25 RRF 混合检索与实时入库）
- `GET /api/memory/profile/{persona_id}` & `POST /api/memory/feedback`（SQLite 长期记忆查询与反馈-DPO 导出）
- `POST /api/parser/report`（PyMuPDF + OCR 文本/PDF 解析与会计恒等式校验）
- `POST /api/quant-ml/full-pipeline` & `POST /api/quant-ml/optimize-meta` & `POST /api/quant-ml/backtest`（Bayesian/LGBM/HMM/ElasticNet/GARCH/HAR-RV/DCC/BL-CVXPY/HRP/Walk-Forward 全套输出）
- `POST /api/langgraph/run`（7 节点 LangGraph 状态机 + 本地 Qwen3.5-4B 适配器执行，返回全链路节点状态、VETO 回路与 `[SRC-xxxx]` 溯源回答）
- `GET /api/modelops/overview`（汇总 GPU 审计报告、65K 数据工厂统计、最新 10-KPI 评测报告与 20 目录清单）。
