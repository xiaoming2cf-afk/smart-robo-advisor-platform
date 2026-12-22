"""
Phase 02 — 20-Directory Enterprise System Bootstrapper (`01_基础模型/Qwen3.5-4B` .. `20_历史版本与备份`).

Provisions the complete institutional HP P900 Workstation / air-gapped deployment directory hierarchy
for **Aurelia Wealth · 曜金智投**, complete with per-directory `MANIFEST.md` specifications,
`workspace_index.json`, git repository source mappings, and SHA-256 governance notes.

Usage:
  # Inspect & emit clean manifest JSON in git repo (without polluting repo with 20 empty folders):
  python scripts/bootstrap_20dir_system.py --dry-run

  # One-click HP P900 enterprise provisioning on target workstation drive:
  python scripts/bootstrap_20dir_system.py --target "E:\\智能投顾系统"
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRY_RUN_MANIFEST = WORKSPACE_ROOT / "training" / "artifacts" / "layout_20dir_manifest.json"


@dataclass(frozen=True)
class EnterpriseDirSpec:
    index: int
    dir_name: str
    en_slug: str
    purpose_cn: str
    subdirectories: Tuple[str, ...]
    repo_mapping: Tuple[str, ...]
    phase_owner: str
    storage_tier: str
    governance_policy: str


ENTERPRISE_20_DIRS: Tuple[EnterpriseDirSpec, ...] = (
    EnterpriseDirSpec(
        index=1,
        dir_name="01_基础模型",
        en_slug="base_models",
        purpose_cn="锁定基座模型权重与嵌入/重排模型仓库（强制锁定 Qwen3.5-4B，禁止静默替换小模型）。",
        subdirectories=("Qwen3.5-4B", "BGE-M3", "BGE-Reranker-v2-m3", "checksums"),
        repo_mapping=("training/02_fetch_lock_model.py", "training/config/qwen35_4b_enterprise.yaml"),
        phase_owner="Phase 03",
        storage_tier="NVMe-SSD (Read-Only after SHA-256 lock)",
        governance_policy="必须存在 manifest.sha256 并在每次训练/推理启动前校验 safetensors 完整性。",
    ),
    EnterpriseDirSpec(
        index=2,
        dir_name="02_微调权重与适配器",
        en_slug="finetuned_adapters",
        purpose_cn="存放 100步冒烟、Stage-1 SFT/DoRA、Stage-2 Verifiable GRPO 适配器与合并后 BF16 权重。",
        subdirectories=("smoke_100steps", "stage1_sft_dora", "stage2_grpo_verifiable", "merged_bf16"),
        repo_mapping=("training/03_smoke_train_100steps.py", "training/04_train_sft_lora.py", "training/05_train_grpo_verifiable.py"),
        phase_owner="Phase 05–07",
        storage_tier="NVMe-SSD",
        governance_policy="每次 checkpoint 保存 adapter_config.json、adapter_model.safetensors 及训练指标日志。",
    ),
    EnterpriseDirSpec(
        index=3,
        dir_name="03_量化导出与推理镜像",
        en_slug="quantized_serving",
        purpose_cn="离线本地量化权重 (AWQ W4A16 / GGUF Q4_K_M / Q8_0 / INT8) 及 XGrammar/Outlines JSON Schema 语法文件。",
        subdirectories=("awq_4bit", "gguf_q4_k_m", "gguf_q8_0", "int8_smoothquant", "grammars_xgrammar"),
        repo_mapping=("training/06_export_quantized.py", "training/artifacts/tool_grammars"),
        phase_owner="Phase 08",
        storage_tier="NVMe-SSD",
        governance_policy="必须通过量化前后能力漂移门禁（漂移<1.0%，硬约束保持100%）且外部大模型依赖=0。",
    ),
    EnterpriseDirSpec(
        index=4,
        dir_name="04_原始语料与开源数据集",
        en_slug="raw_datasets",
        purpose_cn="管理 Fin-R1、Qwen-DianJin、FinMCP-Bench(仅评测)、FinQA、ConvFinQA、FinCUGE、FinanceIQ 及自建投顾与工具轨迹。",
        subdirectories=(
            "Fin-R1",
            "Qwen-DianJin",
            "FinMCP-Bench_EVAL_ONLY",
            "FinQA",
            "ConvFinQA",
            "FinCUGE",
            "FinanceIQ",
            "SelfBuilt_Advisory",
            "SelfBuilt_ToolTraces",
        ),
        repo_mapping=("training/data_factory/schema.py",),
        phase_owner="Phase 04",
        storage_tier="HDD/SSD Bulk",
        governance_policy="FinMCP-Bench_EVAL_ONLY 强制设置 eval_only=True 防火墙，严禁进入 train/val。",
    ),
    EnterpriseDirSpec(
        index=5,
        dir_name="05_数据清洗与脱敏工厂",
        en_slug="data_cleaning_factory",
        purpose_cn="存放 SimHash+Jaccard 近重复去重、Python数学验真、PII 脱敏及被门禁拦截的隔离样本。",
        subdirectories=("dedup_simhash", "math_verified", "pii_masked", "rejected_quarantine"),
        repo_mapping=("training/data_factory/pipeline.py",),
        phase_owner="Phase 04",
        storage_tier="NVMe-SSD",
        governance_policy="所有数值样本误差必须 <1e-4，所有引用必须命中不可变 PROVENANCE_REGISTRY。",
    ),
    EnterpriseDirSpec(
        index=6,
        dir_name="06_训练验证测试切分集",
        en_slug="isolated_splits",
        purpose_cn="65,000 样本组隔离切分产物（55,250 train / 6,500 val / 3,250 test）及零泄漏证明清单。",
        subdirectories=("train_55250", "val_6500", "test_3250_isolated", "manifests"),
        repo_mapping=("training/artifacts/starter_corpus",),
        phase_owner="Phase 04",
        storage_tier="NVMe-SSD",
        governance_policy="按 (entity_id, time_bucket, source_id, case_id) 严格隔离，跨集重叠事件必须为 0。",
    ),
    EnterpriseDirSpec(
        index=7,
        dir_name="07_金融知识库与RAG索引",
        en_slug="hybrid_rag_kb",
        purpose_cn="BGE-M3 稠密向量 FAISS 索引、BM25 词法索引、金融法规与研报分块及 [SRC-KB-xxx] 溯源表。",
        subdirectories=("raw_docs", "chunks_provenance", "faiss_index", "bm25_index"),
        repo_mapping=("backend/rag/hybrid_kb.py",),
        phase_owner="Phase 09",
        storage_tier="NVMe-SSD",
        governance_policy="每条知识文档均绑定 SHA-256、as_of_date 及权威机构标签，支撑 100% 来源可追溯。",
    ),
    EnterpriseDirSpec(
        index=8,
        dir_name="08_行情与宏观数据仓库",
        en_slug="market_macro_warehouse",
        purpose_cn="DuckDB + Hive 分区 Parquet 金融数据仓库（10大全球ETF行情、宏观周期指标、不可变溯源账本）。",
        subdirectories=("duckdb", "parquet/market_prices", "parquet/macro_indicators", "parquet/provenance_registry"),
        repo_mapping=("backend/warehouse/duckdb_store.py", "backend/data_universe.py"),
        phase_owner="Phase 09",
        storage_tier="NVMe-SSD",
        governance_policy="严格 Point-in-Time 时间戳管理，严禁回测前视偏差（Look-ahead Bias）。",
    ),
    EnterpriseDirSpec(
        index=9,
        dir_name="09_财报文档与OCR解析缓存",
        en_slug="report_ocr_parser",
        purpose_cn="PyMuPDF 财报 PDF 抽取、RapidOCR/PaddleOCR 扫描件降级缓存与三表会计恒等式校验结果。",
        subdirectories=("pdf_inbox", "pymupdf_extracted", "ocr_fallback", "accounting_validated"),
        repo_mapping=("backend/parser/report_parser.py",),
        phase_owner="Phase 09",
        storage_tier="SSD",
        governance_policy="强制校验 总资产 = 总负债 + 股东权益，异常识别即阻断入库。",
    ),
    EnterpriseDirSpec(
        index=10,
        dir_name="10_量化预测与组合优化引擎",
        en_slug="quant_ml_engine",
        purpose_cn="贝叶斯+LightGBM风险画像、HMM体制识别、ElasticNet/LGBM收益预测、GARCH/HAR-RV/DCC、BL+HRP+CVXPY优化与Walk-Forward回测。",
        subdirectories=(
            "risk_profile_bayesian",
            "regime_hmm",
            "return_forecast",
            "vol_dcc_garch",
            "portfolio_cvxpy_hrp",
            "walkforward_backtest",
        ),
        repo_mapping=("backend/quant_service.py", "backend/quant_ml"),
        phase_owner="Phase 09",
        storage_tier="SSD",
        governance_policy="全部数值计算由确定性 Python/SciPy/CVXPY 执行，严禁由大模型口算替代。",
    ),
    EnterpriseDirSpec(
        index=11,
        dir_name="11_多智能体与LangGraph编排",
        en_slug="langgraph_multi_agent",
        purpose_cn="LangGraph StateGraph 编排定义、5大投委会智能体 Prompt、15类工具Schema与风控 VETO 环路规则。",
        subdirectories=("graphs", "prompts", "tool_schemas", "veto_policies"),
        repo_mapping=("backend/langgraph_engine/graph.py", "backend/agents"),
        phase_owner="Phase 09",
        storage_tier="SSD",
        governance_policy="任何硬约束违规必须触发 RiskControlNode -> AllocationNode VETO 重算直至 100% 合规。",
    ),
    EnterpriseDirSpec(
        index=12,
        dir_name="12_投资者长期记忆与反馈库",
        en_slug="investor_memory_dpo",
        purpose_cn="SQLite WAL 长期投资者记忆库、贝叶斯风险演化轨迹与用户反馈转 DPO/GRPO 持续学习语料。",
        subdirectories=("sqlite_wal", "dpo_feedback_pairs", "persona_snapshots"),
        repo_mapping=("backend/memory/sqlite_memory.py",),
        phase_owner="Phase 09",
        storage_tier="NVMe-SSD (Encrypted Backup)",
        governance_policy="开启 WAL 与外键约束；导出训练偏好对前强制执行 PII 匿名脱敏。",
    ),
    EnterpriseDirSpec(
        index=13,
        dir_name="13_训练配置与实验追踪",
        en_slug="training_configs_tracking",
        purpose_cn="YAML 生产超参配置、GPU 环境诊断报告、训练曲线、显存峰值追踪与实验对比记录。",
        subdirectories=("configs", "metrics_logs", "hyperparam_sweeps", "env_reports"),
        repo_mapping=("training/config/qwen35_4b_enterprise.yaml", "training/01_check_gpu_env.py", "training/artifacts"),
        phase_owner="Phase 01 & 05–07",
        storage_tier="SSD",
        governance_policy="每次实验自动记录 Git Commit、数据集 SHA-256 与硬件 Profile。",
    ),
    EnterpriseDirSpec(
        index=14,
        dir_name="14_10大KPI评测与基准报告",
        en_slug="kpi_evaluation_reports",
        purpose_cn="10大工程验收 KPI 自动化基准评测脚本、FinMCP-Bench 评测结果与历史版本对比报告。",
        subdirectories=("benchmarks", "finmcp_eval", "kpi_reports", "drift_audits"),
        repo_mapping=("evaluation/eval_benchmark.py", "evaluation/latest_eval_report.json"),
        phase_owner="Phase 10",
        storage_tier="SSD",
        governance_policy="上线发布前 10 项 KPI 必须 100% PASS，独立测试集虚构数据必须为 0 次。",
    ),
    EnterpriseDirSpec(
        index=15,
        dir_name="15_合规审计与可追溯证据链",
        en_slug="compliance_provenance_audit",
        purpose_cn="投资者适当性留痕、30天防洗售 (Wash-Sale) 审计、零幻觉证据链与监管报送归档。",
        subdirectories=("provenance_ledger", "suitability_logs", "wash_sale_audits", "zero_hallucination_proofs"),
        repo_mapping=("backend/agents/tools.py", "evaluation/eval_benchmark.py"),
        phase_owner="Phase 10",
        storage_tier="WORM / Append-Only Archive",
        governance_policy="所有投顾建议可逆向追溯至具体 [SRC-xxxx] 源记录与确定性工具调用 ID。",
    ),
    EnterpriseDirSpec(
        index=16,
        dir_name="16_压力测试与24小时压测",
        en_slug="stress_and_24h_soak",
        purpose_cn="6大历史/宏观极端压力情景沙盒、24小时连续运行稳定性压测心跳日志与内存/延迟剖析。",
        subdirectories=("soak_24h", "stress_scenarios", "latency_profiles", "watchdog_logs"),
        repo_mapping=("evaluation/eval_benchmark.py", "backend/simulation"),
        phase_owner="Phase 11",
        storage_tier="SSD",
        governance_policy="24小时连续运行压测要求 0 崩溃、0 NaN/Inf、内存无持续爬坡泄漏。",
    ),
    EnterpriseDirSpec(
        index=17,
        dir_name="17_前后端应用与部署编排",
        en_slug="app_and_deployment",
        purpose_cn="曜金智投 FastAPI 后端、React/Three.js/ECharts 前端构建产物与本地 vLLM/llama.cpp 服务编排。",
        subdirectories=("backend_fastapi", "frontend_aurelia", "local_vllm_service", "service_scripts"),
        repo_mapping=("backend/main.py", "src/", "package.json"),
        phase_owner="Phase 09–11",
        storage_tier="NVMe-SSD",
        governance_policy="生产推理仅绑定 127.0.0.1 / 内网端点，严禁外联任何云端闭源大模型。",
    ),
    EnterpriseDirSpec(
        index=18,
        dir_name="18_运维监控与运行日志",
        en_slug="ops_monitoring_logs",
        purpose_cn="推理延迟日志、GPU 显存/温度遥测、告警规则与结构化异常追踪。",
        subdirectories=("inference_logs", "gpu_telemetry", "alert_rules", "error_traces"),
        repo_mapping=("training/01_check_gpu_env.py",),
        phase_owner="Phase 11",
        storage_tier="SSD (Log Rotation 90d)",
        governance_policy="按日滚动归档并屏蔽敏感客户明文身份信息。",
    ),
    EnterpriseDirSpec(
        index=19,
        dir_name="19_安全权限与离线交付包",
        en_slug="security_airgap_bundles",
        purpose_cn="内网离线 Python Wheel 包、SHA-256 锁定清单、RBAC 策略与开源许可证合规台账。",
        subdirectories=("airgap_wheels", "sha256_locks", "rbac_policies", "license_compliance"),
        repo_mapping=("training/data_factory/schema.py", "backend/requirements.txt"),
        phase_owner="Phase 03 & 11",
        storage_tier="Encrypted Storage",
        governance_policy="确保全部依赖与开源数据集均为商用允许协议（Apache-2.0 / MIT / 自研）。",
    ),
    EnterpriseDirSpec(
        index=20,
        dir_name="20_历史版本与备份",
        en_slug="version_archive_backups",
        purpose_cn="可一键回滚的模型版本快照、SQLite/DuckDB 定期冷备与历史配置归档。",
        subdirectories=("model_snapshots", "db_backups", "config_archive", "rollback_points"),
        repo_mapping=("scripts/bootstrap_20dir_system.py",),
        phase_owner="Phase 11",
        storage_tier="RAID / Cold Backup HDD",
        governance_policy="保留至少最近 3 个通过 10 大 KPI 门禁的完整可回滚生产基线。",
    ),
)

assert len(ENTERPRISE_20_DIRS) == 20, "Must define exactly 20 enterprise directories"


def _render_folder_manifest_md(spec: EnterpriseDirSpec) -> str:
    subs = "\n".join(f"- `{s}/`" for s in spec.subdirectories)
    maps = "\n".join(f"- `{m}`" for m in spec.repo_mapping)
    return (
        f"# {spec.dir_name} (`{spec.en_slug}`)\n\n"
        f"- **序号**: {spec.index:02d} / 20\n"
        f"- **归属阶段**: {spec.phase_owner}\n"
        f"- **推荐存储层**: {spec.storage_tier}\n"
        f"- **核心职责**: {spec.purpose_cn}\n\n"
        f"## 标准子目录\n{subs}\n\n"
        f"## 对应 Git 仓库源码模块\n{maps}\n\n"
        f"## 治理与审计红线\n> {spec.governance_policy}\n"
    )


def build_layout_manifest(target_root: str, mode: str) -> Dict[str, Any]:
    dirs_payload: List[Dict[str, Any]] = []
    total_subdirs = 0
    for spec in ENTERPRISE_20_DIRS:
        total_subdirs += len(spec.subdirectories)
        item = asdict(spec)
        item["subdirectories"] = list(spec.subdirectories)
        item["repo_mapping"] = list(spec.repo_mapping)
        item["full_path_preview"] = str(Path(target_root) / spec.dir_name)
        dirs_payload.append(item)

    return {
        "schema_version": "2.0.0",
        "project": "Aurelia Wealth · 曜金智投 — 20-Directory Enterprise System Layout",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "target_root": target_root,
        "locked_base_model_path": str(Path(target_root) / "01_基础模型" / "Qwen3.5-4B"),
        "directory_count": len(ENTERPRISE_20_DIRS),
        "total_subdirectories": total_subdirs,
        "provisioning_command": 'python scripts/bootstrap_20dir_system.py --target "E:\\智能投顾系统"',
        "directories": dirs_payload,
    }


def provision_target_directory(target_root: Path) -> Dict[str, Any]:
    """Creates all 20 directories, all subdirectories, per-folder MANIFEST.md, and workspace_index.json."""
    target_root.mkdir(parents=True, exist_ok=True)
    created_dirs = 0
    created_manifests = 0

    for spec in ENTERPRISE_20_DIRS:
        folder = target_root / spec.dir_name
        folder.mkdir(parents=True, exist_ok=True)
        created_dirs += 1
        for sub in spec.subdirectories:
            (folder / sub).mkdir(parents=True, exist_ok=True)
            created_dirs += 1
        (folder / "MANIFEST.md").write_text(_render_folder_manifest_md(spec), encoding="utf-8")
        created_manifests += 1

    index_payload = build_layout_manifest(str(target_root), mode="provisioned")
    index_path = target_root / "workspace_index.json"
    index_path.write_text(json.dumps(index_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "status": "PROVISIONED",
        "target_root": str(target_root),
        "top_level_directories": len(ENTERPRISE_20_DIRS),
        "total_directories_ensured": created_dirs,
        "manifests_written": created_manifests,
        "workspace_index": str(index_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 02: Provision 20-Directory Aurelia Wealth Enterprise System")
    parser.add_argument(
        "--target",
        type=str,
        default=r"E:\智能投顾系统",
        help=r'Target root path for HP P900 provisioning (default: E:\智能投顾系统)',
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate layout_20dir_manifest.json without creating 20 folders on disk",
    )
    parser.add_argument(
        "--manifest-out",
        type=str,
        default=str(DEFAULT_DRY_RUN_MANIFEST),
        help="Path to write layout_20dir_manifest.json in dry-run mode",
    )
    args = parser.parse_args()

    if args.dry_run:
        manifest = build_layout_manifest(args.target, mode="dry_run_manifest")
        out_path = Path(args.manifest_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "DRY_RUN_MANIFEST_WRITTEN",
                    "manifest_path": str(out_path),
                    "directory_count": manifest["directory_count"],
                    "total_subdirectories": manifest["total_subdirectories"],
                    "first_dir": manifest["directories"][0]["dir_name"] + "/Qwen3.5-4B",
                    "last_dir": manifest["directories"][-1]["dir_name"],
                    "target_preview": args.target,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    result = provision_target_directory(Path(args.target))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
