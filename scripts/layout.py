"""
20-Directory Semantic Chinese Data-Drive Layout Manager (`模型/基础权重` .. `运维/版本与恢复`).

Defines and provisions the 20 semantic Chinese folders on the E: data drive (`E:\\曜金智投资料`)
for **Aurelia Wealth · 曜金智投**, with zero numeric prefixes and zero underscores in planned
folder names.

Usage:
  # Emit clean manifest JSON without creating folders on disk:
  python scripts/layout.py --dry-run

  # Provision target data-drive directory tree:
  python scripts/layout.py --target "E:\\曜金智投资料"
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


PLANNED_FOLDERS: Tuple[str, ...] = (
    "模型/基础权重",
    "模型/微调适配器",
    "模型/量化与推理镜像",
    "数据/原始语料",
    "数据/清洗与脱敏",
    "数据/训练验证测试集",
    "知识与财报/知识库与检索索引",
    "数据/行情与宏观数仓",
    "知识与财报/财报与解析缓存",
    "引擎/量化预测与组合优化",
    "引擎/投顾流程与编排",
    "引擎/投资者记忆与反馈",
    "训练/配置与实验记录",
    "评测/基准与评测报告",
    "合规/审计与证据链",
    "评测/压力与稳定性测试",
    "应用/前后端与本地服务",
    "运维/监控与运行日志",
    "运维/安全与离线交付",
    "运维/版本与恢复",
)


ENTERPRISE_20_DIRS: Tuple[EnterpriseDirSpec, ...] = (
    EnterpriseDirSpec(
        index=1,
        dir_name="模型/基础权重",
        en_slug="base-models",
        purpose_cn="锁定基座模型权重与嵌入/重排模型仓库（固定基座 Qwen/Qwen3.5-4B，禁止静默替换小模型）。",
        subdirectories=("Qwen3.5-4B", "BGE-M3", "BGE-Reranker", "校验清单"),
        repo_mapping=("training/weights.py", "training/config/qwen.yaml"),
        phase_owner="模型锁定",
        storage_tier="E: HP P900 数据盘",
        governance_policy="必须存在 SHA-256 校验清单并在每次训练或推理启动前校验权重完整性。",
    ),
    EnterpriseDirSpec(
        index=2,
        dir_name="模型/微调适配器",
        en_slug="finetuned-adapters",
        purpose_cn="存放冒烟验证、监督微调（SFT/DoRA）、可验证奖励强化（GRPO）适配器与合并权重。",
        subdirectories=("冒烟检查点", "监督微调", "强化微调", "合并权重"),
        repo_mapping=("training/smoke.py", "training/supervised.py", "training/grpo.py"),
        phase_owner="模型训练",
        storage_tier="E: HP P900 数据盘",
        governance_policy="每次 checkpoint 均保存适配器配置、权重文件与训练指标日志。",
    ),
    EnterpriseDirSpec(
        index=3,
        dir_name="模型/量化与推理镜像",
        en_slug="quantized-serving",
        purpose_cn="存放本地量化权重（AWQ / GGUF / INT8）与结构化工具调用语法约束文件。",
        subdirectories=("AWQ量化", "GGUF量化", "INT8量化", "工具语法约束"),
        repo_mapping=("training/export.py", "training/artifacts/tool_grammars"),
        phase_owner="量化导出",
        storage_tier="E: HP P900 数据盘",
        governance_policy="量化前后需通过回归门禁且推理期间外部大模型依赖为 0。",
    ),
    EnterpriseDirSpec(
        index=4,
        dir_name="数据/原始语料",
        en_slug="raw-datasets",
        purpose_cn="存放金融问答、财报推理、投顾对话与评测隔离集（FinMCP-Bench 仅限评测）。",
        subdirectories=("开源语料", "评测隔离集", "自建投顾语料", "工具调用轨迹"),
        repo_mapping=("training/data_factory/schema.py", "training/data_factory/grounded_corpus.py"),
        phase_owner="数据工厂",
        storage_tier="E: HP P900 数据盘",
        governance_policy="评测隔离集强制标记仅限评测，严禁混入训练集或验证集。",
    ),
    EnterpriseDirSpec(
        index=5,
        dir_name="数据/清洗与脱敏",
        en_slug="data-cleaning",
        purpose_cn="存放近重复去重、Python 数学验真、敏感信息脱敏与异常拦截隔离样本。",
        subdirectories=("去重结果", "数学验真", "脱敏输出", "拦截隔离"),
        repo_mapping=("training/data_factory/pipeline.py",),
        phase_owner="数据工厂",
        storage_tier="E: HP P900 数据盘",
        governance_policy="所有数值样本误差需满足验真阈值，引用必须命中来源登记表。",
    ),
    EnterpriseDirSpec(
        index=6,
        dir_name="数据/训练验证测试集",
        en_slug="isolated-splits",
        purpose_cn="存放按实体/时间/来源/案例四轴组隔离切分的训练、验证与独立测试集。",
        subdirectories=("训练集", "验证集", "独立测试集", "切分清单"),
        repo_mapping=("training/artifacts/starter_corpus",),
        phase_owner="数据工厂",
        storage_tier="E: HP P900 数据盘",
        governance_policy="跨集重叠事件必须为 0，并附带零泄漏核验清单。",
    ),
    EnterpriseDirSpec(
        index=7,
        dir_name="知识与财报/知识库与检索索引",
        en_slug="hybrid-rag-kb",
        purpose_cn="存放金融法规、投研知识切片、BM25 词法索引与向量检索索引及来源哈希。",
        subdirectories=("原始文档", "知识切片", "向量索引", "词法索引"),
        repo_mapping=("backend/rag/hybrid_kb.py",),
        phase_owner="知识检索",
        storage_tier="E: HP P900 数据盘",
        governance_policy="每条知识文档均绑定 SHA-256 与生效日期，真实上报当前检索器。",
    ),
    EnterpriseDirSpec(
        index=8,
        dir_name="数据/行情与宏观数仓",
        en_slug="market-macro-warehouse",
        purpose_cn="存放 DuckDB 与 Parquet 金融行情、宏观利率与不可变来源登记表。",
        subdirectories=("数仓文件", "行情分区", "宏观指标", "来源登记"),
        repo_mapping=("backend/warehouse/duckdb_store.py", "backend/warehouse/real_data_pipeline.py"),
        phase_owner="行情数仓",
        storage_tier="E: HP P900 数据盘",
        governance_policy="严格时间点对齐管理，禁止回测前视偏差，禁止空值静默转零。",
    ),
    EnterpriseDirSpec(
        index=9,
        dir_name="知识与财报/财报与解析缓存",
        en_slug="report-parser-cache",
        purpose_cn="存放 PyMuPDF 财报文本提取、OCR 识别缓存与三表会计恒等式校验记录。",
        subdirectories=("上传财报", "文本抽取", "识别缓存", "勾稽校验"),
        repo_mapping=("backend/parser/report_parser.py",),
        phase_owner="财报解析",
        storage_tier="E: HP P900 数据盘",
        governance_policy="显式区分上传文件、粘贴文本与内置示例，会计恒等式异常立即拦截。",
    ),
    EnterpriseDirSpec(
        index=10,
        dir_name="引擎/量化预测与组合优化",
        en_slug="quant-ml-engine",
        purpose_cn="存放风险画像、体制识别、收益预测、波动率建模、凸优化与样本外回测产物。",
        subdirectories=("风险画像", "市场体制", "收益预测", "波动相关性", "组合优化", "样本外回测"),
        repo_mapping=("backend/quant_service.py", "backend/quant_ml"),
        phase_owner="量化引擎",
        storage_tier="E: HP P900 数据盘",
        governance_policy="所有金融数值计算由确定性 Python 引擎执行，禁止模型口算替代。",
    ),
    EnterpriseDirSpec(
        index=11,
        dir_name="引擎/投顾流程与编排",
        en_slug="langgraph-orchestration",
        purpose_cn="存放投顾状态图编排、5态审批契约、工具白名单注册表与风控复议规则。",
        subdirectories=("状态图定义", "提示词模板", "工具注册表", "风控规则"),
        repo_mapping=("backend/langgraph_engine/graph.py", "backend/langgraph_engine/risk_approval.py"),
        phase_owner="流程编排",
        storage_tier="E: HP P900 数据盘",
        governance_policy="仅在 approved 且可采纳状态下允许采纳目标方案，绝不自动放行。",
    ),
    EnterpriseDirSpec(
        index=12,
        dir_name="引擎/投资者记忆与反馈",
        en_slug="investor-memory-feedback",
        purpose_cn="存放 SQLite WAL 投资者长期记忆、贝叶斯风险轨迹与反馈偏好样本。",
        subdirectories=("记忆数据库", "偏好样本", "画像快照"),
        repo_mapping=("backend/memory/sqlite_memory.py",),
        phase_owner="记忆存储",
        storage_tier="E: HP P900 数据盘",
        governance_policy="开启 WAL 与外键约束；导出偏好样本前完成敏感信息脱敏。",
    ),
    EnterpriseDirSpec(
        index=13,
        dir_name="训练/配置与实验记录",
        en_slug="training-configs-logs",
        purpose_cn="存放训练超参配置、RTX 4060 环境诊断报告、训练曲线与显存占用记录。",
        subdirectories=("训练配置", "指标日志", "超参记录", "环境报告"),
        repo_mapping=("training/config/qwen.yaml", "training/environment.py", "training/artifacts"),
        phase_owner="模型训练",
        storage_tier="E: HP P900 数据盘",
        governance_policy="每次实验自动记录 Git Commit、数据哈希与真实训练设备信息。",
    ),
    EnterpriseDirSpec(
        index=14,
        dir_name="评测/基准与评测报告",
        en_slug="evaluation-benchmarks",
        purpose_cn="存放自动化基准评测脚本、240 题回归测试与版本对比报告。",
        subdirectories=("基准评测", "回归测试", "评分报告", "漂移审计"),
        repo_mapping=("evaluation/benchmark.py", "evaluation/scoring.py", "evaluation/regression_240.py"),
        phase_owner="评测验收",
        storage_tier="E: HP P900 数据盘",
        governance_policy="如实记录逐题结果与汇总指标，禁止虚构或硬编码全量通过。",
    ),
    EnterpriseDirSpec(
        index=15,
        dir_name="合规/审计与证据链",
        en_slug="compliance-audit",
        purpose_cn="存放投资者适当性留痕、30天防洗售审计、工具回执与引用核验归档。",
        subdirectories=("来源台账", "适当性记录", "洗售审计", "引用核验"),
        repo_mapping=("backend/agents/tools.py", "evaluation/benchmark.py"),
        phase_owner="合规审计",
        storage_tier="E: HP P900 数据盘",
        governance_policy="每条投顾建议均可追溯至具体证据编号与确定性工具调用回执。",
    ),
    EnterpriseDirSpec(
        index=16,
        dir_name="评测/压力与稳定性测试",
        en_slug="stress-and-soak",
        purpose_cn="存放历史极端压力情景测试、长时稳定性运行日志与延迟剖析报告。",
        subdirectories=("长时压测", "危机情景", "延迟剖析", "监控心跳"),
        repo_mapping=("evaluation/benchmark.py", "backend/simulation"),
        phase_owner="稳定性测试",
        storage_tier="E: HP P900 数据盘",
        governance_policy="记录真实延迟分位数与异常计数，出现崩溃或 NaN 立即告警。",
    ),
    EnterpriseDirSpec(
        index=17,
        dir_name="应用/前后端与本地服务",
        en_slug="app-and-local-service",
        purpose_cn="存放 FastAPI 后端、React 前端构建产物与本地 Ollama/vLLM 服务编排。",
        subdirectories=("后端服务", "前端产物", "本地推理服务", "启动脚本"),
        repo_mapping=("backend/main.py", "src/", "package.json"),
        phase_owner="应用交付",
        storage_tier="E: HP P900 数据盘",
        governance_policy="推理服务仅绑定本机回环地址，不连接任何云端闭源大模型。",
    ),
    EnterpriseDirSpec(
        index=18,
        dir_name="运维/监控与运行日志",
        en_slug="ops-monitoring-logs",
        purpose_cn="存放推理延迟日志、GPU 显存与温度遥测、告警规则与异常追踪。",
        subdirectories=("推理日志", "设备遥测", "告警规则", "异常追踪"),
        repo_mapping=("training/environment.py",),
        phase_owner="运行监控",
        storage_tier="E: HP P900 数据盘",
        governance_policy="按日轮转归档并屏蔽客户敏感明文标识。",
    ),
    EnterpriseDirSpec(
        index=19,
        dir_name="运维/安全与离线交付",
        en_slug="security-offline-bundles",
        purpose_cn="存放离线依赖包、SHA-256 锁定清单、权限策略与开源协议台账。",
        subdirectories=("离线依赖包", "校验清单", "权限策略", "协议台账"),
        repo_mapping=("training/data_factory/schema.py", "backend/requirements.txt"),
        phase_owner="安全交付",
        storage_tier="E: HP P900 数据盘",
        governance_policy="确保全部依赖与商用语料满足开源许可合规要求。",
    ),
    EnterpriseDirSpec(
        index=20,
        dir_name="运维/版本与恢复",
        en_slug="version-and-recovery",
        purpose_cn="存放可回滚的模型快照、数据库冷备、配置归档与命名迁移台账。",
        subdirectories=("模型快照", "数据冷备", "配置归档", "回滚基线"),
        repo_mapping=("scripts/layout.py",),
        phase_owner="备份恢复",
        storage_tier="E: HP P900 数据盘",
        governance_policy="保留最近通过完整回归门禁的可回滚基线。",
    ),
)

assert len(ENTERPRISE_20_DIRS) == 20, "Must define exactly 20 semantic directories"
assert tuple(spec.dir_name for spec in ENTERPRISE_20_DIRS) == PLANNED_FOLDERS
assert all(not any(ch.isdigit() or ch == "_" for ch in f) for f in PLANNED_FOLDERS), (
    "plannedFolders must contain zero numeric prefixes or underscores"
)


def _render_folder_manifest_md(spec: EnterpriseDirSpec) -> str:
    subs = "\n".join(f"- `{s}/`" for s in spec.subdirectories)
    maps = "\n".join(f"- `{m}`" for m in spec.repo_mapping)
    return (
        f"# {spec.dir_name}\n\n"
        f"- **序号**: {spec.index:02d} / 20\n"
        f"- **归属阶段**: {spec.phase_owner}\n"
        f"- **存储位置**: {spec.storage_tier}\n"
        f"- **核心职责**: {spec.purpose_cn}\n\n"
        f"## 标准子目录\n{subs}\n\n"
        f"## 对应 Git 仓库源码模块\n{maps}\n\n"
        f"## 治理与审计要求\n> {spec.governance_policy}\n"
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
        "schema_version": "3.0.0",
        "project": "Aurelia Wealth · 曜金智投 — 20 Semantic Chinese Folders Layout",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "target_root": target_root,
        "training_device": "RTX 4060 Laptop 8GB",
        "data_drive": "E: HP P900",
        "locked_base_model_path": str(Path(target_root) / "模型" / "基础权重" / "Qwen3.5-4B"),
        "directory_count": len(ENTERPRISE_20_DIRS),
        "total_subdirectories": total_subdirs,
        "plannedFolders": list(PLANNED_FOLDERS),
        "provisioning_command": 'python scripts/layout.py --target "E:\\曜金智投资料"',
        "directories": dirs_payload,
    }


def provision_target_directory(target_root: Path) -> Dict[str, Any]:
    """Creates all 20 semantic directories, subdirectories, per-folder MANIFEST.md, and workspace_index.json."""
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
    parser = argparse.ArgumentParser(description="Provision 20 Semantic Chinese Folders for Aurelia Wealth")
    parser.add_argument(
        "--target",
        type=str,
        default=r"E:\曜金智投资料",
        help=r'Target root path on E: data drive (default: E:\曜金智投资料)',
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate layout_20dir_manifest.json without creating folders on disk",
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
                    "first_dir": manifest["plannedFolders"][0],
                    "last_dir": manifest["plannedFolders"][-1],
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
