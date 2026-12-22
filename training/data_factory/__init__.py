"""Aurelia Wealth 65,000-Sample 12-Domain Verified Financial Data Factory."""

from .schema import (
    DATASET_CATALOG,
    DOMAIN_SPECS,
    EVAL_ONLY_DATASETS,
    PROVENANCE_REGISTRY,
    REQUIRED_INVESTOR_FIELDS,
    SPLIT_TARGETS,
    TOOL_SCHEMAS,
    TOTAL_TARGET_SAMPLES,
    TrainingSample,
)

__all__ = [
    "DATASET_CATALOG",
    "DOMAIN_SPECS",
    "EVAL_ONLY_DATASETS",
    "PROVENANCE_REGISTRY",
    "REQUIRED_INVESTOR_FIELDS",
    "SPLIT_TARGETS",
    "TOOL_SCHEMAS",
    "TOTAL_TARGET_SAMPLES",
    "TrainingSample",
]
