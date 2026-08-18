import json
import hashlib
from datetime import datetime
from typing import Dict, Any, List


def generate_content_hash(data_dict: Dict[str, Any]) -> str:
    """Computes SHA-256 hash of deterministic JSON payload."""
    serialized = json.dumps(data_dict, sort_keys=True)
    return "sha256:" + hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def create_recommendation_artifact(
    version: str,
    scope_key: str,
    data_window: Dict[str, Any],
    quality_report_dict: Dict[str, Any],
    model_dict: Dict[str, Any],
    system_dict: Dict[str, Any],
    groups_list: List[Dict[str, Any]],
    status: str = "DRAFT",
    generated_at: str = "2026-08-04T02:00:00+07:00"
) -> Dict[str, Any]:
    """
    Step 13 Specification: Create pool limit recommendation JSON artifact.
    Governance lifecycle: DRAFT -> SIMULATION -> SHADOW -> ACTIVE.
    """
    payload = {
        "artifact_type": "pool_limit_recommendation",
        "version": version,
        "scope_key": scope_key,
        "generated_at": generated_at,
        "config_hash": "sha256:cfg_default_2026",
        "data_window": data_window,
        "quality_report": quality_report_dict,
        "model": model_dict,
        "system": system_dict,
        "groups": groups_list,
        "approval": {
            "maker": None,
            "checker": None,
            "status": status
        }
    }

    payload["content_hash"] = generate_content_hash(payload)
    return payload
