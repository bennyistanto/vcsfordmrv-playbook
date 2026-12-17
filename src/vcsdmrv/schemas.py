"""JSON Schema validation and Adversarial Twin-Track output envelope helpers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

VALID_COMPLIANCE_LEVELS = ("audit_ready", "screening_proxy", "forensic_signal")


def default_schema_dir() -> Path:
    """Return repository `config/schemas/` directory relative to package source."""
    return Path(__file__).resolve().parents[2] / "config" / "schemas"


def validate_against_schema(
    instance: dict[str, Any],
    schema_name: str,
    schema_dir: Path | None = None,
) -> None:
    """Validate a payload dict against a named JSON Schema in `config/schemas/`.

    Raises `jsonschema.ValidationError` if validation fails.
    """
    base_dir = default_schema_dir() if schema_dir is None else Path(schema_dir)
    schema_file = base_dir / schema_name
    if not schema_file.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_file}")

    schema = json.loads(schema_file.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    validator.validate(instance)


def build_twin_track_envelope(
    *,
    module_id: str,
    project_id: str,
    compliance_level: str,
    verra_clauses: list[str],
    claim_summary: str,
    claim_metrics: dict[str, Any],
    assumptions: list[str],
    stress_checks: list[dict[str, Any]],
    vvb_priority_flags: list[str] | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    """Construct and optionally validate an Adversarial Twin-Track module output envelope.

    NOTE: Every module (`01`–`05`) must emit both a Verra-aligned `claim` and a
    red-team `stress_test` section. `overall_status` is derived conservatively from
    individual stress check statuses (`FAIL` -> `FAIL_NEEDS_MITIGATION`, `WARN` -> `WARN`).
    """
    if compliance_level not in VALID_COMPLIANCE_LEVELS:
        raise ValueError(
            f"Invalid compliance_level '{compliance_level}'. "
            f"Expected one of {VALID_COMPLIANCE_LEVELS}."
        )

    statuses = {check.get("status") for check in stress_checks}
    if "FAIL" in statuses:
        overall_status = "FAIL_NEEDS_MITIGATION"
    elif "WARN" in statuses:
        overall_status = "WARN"
    else:
        overall_status = "PASS"

    envelope: dict[str, Any] = {
        "module_id": module_id,
        "project_id": project_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim": {
            "compliance_level": compliance_level,
            "verra_clauses": verra_clauses,
            "summary": claim_summary,
            "metrics": claim_metrics,
            "assumptions": assumptions,
        },
        "stress_test": {
            "overall_status": overall_status,
            "checks": stress_checks,
            "vvb_priority_flags": list(vvb_priority_flags or []),
        },
    }

    if validate:
        validate_against_schema(envelope, "stress_test_schema.json")
    return envelope
