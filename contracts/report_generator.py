#!/usr/bin/env python3
"""ReportGenerator: aggregate validation + violations → report_data.json + optional PDF."""
from __future__ import annotations

import argparse
import glob
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
from contracts._common import load_jsonl
from contracts.registry import find_by_check_id


def load_latest_validation_reports() -> list[dict[str, Any]]:
    d = ROOT / "validation_reports"
    if not d.exists():
        return []
    paths = sorted(glob.glob(str(d / "week3_*.json")) + glob.glob(str(d / "week5_*.json")))
    out = []
    for p in paths[-5:]:
        out.append(json.loads(Path(p).read_text(encoding="utf-8")))
    return out


def load_violations() -> list[dict[str, Any]]:
    p = ROOT / "violation_log" / "violations.jsonl"
    if not p.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("_injection_documentation"):
            continue
        out.append(rec)
    return out


def _action_for_failure(check_id: str, message: str | None) -> str | None:
    reg = find_by_check_id(check_id)
    if reg:
        fpath = reg.get("remediation_file", "")
        cyaml = reg.get("contract_clause_yaml_path", "")
        sclause = reg.get("schema_clause", "")
        cid = reg.get("contract_id", "")
        contact = reg.get("contact", "")
        subscriber = reg.get("subscriber_id", "")
        contact_info = f" Contact {contact} for {subscriber}." if contact and subscriber else ""
        return (
            f"Edit `{fpath}` so data satisfies contract `{cid}` "
            f"(YAML `{cyaml}`, schema `{sclause}`); runner check `{check_id}`. "
            f"Detail: {message or 'see validation report'}.{contact_info}"
        )
    return None


def build_recommended_actions(
    reports: list[dict[str, Any]], violations: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Fully data-driven: driven only by validation results + violation_log + contract_registry."""
    actions: list[dict[str, Any]] = []
    seen: set[str] = set()

    for v in violations:
        cid = str(v.get("check_id") or "")
        if not cid or cid in seen:
            continue
        seen.add(cid)
        msg = v.get("message") or v.get("metrics", {}).get("violation_rate")
        line = _action_for_failure(cid, str(msg) if msg is not None else None)
        if line:
            actions.append({"priority": len(actions) + 1, "action": line, "source": "violation_log"})

    for rep in reports:
        for r in rep.get("results", []):
            if r.get("status") != "FAIL":
                continue
            cid = str(r.get("check_id") or "")
            if not cid or cid in seen:
                continue
            seen.add(cid)
            line = _action_for_failure(cid, r.get("message"))
            if line:
                actions.append({"priority": len(actions) + 1, "action": line, "source": "validation_report"})

    if not actions:
        actions.append(
            {
                "priority": 1,
                "action": "No FAIL rows in loaded reports; run ValidationRunner and ensure contract_registry.yaml maps check_ids.",
                "source": "fallback",
            }
        )
    return actions[:10]


def build_report() -> dict[str, Any]:
    reports = load_latest_validation_reports()
    violations = load_violations()

    total_checks = 0
    passed = 0
    critical = 0
    top_violations: list[dict[str, Any]] = []

    for rep in reports:
        total_checks += int(rep.get("total_checks", 0))
        passed += int(rep.get("passed", 0))
        for r in rep.get("results", []):
            if r.get("severity") == "CRITICAL" and r.get("status") == "FAIL":
                critical += 1
            if r.get("status") == "FAIL" and r.get("severity") in ("CRITICAL", "HIGH") and len(top_violations) < 10:
                top_violations.append(
                    {
                        "check_id": r.get("check_id"),
                        "message": r.get("message"),
                        "severity": r.get("severity"),
                        "records_failing": r.get("records_failing"),
                    }
                )

    score = int((passed / total_checks) * 100) if total_checks else 100
    score = max(0, score - critical * 20)

    narrative = (
        f"Data health score is {score}/100 based on {passed} of {total_checks} checks passing, "
        f"adjusted for {critical} critical contract breaches."
    )

    actions = build_recommended_actions(reports, violations)

    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_health_score": score,
        "narrative": narrative,
        "violations_by_severity": {
            "CRITICAL": critical,
            "HIGH": sum(
                1
                for rep in reports
                for r in rep.get("results", [])
                if r.get("severity") == "HIGH" and r.get("status") == "FAIL"
            ),
            "MEDIUM": sum(
                1
                for rep in reports
                for r in rep.get("results", [])
                if r.get("severity") == "MEDIUM" and r.get("status") == "FAIL"
            ),
        },
        "top_violations_plain_language": top_violations[:3],
        "schema_changes_summary": "See validation_reports/schema_evolution_*.json for the past 7 days.",
        "ai_risk": {
            "embedding_drift": "Within threshold if PASS from ai_extensions.",
            "llm_output_schema": "Stable if violation rate not rising.",
        },
        "recommended_actions": actions,
        "raw": {"validation_reports_loaded": len(reports), "violation_records": len(violations)},
    }
    return report


def write_pdf(report: dict[str, Any], path: Path) -> None:
    try:
        from fpdf import FPDF
    except ImportError:
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 8, "Data Contract Enforcer Report (auto-generated)")
    pdf.ln(4)
    pdf.multi_cell(0, 8, report.get("narrative", ""))
    pdf.ln(4)
    pdf.multi_cell(0, 8, f"Data health score: {report.get('data_health_score', 0)}")
    pdf.output(str(path))


def main() -> None:
    ap = argparse.ArgumentParser(description="ReportGenerator")
    ap.add_argument("--out-dir", default="enforcer_report")
    args = ap.parse_args()

    report = build_report()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report_data.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    pdf_path = out_dir / f"report_{date}.pdf"
    write_pdf(report, pdf_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
