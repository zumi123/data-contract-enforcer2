#!/usr/bin/env python3
"""
ContractGenerator: profile JSONL outputs, inject lineage, emit Bitol-style YAML + dbt + snapshots.

Inference pipeline: load JSONL → flatten nested arrays to a pandas DataFrame → numeric profiles
(min/max/mean/quantiles/std) per measure column → optional ydata-profiling flag → lineage
downstream consumers from Week 4 snapshot → emit machine-checkable `enforcer.machine_checks`
aligned to schema + quality sections. Re-run on any new `outputs/` file; outputs are
deterministic given the same inputs (no hard-coded one-off YAML edits required).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from collections import deque

from contracts._common import latest_lineage_snapshot, load_jsonl, utc_now_iso
from contracts.registry import find_by_producer_contract

try:
    from ydata_profiling import ProfileReport  # noqa: F401 — optional; profiling can be slow on large data

    _HAS_YDATA = True
except Exception:
    _HAS_YDATA = False


def _timestamp_slug() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _numeric_profile(series: pd.Series) -> dict[str, Any]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return {"count": 0}
    return {
        "count": int(s.count()),
        "min": float(s.min()),
        "max": float(s.max()),
        "mean": float(s.mean()),
        "std": float(s.std()) if len(s) > 1 else 0.0,
        "p25": float(s.quantile(0.25)),
        "p50": float(s.quantile(0.50)),
        "p75": float(s.quantile(0.75)),
        "p95": float(s.quantile(0.95)),
        "p99": float(s.quantile(0.99)),
    }


def _flatten_extractions(rows: list[dict]) -> pd.DataFrame:
    flat = []
    for r in rows:
        for f in r.get("extracted_facts") or []:
            flat.append(
                {
                    "doc_id": r.get("doc_id"),
                    "source_hash": r.get("source_hash"),
                    "extraction_model": r.get("extraction_model"),
                    "processing_time_ms": r.get("processing_time_ms"),
                    "fact_confidence": f.get("confidence"),
                    "fact_id": f.get("fact_id"),
                    "entity_refs_count": len(f.get("entity_refs") or []),
                }
            )
    return pd.DataFrame(flat)


def _lineage_start_nodes_for_extractions(lineage: dict | None) -> list[str]:
    if not lineage:
        return []
    starts: list[str] = []
    for n in lineage.get("nodes", []):
        nid = n.get("node_id", "")
        path = str((n.get("metadata") or {}).get("path", ""))
        if "extractions.jsonl" in path or "week3/extractions" in path or nid == "table::outputs/week3/extractions":
            starts.append(nid)
        elif "extractions" in nid.lower() and "table::" in nid:
            starts.append(nid)
    return starts or ["table::outputs/week3/extractions"]


def _downstream_from_lineage(lineage: dict | None, contract_id: str = "") -> list[dict[str, Any]]:
    """BFS forward from contract nodes across edges; populate downstream consumers from registry."""
    if contract_id:
        # Use registry for known contracts
        ifaces = find_by_producer_contract(contract_id)
        if ifaces:
            return [
                {
                    "id": iface.get("subscriber_id", iface.get("consumer", "unknown")),
                    "description": f"Consumer {iface.get('consumer', 'unknown')} via {iface.get('artifact', 'interface')}",
                    "fields_consumed": iface.get("fields_consumed", []),
                    "breaking_if_changed": iface.get("breaking_fields", []),
                    "lineage_target_node_id": f"file::{iface.get('consumer', 'unknown').replace('-', '_')}.py",
                }
                for iface in ifaces
            ]
    
    # Fallback to lineage-based or hardcoded
    if not lineage:
        return [
            {
                "id": "week4-cartographer",
                "description": "Cartographer ingests doc_id and extracted_facts as node metadata",
                "fields_consumed": ["doc_id", "extracted_facts", "extraction_model"],
                "breaking_if_changed": ["extracted_facts.confidence", "doc_id"],
            }
        ]
    nodes = {n["node_id"]: n for n in lineage.get("nodes", [])}
    fwd: dict[str, list[dict[str, Any]]] = {}
    for e in lineage.get("edges", []):
        s = e.get("source")
        if s:
            fwd.setdefault(s, []).append(e)
    starts = _lineage_start_nodes_for_extractions(lineage)
    seen: set[str] = set()
    q: deque[tuple[str, int]] = deque()
    for s in starts:
        if s not in seen:
            seen.add(s)
            q.append((s, 0))
    out: list[dict[str, Any]] = []
    while q:
        cur, depth = q.popleft()
        for e in fwd.get(cur, []):
            tgt = e.get("target")
            if not tgt or tgt in seen:
                continue
            seen.add(tgt)
            q.append((tgt, depth + 1))
            meta = nodes.get(tgt, {}).get("metadata") or {}
            out.append(
                {
                    "id": tgt.replace("file::", "").replace("::", "-")[:56],
                    "description": f"Downstream hop {depth + 1} via {e.get('relationship', 'EDGE')}",
                    "fields_consumed": ["doc_id", "extracted_facts", "extraction_model"],
                    "breaking_if_changed": ["extracted_facts.confidence", "doc_id"],
                    "lineage_target_node_id": tgt,
                }
            )
    if not out:
        return _downstream_from_lineage(None, "")
    return out[:5]


def merge_generator_profile_into_baselines(
    contract_id: str, drift_check_id: str, mean: float, std: float, n: int
) -> None:
    """Persist mean/std for ValidationRunner drift (same key shape as runner)."""
    path = ROOT / "schema_snapshots" / "baselines.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    key = f"{contract_id}:{drift_check_id}"
    data[key] = {
        "mean": mean,
        "std": max(float(std), 1e-9),
        "n": n,
        "source": "contract_generator",
        "updated_at": utc_now_iso(),
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _llm_annotate_column(column: str, samples: list[Any], adjacent: str) -> dict[str, Any]:
    """Optional OpenAI call for ambiguous columns; stub when no API key."""
    stub = _llm_annotations_stub(column, samples)
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return {**stub, "llm_invocation": "skipped_no_OPENAI_API_KEY"}
    try:
        import urllib.error
        import urllib.request

        prompt = (
            f"Data contract column `{column}`. Sample values: {samples[:8]}. "
            f"Adjacent context: {adjacent}. Reply with one line each: DESCRIPTION; RULE; CROSS_COLUMN."
        )
        body = json.dumps(
            {
                "model": os.environ.get("OPENAI_CONTRACT_MODEL", "gpt-4o-mini"),
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 300,
            }
        ).encode()
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            payload = json.loads(resp.read().decode())
        text = payload["choices"][0]["message"]["content"]
        parts = [p.strip() for p in text.replace("\n", ";").split(";") if p.strip()]
        return {
            "description": parts[0] if parts else text[:400],
            "business_rule": parts[1] if len(parts) > 1 else "see_llm_response",
            "cross_column": parts[2] if len(parts) > 2 else adjacent,
            "llm_invocation": "openai_chat_completions",
            "raw_excerpt": text[:800],
        }
    except Exception as ex:
        return {**stub, "llm_invocation": "error", "llm_error": str(ex)}


def _llm_annotations_stub(column: str, samples: list[Any]) -> dict[str, Any]:
    return {
        "description": f"Auto-annotated: {column} observed in extraction pipeline output.",
        "business_rule": f"{column} must remain consistent with upstream document processing.",
        "cross_column": "Correlate with doc_id and source_hash for traceability.",
    }


def build_week3_contract(source: Path, lineage: dict | None) -> dict[str, Any]:
    rows = load_jsonl(source)
    flat = _flatten_extractions(rows)
    prof: dict[str, Any] = {"columns": list(flat.columns)}
    if _HAS_YDATA and len(flat) > 2:
        prof["ydata_profiling"] = "available (run ProfileReport offline if needed)"
    fc = flat["fact_confidence"] if "fact_confidence" in flat.columns else pd.Series(dtype=float)
    nprof = _numeric_profile(fc)

    downstream = _downstream_from_lineage(lineage, "week3-document-refinery-extractions")
    samples = fc.dropna().head(5).tolist() if not fc.empty else []
    generation_warnings: list[str] = []
    if nprof.get("count", 0) > 0:
        m = float(nprof["mean"])
        if m > 0.99:
            generation_warnings.append(
                "confidence mean > 0.99 — likely clamped at ceiling; clause annotated with generator_distribution_warning"
            )
        if m < 0.01:
            generation_warnings.append(
                "confidence mean < 0.01 — likely broken or empty signal; clause annotated with generator_distribution_warning"
            )

    contract_id = "week3-document-refinery-extractions"
    # String column samples (dominant values) for reviewer trust
    model_counts = (
        flat["extraction_model"].value_counts().head(3).to_dict()
        if "extraction_model" in flat.columns and not flat.empty
        else {}
    )
    machine_checks = [
        {
            "id": "week3.doc_id.uuid",
            "column_name": "doc_id",
            "check_type": "uuid",
            "severity": "CRITICAL",
        },
        {
            "id": "week3.extracted_facts.fact_id.uuid",
            "column_name": "extracted_facts[*].fact_id",
            "check_type": "uuid",
            "severity": "CRITICAL",
        },
        {
            "id": "week3.source_hash.sha256",
            "column_name": "source_hash",
            "check_type": "pattern",
            "pattern": r"^[a-f0-9]{64}$",
            "severity": "CRITICAL",
        },
        {
            "id": "week3.extracted_facts.non_empty",
            "column_name": "extracted_facts",
            "check_type": "array_min_items",
            "min_items": 1,
            "severity": "CRITICAL",
        },
        {
            "id": "week3.extracted_facts.confidence.range",
            "column_name": "extracted_facts[*].confidence",
            "check_type": "range",
            "min": 0.0,
            "max": 1.0,
            "severity": "CRITICAL",
            **(
                {
                    "generator_distribution_warning": (
                        f"Observed mean={nprof['mean']:.4f} outside healthy (0.01, 0.99) — review scale"
                    )
                }
                if nprof.get("count") and (float(nprof["mean"]) > 0.99 or float(nprof["mean"]) < 0.01)
                else {}
            ),
        },
        {
            "id": "week3.entities.type.enum",
            "column_name": "entities[*].type",
            "check_type": "enum",
            "values": ["PERSON", "ORG", "LOCATION", "DATE", "AMOUNT", "OTHER"],
            "severity": "CRITICAL",
        },
        {
            "id": "week3.processing_time_ms.positive",
            "column_name": "processing_time_ms",
            "check_type": "range",
            "min": 1,
            "max": None,
            "severity": "HIGH",
        },
        {
            "id": "week3.extraction_model.pattern",
            "column_name": "extraction_model",
            "check_type": "regex",
            "pattern": r"^(claude|gpt)-",
            "severity": "MEDIUM",
        },
        {
            "id": "week3.token_count.positive_inputs",
            "column_name": "token_count.input|output",
            "check_type": "token_count_valid",
            "severity": "HIGH",
        },
        {
            "id": "week3.entity_refs.valid",
            "column_name": "extracted_facts[*].entity_refs",
            "check_type": "entity_refs_in_entities",
            "severity": "CRITICAL",
        },
        {
            "id": "week3.fact_confidence.drift",
            "column_name": "extracted_facts[*].confidence",
            "check_type": "statistical_drift",
            "severity": "HIGH",
        },
    ]

    doc = {
        "kind": "DataContract",
        "apiVersion": "v3.0.0",
        "id": contract_id,
        "info": {
            "title": "Week 3 Document Refinery — Extraction Records",
            "version": "1.0.0",
            "owner": "week3-team",
            "description": "One record per processed document with extracted facts and entities.",
        },
        "servers": {
            "local": {"type": "local", "path": "outputs/week3/extractions.jsonl", "format": "jsonl"},
        },
        "terms": {
            "usage": "Internal inter-system data contract.",
            "limitations": "confidence must remain in 0.0–1.0 float range.",
        },
        "failure_modes": {
            "structural": [
                "Missing doc_id or duplicate doc_id breaks downstream joins.",
                "source_hash not 64-char hex breaks content-addressed caching.",
                "extracted_facts empty array violates minItems contract.",
            ],
            "semantic": [
                "Confidence rescaled to 0–100 passes type=number but breaks consumers expecting probability.",
                "entity_refs pointing outside entities[] causes silent graph errors.",
            ],
            "operational": [
                "token_count input/output zero or missing breaks cost attribution.",
                "processing_time_ms <= 0 indicates invalid pipeline timing.",
            ],
        },
        "schema": {
            "doc_id": {
                "type": "string",
                "format": "uuid",
                "required": True,
                "unique": True,
                "description": "Primary key UUIDv4.",
            },
            "source_path": {
                "type": "string",
                "minLength": 1,
                "description": "Document URI or path; required for audit trail.",
            },
            "source_hash": {
                "type": "string",
                "pattern": "^[a-f0-9]{64}$",
                "required": True,
            },
            "extracted_facts": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "fact_id": {"type": "string", "format": "uuid", "required": True},
                    "confidence": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "required": True,
                    },
                    "entity_refs": {"type": "array", "description": "Must be subset of entities[].entity_id"},
                },
            },
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["entity_id", "type"],
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": ["PERSON", "ORG", "LOCATION", "DATE", "AMOUNT", "OTHER"],
                        }
                    },
                },
            },
            "extraction_model": {
                "type": "string",
                "pattern": "^(claude|gpt)-",
                "required": True,
            },
            "token_count": {
                "type": "object",
                "required": ["input", "output"],
                "properties": {
                    "input": {"type": "integer", "minimum": 1},
                    "output": {"type": "integer", "minimum": 1},
                },
            },
            "processing_time_ms": {"type": "integer", "minimum": 1},
        },
        "quality": {
            "type": "SodaChecks",
            "specification": {
                "checks for extractions": [
                    "missing_count(doc_id) = 0",
                    "duplicate_count(doc_id) = 0",
                    "min(confidence) >= 0.0",
                    "max(confidence) <= 1.0",
                    "invalid_count(entity_type NOT IN ('PERSON','ORG','LOCATION','DATE','AMOUNT','OTHER')) = 0",
                    "row_count >= 1",
                ]
            },
        },
        "lineage": {"upstream": [], "downstream": downstream},
        "profiling": {
            "numeric": {"extracted_facts.confidence": nprof},
            "ydata_profiling": _HAS_YDATA,
            "sample_confidence_values": [float(x) for x in samples],
            "extraction_model_distribution": model_counts,
            "row_count": len(rows),
            "fact_row_count": len(flat),
        },
        "llm_annotations": {
            "extracted_facts.confidence": _llm_annotate_column(
                "extracted_facts.confidence",
                samples,
                f"adjacent_columns={list(flat.columns)}",
            ),
        },
        "enforcer": {
            "contract_id": contract_id,
            "machine_checks": machine_checks,
            "generation_warnings": generation_warnings,
        },
    }
    return doc


def _flatten_events(rows: list[dict]) -> pd.DataFrame:
    recs = []
    for r in rows:
        recs.append(
            {
                "event_id": r.get("event_id"),
                "event_type": r.get("event_type"),
                "aggregate_id": r.get("aggregate_id"),
                "sequence_number": r.get("sequence_number"),
                "occurred_at": r.get("occurred_at"),
                "recorded_at": r.get("recorded_at"),
                "correlation_id": (r.get("metadata") or {}).get("correlation_id"),
            }
        )
    return pd.DataFrame(recs)


def build_week5_contract(source: Path, lineage: dict | None) -> dict[str, Any]:
    rows = load_jsonl(source)
    ev_df = _flatten_events(rows)
    seq_prof = _numeric_profile(ev_df["sequence_number"]) if not ev_df.empty else {}
    contract_id = "week5-event-sourcing-events"
    machine_checks = [
        {
            "id": "week5.recorded_after_occurred",
            "column_name": "recorded_at vs occurred_at",
            "check_type": "timestamp_order",
            "severity": "CRITICAL",
        },
        {
            "id": "week5.sequence.monotonic",
            "column_name": "sequence_number",
            "check_type": "monotonic_per_aggregate",
            "severity": "CRITICAL",
        },
        {
            "id": "week5.event_type.pascalcase",
            "column_name": "event_type",
            "check_type": "pascalcase_registered",
            "registry": ["DocumentProcessed"],
            "severity": "CRITICAL",
        },
        {
            "id": "week5.payload.json_schema",
            "column_name": "payload",
            "check_type": "json_schema",
            "schema_path": "contracts/schemas/events/DocumentProcessed.json",
            "severity": "CRITICAL",
        },
        {
            "id": "week5.metadata.correlation.uuid",
            "column_name": "metadata.correlation_id",
            "check_type": "uuid",
            "severity": "HIGH",
        },
        {
            "id": "week5.aggregate_type.pascalcase",
            "column_name": "aggregate_type",
            "check_type": "regex",
            "pattern": r"^[A-Z][a-zA-Z0-9]*$",
            "severity": "MEDIUM",
        },
        {
            "id": "week5.schema_version.semver",
            "column_name": "schema_version",
            "check_type": "semver",
            "severity": "LOW",
        },
        {
            "id": "week5.event_numeric.drift",
            "column_name": "sequence_number",
            "check_type": "statistical_drift",
            "severity": "MEDIUM",
        },
    ]
    downstream = _downstream_from_lineage(lineage, "week5-event-sourcing-events")
    return {
        "kind": "DataContract",
        "apiVersion": "v3.0.0",
        "id": contract_id,
        "info": {
            "title": "Week 5 Event Sourcing — Event Records",
            "version": "1.0.0",
            "owner": "week5-team",
            "description": "Append-only event log with schema-versioned payloads.",
        },
        "servers": {"local": {"type": "local", "path": "outputs/week5/events.jsonl", "format": "jsonl"}},
        "terms": {"usage": "Internal platform events.", "limitations": "Monotonic sequence per aggregate."},
        "failure_modes": {
            "ordering": [
                "recorded_at < occurred_at violates causality and breaks replay.",
                "sequence_number gaps/duplicates per aggregate_id corrupt event sourcing.",
            ],
            "payload": [
                "payload not matching registered JSON Schema for event_type breaks consumers.",
                "Unregistered event_type bypasses payload validation.",
            ],
            "metadata": [
                "Missing correlation_id prevents distributed trace stitching.",
            ],
        },
        "schema": {
            "event_id": {"type": "string", "format": "uuid", "required": True},
            "event_type": {
                "type": "string",
                "pattern": "^[A-Z][a-zA-Z0-9]*$",
                "description": "PascalCase; must exist in event schema registry.",
            },
            "aggregate_id": {"type": "string", "format": "uuid", "required": True},
            "aggregate_type": {"type": "string", "required": True},
            "sequence_number": {"type": "integer", "minimum": 1, "required": True},
            "payload": {"type": "object", "description": "Validated per event_type JSON Schema."},
            "metadata": {
                "type": "object",
                "required": ["correlation_id", "source_service"],
                "properties": {
                    "correlation_id": {"type": "string", "format": "uuid"},
                    "causation_id": {"type": ["string", "null"], "format": "uuid"},
                    "source_service": {"type": "string"},
                },
            },
            "schema_version": {"type": "string", "pattern": r"^\d+\.\d+(\.\d+)?$"},
            "occurred_at": {"type": "string", "format": "date-time"},
            "recorded_at": {"type": "string", "format": "date-time"},
        },
        "quality": {
            "type": "SodaChecks",
            "specification": {
                "checks for events": [
                    "duplicate_count(event_id) = 0",
                    "missing_count(aggregate_id) = 0",
                    "invalid_count(recorded_at < occurred_at) = 0",
                    "schema_version is not null",
                ]
            },
        },
        "lineage": {"upstream": [], "downstream": downstream},
        "profiling": {
            "row_count": len(rows),
            "numeric": {"sequence_number": seq_prof},
            "event_type_distribution": ev_df["event_type"].value_counts().to_dict()
            if not ev_df.empty and "event_type" in ev_df.columns
            else {},
        },
        "enforcer": {"contract_id": contract_id, "machine_checks": machine_checks, "generation_warnings": []},
    }


def write_dbt_week3(out_dir: Path) -> None:
    """dbt schema.yml aligned to week3-document-refinery-extractions (document + fact grain)."""
    dbt = {
        "version": 2,
        "models": [
            {
                "name": "stg_week3_extractions",
                "description": "Document grain from outputs/week3/extractions.jsonl. Maps to contract schema.doc_id, source_hash, token_count, processing_time_ms.",
                "meta": {"contract_id": "week3-document-refinery-extractions"},
                "columns": [
                    {
                        "name": "doc_id",
                        "description": "Primary key UUIDv4 — machine_checks week3.doc_id.uuid",
                        "tests": ["not_null", "unique"],
                    },
                    {
                        "name": "source_hash",
                        "description": "SHA-256 hex — week3.source_hash.sha256",
                        "tests": ["not_null"],
                    },
                    {
                        "name": "processing_time_ms",
                        "description": "Must be positive — week3.processing_time_ms.positive",
                        "tests": ["not_null"],
                    },
                    {
                        "name": "extraction_model",
                        "description": "Must match ^(claude|gpt)- — week3.extraction_model.pattern",
                        "tests": ["not_null"],
                    },
                ],
            },
            {
                "name": "stg_week3_extraction_facts",
                "description": "Exploded extracted_facts[]; confidence 0..1 and fact_id UUID — range + uuid checks.",
                "meta": {"contract_id": "week3-document-refinery-extractions"},
                "columns": [
                    {
                        "name": "doc_id",
                        "tests": [
                            "not_null",
                            {
                                "relationships": {
                                    "to": "ref('stg_week3_extractions')",
                                    "field": "doc_id",
                                }
                            },
                        ],
                    },
                    {
                        "name": "fact_id",
                        "description": "week3.extracted_facts.fact_id.uuid",
                        "tests": ["not_null", "unique"],
                    },
                    {
                        "name": "confidence",
                        "description": "Probability scale 0.0-1.0 — week3.extracted_facts.confidence.range",
                        "tests": ["not_null"],
                    },
                ],
            },
            {
                "name": "stg_week3_entities",
                "description": "entities[] grain — enum type constraint.",
                "meta": {"contract_id": "week3-document-refinery-extractions"},
                "columns": [
                    {
                        "name": "doc_id",
                        "tests": ["not_null"],
                    },
                    {
                        "name": "entity_type",
                        "description": "week3.entities.type.enum",
                        "tests": [
                            "not_null",
                            {
                                "accepted_values": {
                                    "values": ["PERSON", "ORG", "LOCATION", "DATE", "AMOUNT", "OTHER"],
                                    "quote": True,
                                }
                            },
                        ],
                    },
                ],
            },
        ],
    }
    (out_dir / "week3_extractions_dbt.yml").write_text(yaml.safe_dump(dbt, sort_keys=False), encoding="utf-8")


def write_dbt_week5(out_dir: Path) -> None:
    """dbt schema.yml aligned to week5-event-sourcing-events."""
    dbt = {
        "version": 2,
        "models": [
            {
                "name": "stg_week5_events",
                "description": "Event log grain; monotonic sequence per aggregate, JSON Schema payload, temporal ordering.",
                "meta": {"contract_id": "week5-event-sourcing-events"},
                "columns": [
                    {
                        "name": "event_id",
                        "description": "week5 uniqueness",
                        "tests": ["not_null", "unique"],
                    },
                    {
                        "name": "aggregate_id",
                        "description": "Partition for sequence_number — week5.sequence.monotonic",
                        "tests": ["not_null"],
                    },
                    {
                        "name": "sequence_number",
                        "tests": ["not_null"],
                    },
                    {
                        "name": "event_type",
                        "description": "PascalCase registered type — week5.event_type.pascalcase",
                        "tests": [
                            "not_null",
                            {
                                "accepted_values": {
                                    "values": ["DocumentProcessed"],
                                    "quote": True,
                                }
                            },
                        ],
                    },
                    {
                        "name": "aggregate_type",
                        "tests": ["not_null"],
                    },
                    {
                        "name": "occurred_at",
                        "tests": ["not_null"],
                    },
                    {
                        "name": "recorded_at",
                        "description": "Must be >= occurred_at (assert in singular test) — week5.recorded_after_occurred",
                        "tests": ["not_null"],
                    },
                    {
                        "name": "correlation_id",
                        "description": "metadata.correlation_id — week5.metadata.correlation.uuid",
                        "tests": ["not_null"],
                    },
                    {
                        "name": "schema_version",
                        "tests": ["not_null"],
                    },
                ],
            }
        ],
    }
    (out_dir / "week5_events_dbt.yml").write_text(yaml.safe_dump(dbt, sort_keys=False), encoding="utf-8")


def write_snapshot(contract_id: str, inferred_schema: dict[str, Any]) -> Path:
    snap_dir = ROOT / "schema_snapshots" / contract_id
    snap_dir.mkdir(parents=True, exist_ok=True)
    ts = _timestamp_slug()
    path = snap_dir / f"{ts}.yaml"
    path.write_text(yaml.safe_dump(inferred_schema, sort_keys=False), encoding="utf-8")
    return path


def infer_schema_summary_week3(rows: list[dict]) -> dict[str, Any]:
    return {
        "doc_id": "uuid",
        "source_path": "string",
        "extracted_facts": [{"confidence": "float", "fact_id": "uuid"}],
        "entities": [{"entity_id": "uuid", "type": "enum"}],
        "extraction_model": "string",
        "token_count": {"input": "int", "output": "int"},
    }


def infer_schema_summary_week5(rows: list[dict]) -> dict[str, Any]:
    return {
        "event_type": "PascalCase string",
        "aggregate_id": "uuid",
        "sequence_number": "int",
        "payload": "object",
        "metadata.correlation_id": "uuid",
        "schema_version": "semver string",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="ContractGenerator")
    ap.add_argument("--source", help="Path to JSONL (e.g. outputs/week3/extractions.jsonl)")
    ap.add_argument("--output", default="generated_contracts", help="Output directory for YAML")
    ap.add_argument("--all", action="store_true", help="Generate week3 + week5 + auxiliary contracts")
    args = ap.parse_args()
    out_dir = (ROOT / args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    lineage = latest_lineage_snapshot(ROOT)

    sources: list[tuple[str, Path]] = []
    if args.all:
        sources = [
            ("week3", ROOT / "outputs/week3/extractions.jsonl"),
            ("week5", ROOT / "outputs/week5/events.jsonl"),
        ]
    elif args.source:
        sources = [("auto", Path(args.source).resolve())]
    else:
        sources = [("week3", (ROOT / "outputs/week3/extractions.jsonl").resolve())]

    for label, src in sources:
        if not src.exists():
            print("Skip missing:", src)
            continue
        rel = str(src).lower()
        is_week3 = label == "week3" or "week3" in rel or "extractions.jsonl" in rel
        is_week5 = label == "week5" or "week5" in rel or ("events.jsonl" in rel and "week3" not in rel)
        if is_week3 and not is_week5:
            doc = build_week3_contract(src, lineage)
            name = "week3_extractions.yaml"
            write_dbt_week3(out_dir)
            rows = load_jsonl(src)
            write_snapshot(
                doc["id"], {"inferred": infer_schema_summary_week3(rows), "profiling": doc.get("profiling")}
            )
        elif is_week5:
            doc = build_week5_contract(src, lineage)
            name = "week5_events.yaml"
            write_dbt_week5(out_dir)
            rows = load_jsonl(src)
            write_snapshot(doc["id"], {"inferred": infer_schema_summary_week5(rows)})
        else:
            print("Unknown source type, skipping:", src)
            continue
        (out_dir / name).write_text(yaml.safe_dump(doc, sort_keys=False, default_flow_style=False), encoding="utf-8")
        print("Wrote", out_dir / name)

        if is_week3 and not is_week5:
            npconf = (doc.get("profiling") or {}).get("numeric", {}).get("extracted_facts.confidence") or {}
            if npconf.get("count"):
                merge_generator_profile_into_baselines(
                    doc["id"],
                    "week3.fact_confidence.drift",
                    float(npconf["mean"]),
                    float(npconf.get("std") or 1e-9),
                    int(npconf["count"]),
                )
        elif is_week5:
            npseq = (doc.get("profiling") or {}).get("numeric", {}).get("sequence_number") or {}
            if npseq.get("count"):
                merge_generator_profile_into_baselines(
                    doc["id"],
                    "week5.event_numeric.drift",
                    float(npseq["mean"]),
                    float(npseq.get("std") or 1e-9),
                    int(npseq["count"]),
                )

    # Optional: emit week1, week4, langsmith minimal contracts when --all
    if args.all:
        for fname, stub_id, title in [
            ("week1_intent_records.yaml", "week1-intent-records", "Week 1 Intent Records"),
            ("week4_lineage.yaml", "week4-lineage-snapshots", "Week 4 Lineage"),
            ("langsmith_traces.yaml", "langsmith-traces", "LangSmith Traces"),
        ]:
            stub = {
                "kind": "DataContract",
                "apiVersion": "v3.0.0",
                "id": stub_id,
                "info": {"title": title, "version": "1.0.0"},
                "enforcer": {"contract_id": stub_id, "machine_checks": []},
            }
            (out_dir / fname).write_text(yaml.safe_dump(stub, sort_keys=False), encoding="utf-8")
            print("Wrote stub", out_dir / fname)

    print("Done. Output dir:", out_dir)


if __name__ == "__main__":
    main()
