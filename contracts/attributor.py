#!/usr/bin/env python3
"""ViolationAttributor: lineage BFS + git + registry → blame chain, blast radius, contamination_depth."""
from __future__ import annotations

import argparse
import json
import subprocess
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
from contracts._common import latest_lineage_snapshot, load_jsonl, utc_now_iso
from contracts.registry import find_by_check_id


def find_git_binary() -> str:
    for candidate in ("/usr/bin/git", "git"):
        try:
            subprocess.run([candidate, "--version"], capture_output=True, check=True)
            return candidate
        except Exception:
            continue
    return "git"


GIT = find_git_binary()


def bfs_upstream_producers(
    lineage: dict[str, Any], start_node: str, max_hops: int = 8
) -> list[tuple[str, int]]:
    nodes = {n["node_id"]: n for n in lineage.get("nodes", [])}
    rev: dict[str, list[str]] = {}
    for e in lineage.get("edges", []):
        t, s = e.get("target"), e.get("source")
        rev.setdefault(t, []).append(s)
    seen = {start_node}
    q: deque[tuple[str, int]] = deque([(start_node, 0)])
    out: list[tuple[str, int]] = []
    while q:
        cur, d = q.popleft()
        if d > 0 and cur in nodes:
            out.append((cur, d))
        if d >= max_hops:
            continue
        for up in rev.get(cur, []):
            if up not in seen:
                seen.add(up)
                q.append((up, d + 1))
    out.sort(key=lambda x: x[1])
    return out


def bfs_downstream_consumers(lineage: dict[str, Any], start_node: str, max_hops: int = 8) -> list[tuple[str, int]]:
    """Forward edges: producer → consumers (for blast radius)."""
    nodes = {n["node_id"]: n for n in lineage.get("nodes", [])}
    fwd: dict[str, list[dict[str, Any]]] = {}
    for e in lineage.get("edges", []):
        s = e.get("source")
        if s:
            fwd.setdefault(s, []).append(e)
    seen: set[str] = set()
    q: deque[tuple[str, int]] = deque([(start_node, 0)])
    seen.add(start_node)
    out: list[tuple[str, int]] = []
    while q:
        cur, d = q.popleft()
        for e in fwd.get(cur, []):
            tgt = e.get("target")
            if not tgt or tgt in seen:
                continue
            seen.add(tgt)
            nd = d + 1
            if nd <= max_hops:
                q.append((tgt, nd))
                out.append((tgt, nd))
    return out


def file_from_node(node_id: str) -> str | None:
    if node_id.startswith("file::"):
        return node_id.split("file::", 1)[1]
    return None


def git_log_file(repo: Path, rel_file: str, since_days: int = 14) -> list[dict[str, Any]]:
    try:
        out = subprocess.run(
            [
                GIT,
                "-C",
                str(repo),
                "log",
                f"--since={since_days} days ago",
                "--follow",
                "--format=%H|%an|%ae|%aI|%s",
                "--",
                rel_file,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        lines = [ln for ln in (out.stdout or "").strip().splitlines() if ln]
        res = []
        for ln in lines:
            parts = ln.split("|", 4)
            if len(parts) >= 5:
                res.append(
                    {
                        "commit_hash": parts[0],
                        "author": parts[2],
                        "commit_timestamp": parts[3].strip(),
                        "commit_message": parts[4],
                    }
                )
        return res
    except Exception:
        return []


def blame_confidence(repo: Path, rel_file: str) -> dict[str, Any] | None:
    try:
        out = subprocess.run(
            [GIT, "-C", str(repo), "blame", "-L", "1,20", "--porcelain", rel_file],
            capture_output=True,
            text=True,
            check=False,
        )
        cur_hash = None
        for ln in (out.stdout or "").splitlines():
            if len(ln) >= 40 and all(c in "0123456789abcdef" for c in ln[:40]):
                cur_hash = ln[:40]
                break
        if not cur_hash:
            return None
        return {"commit_hash": cur_hash}
    except Exception:
        return None


def _days_since_commit(ts_str: str) -> float:
    try:
        ts = ts_str.replace("Z", "+00:00")
        if ts.endswith("+00:00") or "-" in ts[10:]:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        else:
            dt = datetime.fromisoformat(ts[:19])
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = datetime.now(timezone.utc) - dt
        return max(0.0, delta.total_seconds() / 86400.0)
    except Exception:
        return 1.0


def _confidence_rank_score(days_since: float, lineage_hops: int) -> float:
    base = max(0.0, 1.0 - (days_since * 0.1))
    return max(0.1, round(base - 0.2 * lineage_hops, 2))


def attributor(
    check_id: str,
    validation_report_path: Path | None,
    lineage_path: Path | None,
    failing_element: str = "extracted_facts.confidence",
    estimated_records: int = 0,
) -> dict[str, Any]:
    lineage = latest_lineage_snapshot(ROOT)
    if lineage_path and lineage_path.exists():
        rows = load_jsonl(lineage_path)
        lineage = rows[-1] if rows else lineage

    start = "table::extracted_facts.confidence"
    for n in lineage.get("nodes", []) if lineage else []:
        if failing_element in str(n.get("metadata", {}).get("path", "")):
            start = n["node_id"]
            break

    upstream = bfs_upstream_producers(lineage or {}, start) if lineage else []
    downstream = bfs_downstream_consumers(lineage or {}, start) if lineage else []

    contamination_depth = sum(h for _, h in upstream[:5]) + sum(h for _, h in downstream[:10])

    reg = find_by_check_id(check_id)

    repo = ROOT
    blame_chain: list[dict[str, Any]] = []
    rank = 1
    for node_id, hops in upstream[:5]:
        fp = file_from_node(node_id)
        if not fp:
            continue
        logs = git_log_file(repo, fp)
        bl = blame_confidence(repo, fp)
        commit_hash = (logs[0]["commit_hash"] if logs else None) or (bl or {}).get("commit_hash")
        if not commit_hash:
            commit_hash = "0" * 40
        author = logs[0].get("author", "unknown@local") if logs else "unknown@local"
        ts = logs[0].get("commit_timestamp", utc_now_iso()) if logs else utc_now_iso()
        msg = logs[0].get("commit_message", "initial") if logs else "initial"
        days = _days_since_commit(ts)
        conf = _confidence_rank_score(days, hops)
        blame_chain.append(
            {
                "rank": rank,
                "file_path": fp,
                "commit_hash": commit_hash,
                "author": author,
                "commit_timestamp": ts,
                "commit_message": msg,
                "confidence_score": conf,
                "lineage_hops_upstream": hops,
            }
        )
        rank += 1
        if rank > 5:
            break

    if not blame_chain:
        fp = (reg or {}).get("remediation_file") or "src/week3/extractor.py"
        logs = git_log_file(repo, fp)
        commit_hash = logs[0]["commit_hash"] if logs else subprocess.run(
            [GIT, "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        days = _days_since_commit(logs[0]["commit_timestamp"]) if logs else 1.0
        blame_chain.append(
            {
                "rank": 1,
                "file_path": fp,
                "commit_hash": commit_hash or "0" * 40,
                "author": logs[0].get("author", "dev@local") if logs else "dev@local",
                "commit_timestamp": logs[0].get("commit_timestamp", utc_now_iso()) if logs else utc_now_iso(),
                "commit_message": logs[0].get("commit_message", "seed") if logs else "seed",
                "confidence_score": _confidence_rank_score(days, 0),
                "lineage_hops_upstream": 0,
            }
        )

    affected_nodes = [nid for nid, _ in downstream]
    for nid, _ in upstream:
        if nid not in affected_nodes:
            affected_nodes.append(nid)
    if not affected_nodes:
        affected_nodes = [n["node_id"] for n in (lineage or {}).get("nodes", []) if "cartographer" in n.get("node_id", "")]

    pipelines = list(
        {
            f"pipeline-{nid.split('::')[0].lower()}-{i}"
            for i, (nid, _) in enumerate(downstream[:5])
        }
    )
    if not pipelines:
        pipelines = ["week4-lineage-generation", "week7-validation"]

    violation = {
        "violation_id": str(uuid.uuid4()),
        "check_id": check_id,
        "detected_at": utc_now_iso(),
        "registry_interface_id": (reg or {}).get("id"),
        "blame_chain": blame_chain[:5],
        "blast_radius": {
            "affected_nodes": affected_nodes[:20],
            "affected_pipelines": pipelines,
            "estimated_records": estimated_records,
            "contamination_depth": contamination_depth,
            "registry_breaking_fields": (reg or {}).get("breaking_fields", []),
            "subscriber_id": (reg or {}).get("subscriber_id"),
            "contact": (reg or {}).get("contact"),
            "fields_consumed": (reg or {}).get("fields_consumed", []),
        },
    }
    return violation


def main() -> None:
    ap = argparse.ArgumentParser(description="ViolationAttributor")
    ap.add_argument("--check-id", default="week3.extracted_facts.confidence.range")
    ap.add_argument("--report", help="validation report JSON (optional)")
    ap.add_argument("--lineage", help="lineage jsonl path")
    ap.add_argument("--output", help="Append violation to this jsonl")
    args = ap.parse_args()

    est = 0
    if args.report:
        rep = json.loads(Path(args.report).read_text(encoding="utf-8"))
        for r in rep.get("results", []):
            if r.get("check_id") == args.check_id and r.get("status") == "FAIL":
                est = int(r.get("records_failing", 0))

    viol = attributor(
        args.check_id,
        Path(args.report) if args.report else None,
        Path(args.lineage) if args.lineage else None,
        estimated_records=est,
    )
    out = json.dumps(viol, indent=2)
    log_dir = ROOT / "violation_log"
    log_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output) if args.output else log_dir / "violations.jsonl"
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(viol) + "\n")
    print(out)


if __name__ == "__main__":
    main()
