from __future__ import annotations
import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

def normalise_path(value: Any) -> str:
    return str(value or "").replace("\\", "/").strip().strip("/").casefold()

def path_matches(a: Any, b: Any) -> bool:
    a_s, b_s = normalise_path(a), normalise_path(b)
    return bool(a_s and b_s) and (a_s == b_s or a_s.endswith("/" + b_s))

def extract_payload(hit: Any) -> Mapping[str, Any]:
    if isinstance(hit, Mapping): payload = hit.get("payload") or hit
    else: payload = getattr(hit, "payload", None) or {}
    return payload if isinstance(payload, Mapping) else {}

def matches(hit: Any, case: Mapping[str, Any]) -> bool:
    payload = extract_payload(hit)
    ids = {str(value) for value in case.get("relevant_node_ids", [])}
    if str(payload.get("node_id", "")) in ids: return True
    actual = payload.get("source")
    if isinstance(actual, (list, tuple)): actual_sources = actual
    else: actual_sources = [actual]
    return any(path_matches(actual, expected) for actual in actual_sources for expected in case.get("relevant_sources", []))

def matched_cnt(hits: Sequence[Any], case: Mapping[str, Any]) -> int:
    ids = {str(value) for value in case.get("relevant_node_ids", [])}
    srcs = list(case.get("relevant_sources", []))
    matched_ids: set[str] = set()
    matched_src: set[int] = set()
    for hit in hits:
        payload = extract_payload(hit)
        node_id = str(payload.get("node_id", ""))
        if node_id in ids: matched_ids.add(node_id)
        sources = payload.get("source")
        if not isinstance(sources, (list, tuple)): sources = [sources]
        for index, expected in enumerate(srcs):
            if any(path_matches(source, expected) for source in sources): matched_src.add(index)
    return len(matched_ids) + len(matched_src)


def good_cnt(case: Mapping[str, Any]) -> int:
    return len({str(value) for value in case.get("relevant_node_ids", [])}) + len({normalise_path(value) for value in case.get("relevant_sources", []) if normalise_path(value)})


def dcg(x: Iterable[int]) -> float:
    """Compute discount cumulative gain for a ranked relevance of sequence"""
    return sum(val / math.log2(rank + 1) for rank, val in enumerate(x, start=1))


def percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values: return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]

def score_retrieval_case(case: Mapping[str, Any], hits: Sequence[Any], *, k: int) -> dict[str, Any]:
    """Compute standard ranked retrieval metrics for one query."""
    if k <= 0: raise ValueError("k must be positive")
    ranked = list(hits[:k])
    relevances = [int(matches(hit, case)) for hit in ranked]
    gold_count = good_cnt(case)
    first_relevant_rank = next((index for index, relevant in enumerate(relevances, start=1) if relevant), None)
    ideal = [1] * min(gold_count, k)
    dcg = dcg(relevances)
    idcg = dcg(ideal)
    return {"recall_at_k": matched_cnt(ranked, case) / gold_count if gold_count else None,"precision_at_k": sum(relevances) / k,"reciprocal_rank": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,"ndcg_at_k": dcg / idcg if idcg else None,"hit_rate_at_k": float(any(relevances)),"returned": len(ranked),"gold_count": gold_count}

def _mean(values: Sequence[float | None]) -> float | None:
    included = [value for value in values if value is not None]
    return statistics.fmean(included) if included else None

def overlap(answer: str, context: str) -> float | None:
    """Lexical overlap backup"""
    stop_words = {"about", "after", "again", "against", "also", "and", "are", "because","been", "before", "being", "between", "but", "can", "could", "does","each", "for", "from", "had", "has", "have", "into", "its", "more","most", "not", "our", "out", "over", "same", "some", "such", "than","that", "the", "their", "then", "there", "these", "they", "this", "those","through", "under", "use", "was", "were", "what", "when", "where", "which","who", "will", "with", "would", "your"}
    tokenize = lambda value: {token for token in re.findall(r"[a-z0-9]+", value.casefold()) if len(token) > 2 and token not in stop_words}
    ans_toks = tokenize(answer)
    ctx_toks = tokenize(context)
    if not ans_toks or not ctx_toks: return None
    return len(ans_toks & ctx_toks) / len(ans_toks)

def avg_key_dict(rows: Sequence[Mapping[str, Any]], key: str) -> float | None: return _mean([row.get(key) for row in rows])


def validate_jsonl(row: Any, line: int) -> dict[str, Any]:
    if not isinstance(row, dict): raise ValueError(f"dataset line {line} must be a JSON object")
    if not isinstance(row.get("id"), str) or not row["id"].strip(): raise ValueError(f"dataset line {line}: id must be a non-empty string")
    if not isinstance(row.get("query"), str) or not row["query"].strip(): raise ValueError(f"dataset line {line}: query must be a non-empty string")
    for key in ("relevant_sources", "relevant_node_ids", "answer_contains", "answer_must_not_contain"):
        if key in row and (not isinstance(row[key], list) or any(not isinstance(item, str) or not item for item in row[key])): raise ValueError(f"dataset line {line}: {key} must be a list of non-empty strings")
    if "should_abstain" in row and not isinstance(row["should_abstain"], bool): raise ValueError(f"dataset line {line}: should_abstain must be boolean")
    if not row.get("relevant_sources") and not row.get("relevant_node_ids") and row.get("should_abstain") is not True: raise ValueError(f"dataset line {line}: provide relevant_sources or relevant_node_ids unless should_abstain is true")
    if "reference_answer" in row and (not isinstance(row["reference_answer"], str) or not row["reference_answer"].strip()): raise ValueError(f"dataset line {line}: reference_answer must be a non-empty string")
    if "code_language" in row and (not isinstance(row["code_language"], str) or not row["code_language"].strip()): raise ValueError(f"dataset line {line}: code_language must be a non-empty string")
    if "require_code_block" in row and not isinstance(row["require_code_block"], bool): raise ValueError(f"dataset line {line}: require_code_block must be boolean")
    if "require_citations" in row and not isinstance(row["require_citations"], bool): raise ValueError(f"dataset line {line}: require_citations must be boolean")
    return row

def load_dataset(path: Path) -> list[dict[str, Any]]:
    cases = []
    seen_ids = set()
    with path.open("r", encoding="utf-8") as dataset_file:
        for ln, raw in enumerate(dataset_file, start=1):
            if not raw.strip() or raw.lstrip().startswith("#"): continue
            try:
                case = validate_jsonl(json.loads(raw), ln)
            except json.JSONDecodeError as error: raise ValueError(f"Line {ln}: invalid JSON: {error}")
            if case["id"] in seen_ids: raise ValueError(f"Line {ln}: duplicate id {case['id']!r}")
            seen_ids.add(case["id"])
            cases.append(case)
    if not cases: raise ValueError("eval dataset has no cases")
    return cases

