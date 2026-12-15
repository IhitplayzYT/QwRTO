from __future__ import annotations
import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from .api import QwRTO
from .model import ChatbotConf
from .prompt_optim import PromptOptimConf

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

def enforce_identity_scope(hits: Iterable[Any], identity: str) -> list[Any]:
    identity = identity.strip()
    if not identity: raise ValueError("identity cannot be empty")
    scoped = []
    for hit in hits:
        payload = getattr(hit, "payload", None)
        if isinstance(hit, Mapping):payload = hit.get("payload") or hit
        if isinstance(payload, Mapping) and payload.get("identity") == identity: scoped.append(hit)
    return scoped

def run_evals(args: argparse.Namespace) -> dict[str, Any]:
    cases = load_dataset(Path(args.dataset))
    chatbot_config = None
    if args.chatbot_config:
        cfg = json.loads(Path(args.chatbot_config).read_text(encoding="utf-8"))
        chatbot_config = ChatbotConf(**cfg)
    prompt_config = None
    if args.prompt_optim_config:
        cfg = json.loads(Path(args.prompt_optim_config).read_text(encoding="utf-8"))
        if "use_multi_query" in cfg: cfg["use_multi_query"] = tuple(cfg["use_multi_query"])
        prompt_config = PromptOptimConf(**cfg)
    api = QwRTO(identity=args.identity,collection_name=args.collection,qdrant_host=args.host,qdrant_port=args.port,qdrant_grpc_port=args.grpc_port,prefer_grpc=not args.no_grpc,chatbot_config=chatbot_config,prompt_optim_config=prompt_config)
    rows,latencies,identity_checks = [],[],[]
    abstention_rows = []
    for case in cases:
        started = time.perf_counter()
        res = api.retrieve(case["query"], top_k=args.k, rerank_results=not args.no_rerank)
        latency = (time.perf_counter() - started) * 1000
        latencies.append(latency)
        metric = score_retrieval_case(case, res.hits, k=args.k)
        payloads = [extract_payload(hit) for hit in res.hits]
        idents = all(payload.get("identity") == args.identity for payload in payloads)
        identity_checks.append(idents)
        row = {"id": case["id"],"latency_ms": round(latency, 3),"identity_isolation_pass": idents,**metric}
        if args.include_queries: row["query"] = case["query"]
        if "should_abstain" in case:
            is_empty = not res.hits
            abstention_rows.append((case["should_abstain"], is_empty))
            row["should_abstain"] = case["should_abstain"]
            row["retrieval_empty"] = is_empty
            row["abstention_proxy_pass"] = is_empty == case["should_abstain"]
        if args.evaluate_answers:
            ans = api.answer_result(res)
            expected_terms = case.get("answer_contains", [])
            answer_lower = ans.casefold()
            row["answer_nonempty_pass"] = bool(ans.strip())
            row["empty_context_abstention_pass"] = ("no context found" in answer_lower if not res.hits else None)
            row["answer_expected_terms_pass"] = (all(term.casefold() in answer_lower for term in expected_terms) if expected_terms else None )
            row["answer_context_token_overlap_proxy"] = overlap(ans, res.context)
        rows.append(row)
    summaries: dict[str, Any] = {
    "query_count": len(rows),
    f"recall_at_{args.k}": avg_key_dict(rows, "recall_at_k"),
    f"precision_at_{args.k}": avg_key_dict(rows, "precision_at_k"),
    "mrr": avg_key_dict(rows, "reciprocal_rank"),
    f"ndcg_at_{args.k}": avg_key_dict(rows, "ndcg_at_k"),
    f"hit_rate_at_{args.k}": avg_key_dict(rows, "hit_rate_at_k"),
    "latency_ms": {"mean": round(statistics.fmean(latencies), 3),
    "p50": round(percentile(latencies, 0.50) or 0.0, 3),
    "p95": round(percentile(latencies, 0.95) or 0.0, 3),
    "p99": round(percentile(latencies, 0.99) or 0.0, 3),
    "max": round(max(latencies), 2)},
    "guardrails": {"identity_isolation_pass_rate": _mean([float(value) for value in identity_checks]),
    "identity_leak_count": len(identity_checks) - sum(identity_checks),
    "abstention_proxy_accuracy": _mean([float(expected == observed) for expected, observed in abstention_rows]) if abstention_rows else None},
    "metric_notes": {
        "precision_at_k": "Relevant returned hits divided by k; missing ranks count as non-relevant.",
        "recall_at_k": "Gold source/node-id coverage among the top-k results.",
        "abstention_proxy_accuracy": "Checks empty retrieval against should_abstain; it is not answerability judgment.",
        "answer_context_token_overlap_proxy": "Lexical overlap only; it does not establish factual support or entailment."
        }
    }
    if args.evaluate_answers: summaries["answer_checks"] = {"nonempty_rate": avg_key_dict(rows, "answer_nonempty_pass"),"empty_context_abstention_rate": avg_key_dict(rows, "empty_context_abstention_pass"),"expected_terms_pass_rate": avg_key_dict(rows, "answer_expected_terms_pass"),"mean_context_token_overlap_proxy": avg_key_dict(rows, "answer_context_token_overlap_proxy")}
    dataset_path = Path(args.dataset)
    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    report = {
        "configuration": {"identity": args.identity,"collection": args.collection,"k": args.k,"reranking": not args.no_rerank,"answer_evaluation": args.evaluate_answers,"queries_in_report": args.include_queries,"dataset": str(dataset_path),"dataset_sha256": dataset_hash},
        "summary": summaries,
        "queries": rows
    }
    thresholds = {f"recall_at_{args.k}": args.min_recall,"mrr": args.min_mrr,f"ndcg_at_{args.k}": args.min_ndcg}
    failed = [name for name, threshold in thresholds.items() if threshold is not None and (summaries.get(name) is None or summaries[name] < threshold)]
    report["exit_code"] = 1 if failed else 0
    report["failed_thresholds"] = failed
    if summaries["guardrails"]["identity_leak_count"]: report["exit_code"] = 1
    output = Path(args.output)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summaries, indent=2, ensure_ascii=False))
    print(f"Full report: {output}")
    if failed: print(f"Eval that failed thresh: {', '.join(failed)}")
    return report

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run QwRTO unit tests or retrieval evaluation.")
    parser.add_argument("--dataset", help="JSONL benchmark set")
    parser.add_argument("--identity", default="eval", help="Identity used to scope retrieval.")
    parser.add_argument("--collection", default="QwRTO_384")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=6333)
    parser.add_argument("--grpc-port", type=int, default=6334)
    parser.add_argument("--no-grpc", action="store_true")
    parser.add_argument("-k", type=int, default=10)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--evaluate-answers", action="store_true")
    parser.add_argument("--include-queries", action="store_true", help="Store raw query text in the report.")
    parser.add_argument("--chatbot-config", help="JSON ChatbotConf; required with --evaluate-answers.")
    parser.add_argument("--prompt-optim-config", help="JSON PromptOptimConf.")
    parser.add_argument("--output", default="eval-results.json")
    parser.add_argument("--min-recall", type=float)
    parser.add_argument("--min-mrr", type=float)
    parser.add_argument("--min-ndcg", type=float)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.k <= 0: _parser().error("-k must be positive")
    if args.dataset:
        if args.evaluate_answers and not args.chatbot_config: _parser().error("--evaluate-answers requires --chatbot-config")
        try: report = run_evals(args)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            print(f"Evaluation failed: {error}", file=sys.stderr)
            return 2
        print(report)
        return int(report.get("exit_code", 0))

if __name__ == "__main__": main()
