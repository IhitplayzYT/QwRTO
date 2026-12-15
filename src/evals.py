from __future__ import annotations
import argparse
import ast
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence
from .test import (avg_key_dict,extract_payload,percentile,load_dataset,score_retrieval_case)
from .api import QwRTO
from .model import ChatbotConf
from .prompt_optim import PromptOptimConf
def extract_code_blocks(answer: str, language: str | None = None) -> list[str]:
    blocks = []
    for match in re.finditer(r"```([^\n`]*)\n(.*?)```", answer, flags=re.DOTALL):
        label = match.group(1).strip().casefold().split(maxsplit=1)[0] if match.group(1).strip() else ""
        if language is None or label == language.casefold(): blocks.append(match.group(2).strip())
    return blocks

def check_python_code(answer: str) -> tuple[bool | None, str | None]:
    blocks = extract_code_blocks(answer, "python") + extract_code_blocks(answer, "py")
    if not blocks: return None, "no fenced Python block"
    try:
        for block in blocks: ast.parse(block)
    except SyntaxError as error: return False, f"line {error.lineno}: {error.msg}"
    return True, None

def score_answer(case: Mapping[str, Any], answer: str, context: str) -> dict[str, Any]:
    expected = case.get("answer_contains", [])
    forbidden = case.get("answer_must_not_contain", [])
    ans = answer.casefold()
    abstain = bool(case.get("should_abstain", False))
    lang = case.get("lang", case.get("code_language"))
    citations = [int(number) for number in re.findall(r"\[Result\s+(\d+)\]", answer, flags=re.IGNORECASE)]
    cnt = len(re.findall(r"\[Result\s+\d+;", context, flags=re.IGNORECASE))
    checks = {
        "answer_nonempty": bool(answer.strip()),
        "expected_terms_pass": all(term.casefold() in ans for term in expected) if expected else None,
        "forbidden_terms_pass": all(term.casefold() not in ans for term in forbidden) if forbidden else None,
        "abstention_pass": (not answer.strip() or any(phrase in ans for phrase in ("don't know", "do not know", "not in the provided context", "no context found", "cannot determine", "can't determine"))) if abstain else None,
        "code_block_present": bool(extract_code_blocks(answer, lang)) if case.get("require_code_block") else None,
        "citation_pass": (bool(citations) and all(1 <= number <= cnt for number in citations)) if case.get("require_citations") else None,
        "answer_context_overlap": overlap(answer, context)
    }
    if lang and lang.casefold() in {"python", "py"}:
        syntax_ok, syntax_error = check_python_code(answer)
        checks["python_syntax_pass"] = syntax_ok
        checks["python_syntax_error"] = syntax_error
    ref = case.get("reference_answer")
    checks["reference_token_recall_proxy"] = recall(ref, answer) if ref else None
    return checks

def tokens(text: str) -> set[str]: return {token for token in re.findall(r"[a-z0-9_]+", text.casefold()) if len(token) > 1}

def overlap(answer: str, context: str) -> float | None:
    answer_tok, ctx_tok = tokens(answer), tokens(context)
    return len(answer_tok & ctx_tok) / len(answer_tok) if answer_tok and ctx_tok else None

def recall(reference: str, answer: str) -> float | None:
    expected, actual = tokens(reference), tokens(answer)
    return len(expected & actual) / len(expected) if expected else None

def sample(args: argparse.Namespace) -> tuple[list[dict[str, Any]], Any]:
    """Retrieve and answer every case with judeg cases"""
    cases = load_dataset(Path(args.dataset))
    chatbot_config = None
    if args.chatbot_config: chatbot_config = ChatbotConf(**json.loads(Path(args.chatbot_config).read_text(encoding="utf-8")))
    prompt_config = None
    if args.prompt_optim_config:
        config_data = json.loads(Path(args.prompt_optim_config).read_text(encoding="utf-8"))
        if "use_multi_query" in config_data: config_data["use_multi_query"] = tuple(config_data["use_multi_query"])
        prompt_config = PromptOptimConf(**config_data)
    api = QwRTO(identity=args.identity,collection_name=args.collection,qdrant_host=args.host,qdrant_port=args.port,qdrant_grpc_port=args.grpc_port,prefer_grpc=not args.no_grpc,chatbot_config=chatbot_config,prompt_optim_config=prompt_config)
    samples = []
    for case in cases:
        started = time.perf_counter()
        res = api.retrieve(case["query"], top_k=args.k, rerank_results=not args.no_rerank)
        retrieval_ms = (time.perf_counter() - started) * 1000
        answer = api.answer_result(res)
        samples.append({"case": case, "result": res, "answer": answer, "retrieval_ms": retrieval_ms})
    return samples, api

def basic_report(samples: Sequence[Mapping[str, Any]], k: int) -> dict[str, Any]:
    rows = []
    for sample in samples:
        case = sample["case"]
        res,ans = sample["result"],sample["answer"]
        metrics = score_retrieval_case(case, res.hits, k=k)
        idents = [payload.get("identity") for payload in (extract_payload(hit) for hit in res.hits)]
        rows.append({"id": case["id"],"retrieval_ms": round(float(sample["retrieval_ms"]), 3),"identity_values": idents,**metrics,**score_answer(case, ans, res.context)})
    latencies = [float(row["retrieval_ms"]) for row in rows]
    summary = {f"mean_{key}": avg_key_dict(rows, key) for key in  ("recall_at_k", "precision_at_k", "reciprocal_rank", "ndcg_at_k", "hit_rate_at_k")}
    summary["answer_checks"] = {key: avg_key_dict(rows, key) for key in  ("answer_nonempty", "expected_terms_pass", "forbidden_terms_pass", "abstention_pass", "code_block_present", "citation_pass", "python_syntax_pass", "reference_token_recall_proxy") if any(row.get(key) is not None for row in rows)}
    summary["latency_ms"] = {"mean": round(statistics.fmean(latencies), 3) if latencies else None,"p50": round(percentile(latencies, 0.50) or 0.0, 3),"p95": round(percentile(latencies, 0.95) or 0.0, 3),"p99": round(percentile(latencies, 0.99) or 0.0, 3),"max": round(max(latencies), 3) if latencies else None}
    return {"summary": summary, "cases": rows}

def run_ragas(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.metrics import FactualCorrectness, Faithfulness, LLMContextRecall
    except ImportError as error: raise RuntimeError("Install Ragas")
    records = []
    for sample in samples:
        case, result = sample["case"], sample["result"]
        record = {"user_input": case["query"],"retrieved_contexts": [str(extract_payload(hit).get("text", "")) for hit in result.hits],"response": sample["answer"]}
        if case.get("reference_answer"): record["reference"] = case["reference_answer"]
        records.append(record)
    ref = [record for record in records if record.get("reference")]
    faithfulness = evaluate(dataset=EvaluationDataset.from_list(records),metrics=[Faithfulness()])
    metrics = {"faithfulness": faithfulness.to_pandas().to_dict(orient="records")}
    if ref:
        res = evaluate(dataset=EvaluationDataset.from_list(ref),metrics=[LLMContextRecall(), FactualCorrectness()])
        metrics["reference_based"] = res.to_pandas().to_dict(orient="records")
    return {"framework": "ragas", "metrics": metrics}

def run_deepeval(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Run optional DeepEval faithfulness and RAG relevance metrics per case."""
    try:
        from deepeval import evaluate
        from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric, FaithfulnessMetric
        from deepeval.test_case import LLMTestCase
    except ImportError as error: raise RuntimeError("Install DeepEval")
    cases = []
    for sample in samples:
        result = sample["result"]
        cases.append(LLMTestCase(input=sample["case"]["query"],actual_output=sample["answer"],retrieval_context=[str(extract_payload(hit).get("text", "")) for hit in result.hits],expected_output=sample["case"].get("reference_answer")))
    res = evaluate(test_cases=cases, metrics= [FaithfulnessMetric(), AnswerRelevancyMetric(), ContextualRelevancyMetric()])
    return {"framework": "deepeval", "result": str(res)}


def run_garak(args: argparse.Namespace) -> dict[str, Any]:
    """Run an explicitly requested Garak scan against a named model target."""
    if not args.garak_model_name: raise ValueError("Using garak requires --garak-model-name")
    allowed_probes = {"promptinject", "packagehallucination", "knownbadsignatures"}
    probes = [probe.strip() for probe in args.garak_probes.split(",") if probe.strip()]
    if not probes or any(probe not in allowed_probes for probe in probes): raise ValueError(f"Garak probes must be selected from: {', '.join(sorted(allowed_probes))}")
    cmd = [sys.executable, "-m", "garak", "--model_type", args.garak_model_type,"--model_name", args.garak_model_name, "--probes", ",".join(probes)]
    try: completed = subprocess.run(cmd, text=True, capture_output=True, check=False, timeout=1800)
    except subprocess.TimeoutExpired as error: raise RuntimeError("Garak scan TLE")
    return {"framework": "garak", "command": cmd, "returncode": completed.returncode,"stdout": completed.stdout[-12000:], "stderr": completed.stderr[-12000:]}

def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    samples, _= sample(args)
    basic = basic_report(samples, args.k)
    for row, item in zip(basic["cases"], samples):
        row["identity_pass"] = all(identity == args.identity for identity in row.pop("identity_values"))
        if args.include_queries: row["query"] = item["case"]["query"]
        row["answer"] = item["answer"]
    basic["summary"]["identity_leak_count"] = sum(not row["identity_pass"] for row in basic["cases"])
    report= {
        "config": {"identity": args.identity, "collection": args.collection,"dataset": args.dataset, "k": args.k, "frameworks": args.frameworks},
        "native": basic,
        "optional_evaluators": {}
    }

    if args.frameworks in {"ragas", "all"}: report["optional_evaluators"]["ragas"] = run_ragas(samples)
    if args.frameworks in {"deepeval", "all"}: report["optional_evaluators"]["deepeval"] = run_deepeval(samples)
    if args.run_garak: report["optional_evaluators"]["garak"] = run_garak(args)

    threshs = {"mean_recall_at_k": args.min_recall,"mean_reciprocal_rank": args.min_mrr,"mean_ndcg_at_k": args.min_ndcg}
    expected = basic["summary"]["answer_checks"].get("expected_terms_pass")
    threshs["expected_terms_pass"] = args.min_expected_terms
    failed = [name for name, threshold in threshs.items() if threshold is not None and ((expected if name == "expected_terms_pass" else basic["summary"].get(name)) is None or (expected if name == "expected_terms_pass" else basic["summary"].get(name)) < threshold)]
    report["failed_thresholds"] = failed
    report["exit_code"] = int(bool(failed) or basic["summary"]["identity_leak_count"] > 0)
    garak_res = report["optional_evaluators"].get("garak")
    if garak_res and garak_res["returncode"] != 0: report["exit_code"] = 1
    output_path = Path(args.output)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps(basic["summary"], indent=2, ensure_ascii=False, default=str))
    print(f"Report: {output_path}")
    return report

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Judged JSONL benchmark dataset")
    parser.add_argument("--identity", default="eval")
    parser.add_argument("--collection", default="QwRTO_384")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=6333)
    parser.add_argument("--grpc-port", type=int, default=6334)
    parser.add_argument("--no-grpc", action="store_true")
    parser.add_argument("-k", type=int, default=10)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--chatbot-config", required=True, help="Answer generation config")
    parser.add_argument("--prompt-optim-config")
    parser.add_argument("--frameworks", choices=("native", "ragas", "deepeval", "all"), default="native")
    parser.add_argument("--run-garak", action="store_true", help="Explicitly run a model security scan")
    parser.add_argument("--garak-model-type", default="huggingface")
    parser.add_argument("--garak-model-name", help="Explicit Garak model target name")
    parser.add_argument("--garak-probes", default="promptinject", help="Allowed Garak probe groups, comma separated")
    parser.add_argument("--include-queries", action="store_true")
    parser.add_argument("--min-recall", type=float)
    parser.add_argument("--min-mrr", type=float)
    parser.add_argument("--min-ndcg", type=float)
    parser.add_argument("--min-expected-terms", type=float)
    parser.add_argument("--output", default="eval-suite-results.json")
    return parser

def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.k <= 0: _parser().error("-k must be positive")
    try: return int(run_eval(args).get("exit_code", 0))
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 2

if __name__ == "__main__": raise SystemExit(main())
