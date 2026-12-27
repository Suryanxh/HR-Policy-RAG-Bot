import argparse
import json
import sys
import rag


def run_eval(dataset_path: str, retrieval_only: bool = False, output_path: str | None = None) -> dict:
    with open(dataset_path, "r", encoding="utf-8") as handle:
        cases = json.load(handle)

    results = []
    in_scope_total = 0
    retrieval_hits = 0
    keyword_hits = 0
    refusal_total = 0
    refusal_hits = 0
    latencies = []

    for case in cases:
        history = [tuple(item) for item in case.get("history", [])]
        expected_sources = set(case.get("expected_sources", []))
        expected_keywords = case.get("expected_keywords", [])
        should_refuse = bool(case.get("should_refuse", False))

        if retrieval_only:
            matched = rag.retrieve(case["question"])
            found_sources = {rag.format_source(doc.metadata) for doc, _ in matched}
            refused = len(matched) == 0
            reply = rag.FALLBACK_ANSWER if refused else "(retrieval-only mode)"
            latency_ms = 0.0
            kw_ok = None
        else:
            out = rag.answer_with_details(case["question"], history=history)
            found_sources = set(out["sources"]) if not out["refused"] else {
                c["source"] for c in out["chunks"]
            }
            refused = out["refused"]
            reply = out["reply"]
            latency_ms = out["latency_ms"]
            latencies.append(latency_ms)
            reply_lower = reply.lower()
            kw_ok = all(kw.lower() in reply_lower for kw in expected_keywords) if expected_keywords else None

        ret_ok = None
        if should_refuse:
            refusal_total += 1
            if refused:
                refusal_hits += 1
            passed = refused
        else:
            in_scope_total += 1
            ret_ok = bool(expected_sources.issubset(found_sources))
            if ret_ok:
                retrieval_hits += 1
            if retrieval_only:
                passed = ret_ok
            else:
                if kw_ok:
                    keyword_hits += 1
                passed = (not refused) and ret_ok and bool(kw_ok)

        results.append({
            "id": case["id"],
            "category": case["category"],
            "passed": passed,
            "refused": refused,
            "expected_refuse": should_refuse,
            "retrieval_hit": ret_ok,
            "keyword_hit": kw_ok,
            "found_sources": sorted(found_sources),
            "latency_ms": latency_ms,
            "reply": reply,
        })
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {case['id']} ({case['category']}) -> sources={sorted(found_sources)} refused={refused}")

    summary = {
        "mode": "retrieval_only" if retrieval_only else "end_to_end",
        "total_cases": len(cases),
        "overall_passed": sum(1 for r in results if r["passed"]),
        "retrieval_hit_rate": round(retrieval_hits / in_scope_total, 3) if in_scope_total else None,
        "refusal_accuracy": round(refusal_hits / refusal_total, 3) if refusal_total else None,
        "keyword_accuracy": (
            round(keyword_hits / in_scope_total, 3)
            if (not retrieval_only and in_scope_total)
            else None
        ),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
    }

    print("\n--- Summary ---")
    print(json.dumps(summary, indent=2))

    if output_path:
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump({"summary": summary, "results": results}, handle, indent=2)
        print(f"\nSaved full evaluation report to '{output_path}'.")

    return {"summary": summary, "results": results}


def main():
    parser = argparse.ArgumentParser(description="Evaluate Kestrel Nova HR Policy RAG Bot")
    parser.add_argument("--dataset", default="eval_dataset.json", help="Path to evaluation dataset JSON")
    parser.add_argument("--retrieval-only", action="store_true", help="Run offline retrieval/threshold checks only")
    parser.add_argument("--output", default=None, help="Optional path to save JSON report")
    args = parser.parse_args()

    try:
        report = run_eval(args.dataset, retrieval_only=args.retrieval_only, output_path=args.output)
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        sys.exit(1)

    if report["summary"]["overall_passed"] < report["summary"]["total_cases"]:
        sys.exit(0)


if __name__ == "__main__":
    main()
