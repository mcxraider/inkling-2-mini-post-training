"""Benchmark scoring and aggregation.

``score_external_eval`` scores an offline vLLM external-eval run (``infra/modal/eval.py``):
SEAT English->Singlish with corpus chrF++ and Global-MMLU with letter accuracy. Every planned
job is scored; rejected or truncated jobs count as an empty translation or a wrong answer.
"""

from collections import Counter, defaultdict
import json
from pathlib import Path

from singlish.eval.multilingual_bench import SCORING_VERSION, ChrfScorer, bootstrap_ci, bootstrap_indices, clean_translation, extract_letter, wilson
from singlish.utils.io import read_jsonl


def final_answer(record):
    if not record:
        return ""
    messages = [m for m in record.get("messages", []) if m.get("role") == "assistant"]
    return (messages[-1].get("content") or "") if messages else ""


def load_run(run_dir):
    run_dir = Path(run_dir)
    jobs = list(read_jsonl(run_dir / "prepared_inputs.jsonl"))
    if not (run_dir / "candidates.jsonl").exists():
        raise FileNotFoundError("candidates.jsonl is missing: the run is not sealed yet.")
    candidates = {row["id"]: row for row in read_jsonl(run_dir / "candidates.jsonl")}
    rejected = {row["id"]: row for row in read_jsonl(run_dir / "rejected.jsonl")} if (run_dir / "rejected.jsonl").exists() else {}
    ids = {job["id"] for job in jobs}
    if set(candidates) & set(rejected) or set(candidates) | set(rejected) != ids:
        raise ValueError("Run outcomes do not cover every planned job exactly once.")
    return jobs, candidates, rejected


def score_seat(jobs, candidates, rejected, *, resamples=1000, seed=42):
    hyps = [clean_translation(final_answer(candidates.get(job["id"]))) for job in jobs]
    refs = [job["verification"]["reference"] for job in jobs]
    scorer = ChrfScorer(lowercase=False)
    stats = scorer.stats(hyps, refs)
    low, high = bootstrap_ci(scorer, stats, bootstrap_indices(len(jobs), resamples, seed)) if resamples else (None, None)
    bins = defaultdict(list)
    for index, job in enumerate(jobs):
        bins[str(job["verification"]["length_bin"])].append(index)
    return {"metric": "chrF++", "n": len(jobs), "chrf": scorer.from_stats(stats), "ci95": [low, high],
            "by_length_bin": {name: {"n": len(rows), "chrf": scorer.from_stats(stats[rows])} for name, rows in sorted(bins.items())},
            "empty_hypotheses": sum(not hyp for hyp in hyps),
            "rejected": dict(Counter(rejected[job["id"]].get("kind") for job in jobs if job["id"] in rejected))}


def accuracy(correct):
    n, k = len(correct), sum(correct)
    low, high = wilson(k, n)
    return {"n": n, "correct": k, "accuracy": k / n if n else None, "ci95": [low, high]}


def score_mmlu(jobs, candidates, rejected):
    strict, lenient, categories = [], [], defaultdict(list)
    unparsed = 0
    for job in jobs:
        strict_letter, lenient_letter = extract_letter(final_answer(candidates.get(job["id"])))
        reference = job["verification"]["reference"]
        unparsed += lenient_letter is None
        strict.append(strict_letter == reference)
        lenient.append(lenient_letter == reference)
        categories[str(job["verification"].get("subject_category"))].append(lenient_letter == reference)
    return {"metric": "accuracy", "strict": accuracy(strict), "lenient": accuracy(lenient), "unparsed": unparsed,
            "lenient_by_subject_category": {name: accuracy(values) for name, values in sorted(categories.items())},
            "rejected": dict(Counter(rejected[job["id"]].get("kind") for job in jobs if job["id"] in rejected))}


def score_external_eval(run_dir, *, resamples=1000, seed=42):
    jobs, candidates, rejected = load_run(run_dir)
    by_dataset = defaultdict(list)
    for job in jobs:
        by_dataset[job["source_dataset"]].append(job)
    scores = {}
    for name, rows in sorted(by_dataset.items()):
        task = rows[0]["task"]
        if task == "translation":
            scores[name] = score_seat(rows, candidates, rejected, resamples=resamples, seed=seed)
        elif task == "mcq":
            scores[name] = score_mmlu(rows, candidates, rejected)
        else:
            raise ValueError(f"Unknown eval task {task!r} for {name}.")
    report_path = Path(run_dir) / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    return {"scoring_version": SCORING_VERSION, "run_dir": str(run_dir), "identity": report.get("identity"), "planned": len(jobs), "accepted": len(candidates),
            "rejected": len(rejected), "scores": scores}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Score a fetched external-eval run (no model calls).")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args()
    summary = score_external_eval(args.run_dir, resamples=args.resamples)
    (args.run_dir / f"scores-{SCORING_VERSION}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: score.get("chrf", score.get("lenient", {}).get("accuracy")) for name, score in summary["scores"].items()}, indent=2))
