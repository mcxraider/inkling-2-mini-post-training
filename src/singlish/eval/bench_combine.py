import csv
import json
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace

from singlish.eval import multilingual_bench as mb
from singlish.utils.io import read_jsonl


def baseline_paths(ctx):
    spec = ctx.cfg.get("baseline")
    if not spec:
        return None
    directory = mb.PROJECT_ROOT / ctx.cfg["output_root"] / spec["run_id"]
    return directory, directory / "judge" / spec["judge_id"] / "manifest.json"


def validate_baseline(ctx, settings=None, *, live=False):
    paths = baseline_paths(ctx)
    if paths is None:
        return
    directory, judge_path = paths
    baseline, manifest = mb.load_run(ctx.cfg, directory.name)
    if set(ctx.specs) != set(baseline.specs):
        raise ValueError("Supplement model keys differ from the baseline.")
    for key, spec in ctx.specs.items():
        reference = baseline.specs[key]
        effort = ctx.efforts[("seat", "en2sg", key)]
        original_effort = baseline.efforts[("seat", "en2sg", key)]
        current = mb.config_hash(spec, ctx.cfg["generation"], effort, "", "")
        original = mb.config_hash(reference, baseline.cfg["generation"], original_effort, "", "")
        if current != original:
            raise ValueError(f"{key}: provider identity, generation or reasoning differs from the baseline.")
        if live and spec.backend == "kimi_gateway":
            resolved = mb.gateway_identity()
            if any(resolved[name] != getattr(spec, name) for name in ("model_id", "base_url")):
                raise ValueError(f"{key}: current gateway environment differs from the recorded provider identity.")
    if settings is not None:
        from singlish.eval.sync_judge import grading_contract

        recorded = json.loads(judge_path.read_text(encoding="utf-8"))
        if recorded.get("schema") != mb.GRADE_FORMAT:
            raise ValueError("Baseline judge schema is incompatible.")
        if grading_contract(settings.identity()) != grading_contract(recorded["judge"]):
            raise ValueError("Current judge differs from the baseline grading contract.")


def checked_scores(cfg, run_id):
    ctx, manifest = mb.load_run(cfg, run_id)
    hashes = artifact_hashes(ctx)
    rows = list(mb.latest_rows(ctx.run_dir / "responses.jsonl").values())
    jobs = {job.key: job for job in mb.plan_jobs(ctx)}
    for row in rows:
        job = jobs.get(mb.row_key(row))
        if job is None or row.get("prompt") != job.prompt:
            raise ValueError(f"{run_id}: response is not bound to a frozen sample and configuration.")
    scores = ctx.run_dir / "scores" / mb.SCORING_VERSION
    summary = json.loads((scores / "summary.json").read_text(encoding="utf-8"))
    per_sample = list(read_jsonl(scores / "per_sample.jsonl"))
    judges = mb.current_judgments(ctx.run_dir)
    if not summary.get("judge") or set(summary["judge"]) != set(judges):
        raise ValueError(f"{run_id}: scored current judge results are required.")
    lookup = {(v, s.sample_id): s for (_, v), samples in ctx.samples.items() for s in samples}
    contracts = {}
    from singlish.eval.sync_judge import grading_contract

    for judge_id, judgments in judges.items():
        judge_manifest = json.loads((ctx.run_dir / "judge" / judge_id / "manifest.json").read_text())
        contracts[judge_id] = grading_contract(judge_manifest["judge"])
        for row in judgments.values():
            sample = lookup.get((row["variant"], row["sample_id"]))
            if sample is None or row["source"] != sample.meta["source_text"] or row["reference"] != sample.reference:
                raise ValueError(f"{run_id}: judgment is not bound to the frozen source and reference.")
    args = SimpleNamespace(run_id=run_id, bootstrap=summary.get("bootstrap_resamples", 1000))
    current, current_per_sample = mb.run_score(args, cfg, persist=False)
    current.pop("bootstrap_resamples", None)
    expected = dict(summary)
    expected.pop("bootstrap_resamples", None)
    if mb.canonical_hash(current, 64) != mb.canonical_hash(expected, 64) or current_per_sample != per_sample:
        raise ValueError(f"{run_id}: scores are stale or changed; score this run before combining.")
    if hashes != artifact_hashes(ctx):
        raise ValueError(f"{run_id}: artifacts changed while verifying scores.")
    return ctx, summary, per_sample, contracts, hashes


def artifact_hashes(ctx):
    paths = [ctx.run_dir / name for name in ("manifest.json", "resolved_config.yaml", "responses.jsonl")]
    paths.extend((ctx.run_dir / "judge").rglob("*.json"))
    paths.extend((ctx.run_dir / "judge").rglob("*.jsonl"))
    paths.extend((ctx.run_dir / "scores" / mb.SCORING_VERSION).glob("*.json*"))
    paths.append(mb.PROJECT_ROOT / ctx.data_manifests["external_eval"]["path"] / "manifest.json")
    return {str(path.relative_to(mb.PROJECT_ROOT)): mb.sha256_file(path) for path in sorted(set(paths))}


def combine_runs(args, cfg):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.report_id):
        raise ValueError("Invalid report-id.")
    base, base_summary, base_rows, base_contracts, base_hashes = checked_scores(cfg, args.base_run)
    supplement, supplement_summary, supplement_rows, supplement_contracts, supplement_hashes = checked_scores(cfg, args.supplement_run)
    if base.cfg["eval_set"].get("kind", "external_eval") != "external_eval":
        raise ValueError("Base run must use the external evaluation set.")
    if supplement.cfg["eval_set"].get("kind") != "sft_holdout" or set(supplement.samples) != {("seat", "en2sg")}:
        raise ValueError("Supplement must contain only the SFT translation holdout.")
    if supplement.cfg.get("baseline", {}).get("run_id") != args.base_run:
        raise ValueError("Supplement was not configured for this baseline.")
    validate_baseline(supplement)
    if len(base_contracts) != 1 or len(supplement_contracts) != 1 or list(base_contracts.values()) != list(supplement_contracts.values()):
        raise ValueError("Runs must have one matching current grading contract each.")
    if set(base_summary["models"]) != set(supplement_summary["models"]):
        raise ValueError("Scored model sets differ.")
    sources = base_hashes | supplement_hashes
    summaries = {"baseline": base_summary, "sft_holdout": supplement_summary}
    combined_rows, comparisons = [], []
    for suite_key, ctx, summary, rows in (("baseline", base, base_summary, base_rows),
                                          ("sft_holdout", supplement, supplement_summary, supplement_rows)):
        for row in rows:
            suite = "sft_holdout" if suite_key == "sft_holdout" else ("seat" if row["task"] != "global_mmlu" else f"global_mmlu_{row['variant']}")
            combined_rows.append({**row, "suite": suite, "source_run_id": ctx.run_id})
        for row in mb.summary_rows(summary):
            suite = "sft_holdout" if suite_key == "sft_holdout" else ("seat" if row["task"] != "global_mmlu" else f"global_mmlu_{row['variant']}")
            comparisons.append({"suite": suite, "source_run_id": ctx.run_id, **row})
    import pandas as pd

    headlines = []
    for suite, title in (("seat", "SEAT English→Singlish"), ("sft_holdout", "SFT translation holdout"),
                         ("global_mmlu_zh", "Mandarin"), ("global_mmlu_ms", "Malay")):
        headlines.extend([f"## {title}", "", mb.md_table(
            ["model", "metric", "value", "95% CI", "n", "cost scope", "known estimate USD"],
            [[r["model"], r["metric"], r["value"],
              "" if r["ci95_low"] is None else f"{r['ci95_low']}–{r['ci95_high']}",
              r["n"], r["cost_scope"], r["cost_usd"]] for r in comparisons if r["suite"] == suite]), ""])
    reports = []
    for label, summary, rows in (("Existing SEAT, Mandarin and Malay", base_summary, base_rows),
                                  ("SFT translation holdout", supplement_summary, supplement_rows)):
        detail = mb.render_report(summary, pd.DataFrame(rows), [])
        detail = "\n".join("##" + line if line.startswith("#") else line for line in detail.splitlines())
        reports.extend([f"## {label}: diagnostics and accounting", "", detail, ""])
    content = [f"# Combined benchmark: {args.report_id}", "",
               "Suites are scored separately; no pooled Singlish score is calculated.", "",
               f"Historical inference spend: ${sum((r.get('cost_usd') or 0) for r in mb.latest_rows(base.run_dir / 'responses.jsonl').values()):.6f}.",
               f"New supplement inference spend: ${sum((r.get('cost_usd') or 0) for r in mb.latest_rows(supplement.run_dir / 'responses.jsonl').values()):.6f}.",
               "Judge attempt spend, unknown billing and reservations remain separate in each suite's accounting below.", "", *headlines, *reports]
    directory = mb.PROJECT_ROOT / cfg["output_root"] / "combined" / args.report_id
    directory.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"report_id": args.report_id, "base_run": args.base_run, "supplement_run": args.supplement_run,
                "scoring_version": mb.SCORING_VERSION, "sources": sources,
                "command": {"base_run": args.base_run, "supplement_run": args.supplement_run, "report_id": args.report_id}}
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".combine-") as temporary:
        stage = Path(temporary) / "report"
        stage.mkdir()
        mb.write_json(stage / "summary.json", summaries)
        (stage / "per_sample.jsonl").write_bytes(mb.encode_jsonl(combined_rows))
        (stage / "report.md").write_text("\n".join(content), encoding="utf-8")
        with (stage / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
            writer.writeheader()
            writer.writerows(comparisons)
        manifest["files"] = {p.name: mb.sha256_file(p) for p in stage.iterdir()}
        for name, checksum in sources.items():
            if mb.sha256_file(mb.PROJECT_ROOT / name) != checksum:
                raise ValueError(f"Source changed while combining: {name}")
        mb.write_json(stage / "manifest.json", manifest)
        if directory.exists():
            if json.loads((directory / "manifest.json").read_text()) != manifest:
                raise ValueError("Combined report changed; choose a fresh report-id.")
            for name, checksum in manifest["files"].items():
                if mb.sha256_file(directory / name) != checksum:
                    raise ValueError("Combined report artifact checksum mismatch.")
        else:
            os.rename(stage, directory)
    return directory / "report.md"
