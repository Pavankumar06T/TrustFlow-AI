"""Resumable benchmark runner.

    python -m benchmark.run --no-llm --datasets credit_g adult --seeds 0 1 2 --workers 2
    python -m benchmark.run --llm --quick    # small smoke benchmark with LLM reasoning

Results are appended to <out>/results.jsonl; finished (dataset, variant, seed, system)
combinations are skipped on re-run, so an interrupted run can simply be restarted.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from benchmark.datasets import DATASETS, load
from benchmark.inject import VARIANTS, inject
from benchmark.systems import SYSTEMS, run_system
from trustml.config import ROOT
from trustml.ml.profiling import detect_task


def _key(r: dict) -> str:
    # results written before the llm flag existed were all produced without the LLM
    return f"{r['dataset']}|{r['variant']}|{r['seed']}|{r['system']}|{'llm' if r.get('llm') else 'no-llm'}"


def _job(dataset: str, variant: str, seed: int, system: str, bench: dict) -> dict:
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    df, target, spec = load(dataset, bench.get("max_rows"), seed)
    task = detect_task(df[target])
    bad, truth = inject(df, target, task, variant, seed)
    res = run_system(system, bad, target, seed, {**bench, "dataset": f"{dataset}-{variant}"})
    return {"dataset": dataset, "kind": spec["kind"], "variant": variant, "seed": seed, "system": system,
            "task": task, "rows": len(bad), "truth": truth, "llm": bool(bench.get("llm")), **res}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--systems", nargs="+", default=[s for s in SYSTEMS if s not in ("single_llm", "autogluon")],
                   choices=SYSTEMS)
    p.add_argument("--max-rows", type=int, default=5000)
    p.add_argument("--n-trials", type=int, default=8)
    p.add_argument("--tune-timeout", type=int, default=30)
    p.add_argument("--automl-budget", type=int, default=60, help="seconds for FLAML / AutoGluon")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--llm", dest="llm", action="store_true",
                      help="TrustML agents reason with the LLM (needs an API key; uses your quota)")
    mode.add_argument("--no-llm", dest="llm", action="store_false",
                      help="deterministic ablation: agents decide by rules; results are labelled '(no LLM)'")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default=str(ROOT / "results" / "benchmark"))
    p.add_argument("--quick", action="store_true", help="credit_g + california, seed 0, 1500 rows")
    a = p.parse_args(argv)
    if a.quick:
        a.datasets, a.seeds, a.max_rows, a.n_trials, a.automl_budget = ["credit_g", "california"], [0], 1500, 4, 20

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # keep benchmark run artifacts out of the app's run history (workers inherit this env var)
    os.environ["OUTPUTS_DIR"] = str(out / "outputs")
    res_path = out / "results.jsonl"
    done = set()
    if res_path.exists():
        for line in res_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                if r.get("status") != "error":
                    done.add(_key(r))
            except json.JSONDecodeError:
                pass

    cpu = os.cpu_count() or 2
    bench = {"max_rows": a.max_rows, "n_trials": a.n_trials, "tune_timeout": a.tune_timeout,
             "automl_budget": a.automl_budget, "llm": a.llm, "n_jobs": max(1, cpu // max(1, a.workers))}
    for d in a.datasets:   # download once, before forking workers
        load(d, a.max_rows, 0)
    mode = "llm" if a.llm else "no-llm"
    jobs = [(d, v, s, sysname) for d in a.datasets for v in a.variants for s in a.seeds for sysname in a.systems
            if f"{d}|{v}|{s}|{sysname}|{mode}" not in done]
    print(f"LLM reasoning for TrustML agents: {'ON' if a.llm else 'OFF (deterministic ablation)'}", flush=True)
    print(f"{len(done)} results already present, {len(jobs)} jobs to run -> {res_path}", flush=True)
    start = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as pool, res_path.open("a", encoding="utf-8") as fh:
        futs = {pool.submit(_job, *j, bench): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            j = futs[fut]
            try:
                r = fut.result()
            except Exception as exc:  # noqa: BLE001
                r = {"dataset": j[0], "variant": j[1], "seed": j[2], "system": j[3], "status": "error",
                     "llm": a.llm, "error": f"{type(exc).__name__}: {exc}"}
            fh.write(json.dumps(r, default=str) + "\n")
            fh.flush()
            score = r.get("reported_score")
            print(f"[{i}/{len(jobs)} {time.time() - start:6.0f}s] {_key(r):55s} {r.get('status'):22s} "
                  f"reported={score if score is None else round(score, 4)}", flush=True)
    print("done. analyse with: python -m benchmark.analyze --out", out)


if __name__ == "__main__":
    sys.exit(main())
