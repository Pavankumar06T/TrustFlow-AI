"""Training & Tuning: cross-validation + Optuna TPE search per candidate, logged to MLflow."""
from __future__ import annotations

from trustml.agents.common import agent_node
from trustml.context import RunContext
from trustml.errors import TrainingError
from trustml.ml.splits import cv_description, make_cv
from trustml.ml.tuning import tune_and_evaluate


@agent_node("training")
def training_node(state: dict, ctx: RunContext) -> dict:
    cfg, plan = ctx.config, state["plan"]
    cv = make_cv(plan, state["task"], cfg.cv_folds, cfg.seed, ctx.y_train, ctx.groups_train)
    ctx.log("training", "Configured cross-validation",
            f"{cv_description(cv)} on {len(ctx.X_train)} training rows; metric {state['metric']}; "
            f"up to {cfg.n_trials} Optuna trials per model.",
            {"cv": cv_description(cv), "metric": state["metric"], "reg_level": plan.get("reg_level", 0)})
    results, pipelines = [], {}
    it = state.get("iteration", 0)
    for cand in state["candidates"]:
        ctx.check_cancel()
        fam = cand["family"]
        try:
            res, pipe = tune_and_evaluate(
                fam, state["task"], state["metric"], state["feature_spec"], ctx.X_train, ctx.y_train, cv,
                ctx.groups_train, cfg.n_trials, cfg.tune_timeout, plan.get("reg_level", 0), cfg.seed, cfg.n_jobs,
                should_stop=lambda: ctx.cancelled,
            )
        except Exception as exc:  # noqa: BLE001
            ctx.log("training", f"Training failed: {cand['label']}", f"{type(exc).__name__}: {exc}"[:600],
                    level="error")
            raise TrainingError(f"{cand['label']} could not be trained: {type(exc).__name__}: {exc}") from exc
        results.append(res)
        pipelines[fam] = pipe
        if ctx.tracker:
            ctx.tracker.log_candidate(it, fam, res["params"],
                                      {"cv_mean": res["cv_mean"], "cv_std": res["cv_std"],
                                       "train_mean": res.get("train_mean")})
        ctx.log("training", f"Trained {res['label']}",
                f"CV {state['metric']} = {res['cv_mean']:.4f} ± {res['cv_std']:.4f} "
                f"(train {res.get('train_mean', float('nan')):.4f}, {res['n_trials']} trials, {res['seconds']}s).",
                {"model": fam, "cv_mean": res["cv_mean"], "cv_std": res["cv_std"],
                 "train_mean": res.get("train_mean"), "params": res["params"]})
    if not results:
        raise TrainingError("No candidate model was trained.")
    ctx.pipelines = pipelines
    return {"results": results}
