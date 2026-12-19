from __future__ import annotations

import numpy as np

OUTLIER_METRES = 10.0


def score(estimates: np.ndarray, truth: np.ndarray, warmup: int) -> dict:
    scored_est = estimates[warmup:]
    scored_truth = truth[warmup:, :2]
    valid = ~np.isnan(scored_est[:, 0])
    if not valid.any():
        return dict(
            rmse=np.nan, median=np.nan, p95=np.nan, bias=np.nan,
            outlier_rate=np.nan, availability=0.0,
        )
    err = scored_est[valid] - scored_truth[valid]
    d = np.sqrt((err ** 2).sum(axis=-1))
    return dict(
        rmse=float(np.sqrt((d ** 2).mean())),
        median=float(np.median(d)),
        p95=float(np.percentile(d, 95)),
        bias=float(np.linalg.norm(err.mean(axis=0))),
        outlier_rate=float((d > OUTLIER_METRES).mean()),
        availability=float(valid.sum() / len(valid)),
    )


def aggregate_runs(per_run: list[dict]) -> dict:
    out = {}
    for key in per_run[0]:
        vals = [p[key] for p in per_run]
        out[f"{key}_median"] = float(np.nanmedian(vals))
    return out
