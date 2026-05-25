"""Common metric helpers used across the project.

This module prefers `sklearn` when available but provides
graceful fallbacks for a subset of metrics so the project
remains usable in minimal environments.
"""
from typing import Dict, Optional, Sequence

try:
	from sklearn.metrics import (
		mean_squared_error as _mse,
		mean_absolute_error as _mae,
		r2_score as _r2,
		accuracy_score as _accuracy,
		precision_score as _precision,
		recall_score as _recall,
		f1_score as _f1,
		roc_auc_score as _roc_auc,
	)
	_HAVE_SKLEARN = True
except Exception:
	_HAVE_SKLEARN = False

import math


def mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
	"""Compute MSE. Uses sklearn if available, otherwise a simple implementation."""
	if _HAVE_SKLEARN:
		return float(_mse(y_true, y_pred))
	n = len(y_true)
	return float(sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred)) / max(n, 1))


def root_mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
	return math.sqrt(mean_squared_error(y_true, y_pred))


def mean_absolute_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
	if _HAVE_SKLEARN:
		return float(_mae(y_true, y_pred))
	n = len(y_true)
	return float(sum(abs(yt - yp) for yt, yp in zip(y_true, y_pred)) / max(n, 1))


def r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
	if _HAVE_SKLEARN:
		return float(_r2(y_true, y_pred))
	# fallback simple R^2
	y_mean = sum(y_true) / max(len(y_true), 1)
	ss_tot = sum((yt - y_mean) ** 2 for yt in y_true)
	ss_res = sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred))
	return float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0


def compute_regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
	"""Return a dict with common regression metrics."""
	return {
		"mse": mean_squared_error(y_true, y_pred),
		"rmse": root_mean_squared_error(y_true, y_pred),
		"mae": mean_absolute_error(y_true, y_pred),
		"r2": r2_score(y_true, y_pred),
	}


def compute_classification_metrics(y_true: Sequence[int], y_pred: Sequence[int], probs: Optional[Sequence[float]] = None, average: str = "binary") -> Dict[str, Optional[float]]:
	"""Return common classification metrics. If `sklearn` is present use it for robustness.

	- `probs`: optional prediction scores used to compute AUC.
	"""
	out: Dict[str, Optional[float]] = {}
	if _HAVE_SKLEARN:
		out["accuracy"] = float(_accuracy(y_true, y_pred))
		out["precision"] = float(_precision(y_true, y_pred, average=average, zero_division=0))
		out["recall"] = float(_recall(y_true, y_pred, average=average, zero_division=0))
		out["f1"] = float(_f1(y_true, y_pred, average=average, zero_division=0))
		out["auc"] = float(_roc_auc(y_true, probs)) if probs is not None else None
		return out

	# Minimal fallbacks
	n = len(y_true)
	correct = sum(int(yt == yp) for yt, yp in zip(y_true, y_pred))
	out["accuracy"] = float(correct) / max(n, 1)
	out["precision"] = None
	out["recall"] = None
	out["f1"] = None
	out["auc"] = None
	return out


__all__ = [
	"mean_squared_error",
	"root_mean_squared_error",
	"mean_absolute_error",
	"r2_score",
	"compute_regression_metrics",
	"compute_classification_metrics",
]

