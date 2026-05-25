"""Plotting helpers used across the project.

Provides simple, reusable functions for light-curve plotting,
training history visualization, and embedding scatter plots.
"""
from typing import Optional, Sequence

import matplotlib.pyplot as plt

try:
	from sklearn.manifold import TSNE
	_HAVE_TSNE = True
except Exception:
	_HAVE_TSNE = False


def plot_light_curve(time: Sequence[float], flux: Sequence[float], ax: Optional[plt.Axes] = None, title: Optional[str] = None, xlabel: str = "time", ylabel: str = "flux") -> plt.Axes:
	"""Plot a light curve (time vs flux) and return the axis."""
	if ax is None:
		fig, ax = plt.subplots(figsize=(8, 3))
	ax.plot(time, flux, lw=1)
	ax.set_xlabel(xlabel)
	ax.set_ylabel(ylabel)
	if title:
		ax.set_title(title)
	ax.grid(True, alpha=0.2)
	return ax


def plot_training_history(history: dict, metrics: Optional[Sequence[str]] = None, figsize=(8, 4)) -> plt.Figure:
	"""Plot training history from a dict-like history object.

	`history` is expected to have keys like 'loss', 'val_loss', 'accuracy', etc.
	"""
	if metrics is None:
		# choose common patterns
		metrics = [k for k in history.keys() if not k.startswith("val_")]

	fig, axes = plt.subplots(len(metrics), 1, figsize=figsize if len(metrics) == 1 else (figsize[0], figsize[1] * len(metrics)))
	if len(metrics) == 1:
		axes = [axes]

	for ax, m in zip(axes, metrics):
		ax.plot(history.get(m, []), label=m)
		val = history.get(f"val_{m}")
		if val is not None:
			ax.plot(val, label=f"val_{m}")
		ax.set_xlabel("epoch")
		ax.set_ylabel(m)
		ax.legend()
		ax.grid(True, alpha=0.2)

	fig.tight_layout()
	return fig


def plot_embeddings(embeddings, labels: Optional[Sequence[int]] = None, method: str = "tsne", ax: Optional[plt.Axes] = None, cmap: str = "tab10") -> plt.Axes:
	"""Scatter-plot low-dimensional embeddings.

	- `embeddings`: array-like of shape (n_samples, n_features)
	- `labels`: optional categorical labels for coloring
	- `method`: currently supports 'tsne' (fallbacks to using first two dims)
	"""
	import numpy as np

	X = np.asarray(embeddings)
	if method == "tsne" and _HAVE_TSNE:
		X2 = TSNE(n_components=2, init="pca").fit_transform(X)
	else:
		# fallback: use first two columns
		if X.shape[1] < 2:
			raise ValueError("embeddings must have at least 2 dimensions for plotting")
		X2 = X[:, :2]

	if ax is None:
		fig, ax = plt.subplots(figsize=(6, 6))

	if labels is None:
		ax.scatter(X2[:, 0], X2[:, 1], s=10)
	else:
		sc = ax.scatter(X2[:, 0], X2[:, 1], c=labels, cmap=cmap, s=10)
		legend1 = ax.legend(*sc.legend_elements(), title="classes")
		ax.add_artist(legend1)

	ax.set_xlabel("dim 1")
	ax.set_ylabel("dim 2")
	ax.grid(True, alpha=0.2)
	return ax


__all__ = ["plot_light_curve", "plot_training_history", "plot_embeddings"]

