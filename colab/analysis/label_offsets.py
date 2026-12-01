"""Estimate two free label-logit intercepts from training-partition development data."""

import numpy as np


def fit_label_offsets(dev_logits, dev_gold):
    """Return offsets in entailment, neutral, contradiction order; entailment is fixed at zero."""
    scores = np.asarray(dev_logits, dtype=np.float64)
    gold = np.asarray(dev_gold)
    if scores.ndim != 2 or scores.shape[1] != 3 or not len(scores) or gold.shape != (len(scores),):
        raise ValueError("Expected nonempty aligned dev logits (N, 3) and labels (N,)")
    if not np.isfinite(scores).all() or not np.issubdtype(gold.dtype, np.integer):
        raise ValueError("Expected finite logits and integer dev labels")
    if not np.array_equal(np.unique(gold), np.arange(3)):
        raise ValueError("All three dev labels must occur for a finite intercept fit")

    # Subtract a row constant for stability. The objective is unchanged.
    scores = scores - scores.max(axis=1, keepdims=True)
    indices = np.arange(len(gold))
    label_frequencies = np.bincount(gold, minlength=3) / len(gold)

    def loss_and_probabilities(offsets):
        adjusted = scores + offsets
        adjusted -= adjusted.max(axis=1, keepdims=True)
        weights = np.exp(adjusted)
        normalizers = weights.sum(axis=1)
        loss = np.mean(np.log(normalizers) - adjusted[indices, gold])
        return loss, weights / normalizers[:, None]

    # Newton's method on the two free offsets. The gradient is the difference
    # between predicted and observed frequencies. Its derivative is the mean
    # within-row categorical covariance. A line search keeps each update stable.
    offsets = np.log(label_frequencies) - scores.mean(axis=0)
    offsets -= offsets[0]
    for _ in range(200):
        loss, probabilities = loss_and_probabilities(offsets)
        free = probabilities[:, 1:]
        gradient = free.mean(axis=0) - label_frequencies[1:]
        if np.max(np.abs(gradient)) < 1e-9:
            return offsets
        hessian = np.diag(free.mean(axis=0)) - free.T @ free / len(gold)
        direction = np.linalg.solve(hessian + 1e-12 * np.eye(2), gradient)
        step = min(1.0, 10.0 / max(1.0, np.max(np.abs(direction))))
        slope = gradient @ direction
        for _ in range(45):
            candidate = offsets.copy()
            candidate[1:] -= step * direction
            candidate_loss, _ = loss_and_probabilities(candidate)
            if candidate_loss <= loss - 1e-4 * step * slope + 1e-15:
                offsets = candidate
                break
            step *= 0.5
        else:
            raise RuntimeError("Line search failed to reduce the dev cross-entropy")
    raise RuntimeError("Dev label-offset fit did not reach the frequency-matching tolerance")
