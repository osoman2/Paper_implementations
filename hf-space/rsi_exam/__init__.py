"""
RSI-Exam: why a visible-set gain is not an improvement (Tab 63)
Source: Hugging Face Daily Papers · 2026-12-09 · arXiv 2612.12838
Score: 8/10

The paper introduces RSI-Exam 1.0, 80 executable research tasks (35 public, 45 private). An agent gets up to
12 hours to improve a working method using a self-check on visible inputs; a separate verifier then runs the
submission once on hidden inputs. Scores are anchored: starter method 0, reference solution 60, ceiling 100.

This demo is an ILLUSTRATION with a toy simulation (numpy). It is not the paper's tasks, agents or data; it only
shows how a loop that keeps what raises the visible score can drift away from the hidden score.
"""

from __future__ import annotations

import numpy as np

FINDINGS = [
    {"name": "A loop that runs does not necessarily improve",
     "body": "An agent can raise the metric it sees while producing a method that fails on unseen inputs. "
             "RSI-Exam measures whether an improvement to a working method still holds on new data."},
    {"name": "Visible self-check, hidden verifier",
     "body": "The agent has a self-check on visible inputs and up to 12 hours. A separate verifier runs the "
             "submitted method once on hidden inputs, so the score reflects generalization."},
    {"name": "Reported results",
     "body": "80 tasks across six domains (35 public, 45 private) and 19 model-harness systems. The best mean "
             "score is 48.7/100 and every system scores lower on hidden inputs than on visible ones."},
    {"name": "Illustration only",
     "body": "The simulator below uses made-up noise levels. It is not the paper's data or scoring."},
]

IMPL_PATTERNS = [
    {"name": "Hidden-input verifier",
     "description": "Score the submission once on inputs the agent never saw; report the visible-hidden gap.",
     "code": "def verify(method, visible, hidden):\n    v = mean(method(x) for x in visible)\n    h = mean(method(x) for x in hidden)\n    return {'visible': v, 'hidden': h, 'gap': v - h}"},
    {"name": "Anchored 0-100 score",
     "description": "Map raw metrics so the starter method is 0 and a measured reference solution is 60.",
     "code": "def anchored(raw, starter, reference, ceiling):\n    if raw <= reference:\n        return 60 * (raw - starter) / (reference - starter)\n    return 60 + 40 * (raw - reference) / (ceiling - reference)"},
]


def _validate(rounds, n_vis, noise, seed):
    try:
        r, nv, z, s = int(rounds), int(n_vis), float(noise), int(seed)
    except (TypeError, ValueError):
        return None
    if not (1 <= r <= 200 and 1 <= nv <= 1000 and 0.0 <= z <= 5.0):
        return None
    return r, nv, z, s


def simulate(rounds=30, n_vis=10, noise=1.0, seed=0):
    """Hill-climb on a visible set. Return (message, rows).
    rows = [round, visible score, hidden score, gap]."""
    val = _validate(rounds, n_vis, noise, seed)
    if val is None:
        return "Invalid input: rounds 1-200, visible inputs 1-1000, noise 0-5.", []
    r, nv, z, s = val
    rng = np.random.default_rng(s)
    dim = 20
    target = rng.normal(size=dim)
    vis_target = target + rng.normal(scale=z / np.sqrt(nv), size=dim)  # visible set is a noisy view
    w = np.zeros(dim)

    def quality(x, t):
        return float(-np.sum((x - t) ** 2))

    base_v, base_h = quality(w, vis_target), quality(w, target)
    rows, best_v = [], quality(w, vis_target)
    for i in range(1, r + 1):
        cand = w + rng.normal(scale=0.3, size=dim)
        v = quality(cand, vis_target)
        if v > best_v:  # keep only what raises the visible self-check
            w, best_v = cand, v
        if i == 1 or i % max(1, r // 6) == 0 or i == r:
            sv = 100 * (quality(w, vis_target) - base_v) / (abs(base_v) + 1e-9)
            sh = 100 * (quality(w, target) - base_h) / (abs(base_h) + 1e-9)
            rows.append([str(i), f"{sv:.1f}", f"{sh:.1f}", f"{sv - sh:.1f}"])
    last = rows[-1]
    msg = (f"Toy hill climb, {r} rounds, {nv} visible inputs, noise {z:.2f}. Relative improvement over the "
           f"starter: visible {last[1]}%, hidden {last[2]}%, gap {last[3]} points. Fewer visible inputs and "
           f"more noise widen the gap. Illustration only.")
    return msg, rows
