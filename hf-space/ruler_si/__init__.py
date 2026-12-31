"""
Ruler-SI: why evaluation noise, not a fixed budget, should decide how long to validate a candidate (Tab 68)
Source: Hugging Face Daily Papers · 2026-12-30 · arXiv 2612.43788
Score: 8/10

The paper proposes Ruler-SI, a plug-in validation framework for self-improving agents. It allocates evaluation
budget from the observed score difference and the evaluation noise: it rejects unpromising candidates early and
uses a learned gate to stop when more evaluation is unlikely to change the decision. The paper reports 35% fewer
evaluation tokens at comparable test-set gains.

This demo is an ILLUSTRATION with a toy simulation (numpy). It is not the paper's optimizers, benchmarks, learned
gate or results. It uses a simple standard-error rule in place of the learned gate.
"""

from __future__ import annotations

import numpy as np

FINDINGS = [
    {"name": "Noise varies, so one budget fits nobody",
     "body": "Evaluation noise differs across models and benchmarks, and even within one setting some candidates "
             "need far more tasks than others to reach a reliable accept or reject decision."},
    {"name": "Spend budget where the comparison is close",
     "body": "Ruler-SI rejects unpromising candidates early and uses a learned gate to stop when further "
             "evaluation is unlikely to change the decision, keeping more budget for close comparisons."},
    {"name": "Reported results",
     "body": "Across four optimizers, four benchmarks and two backbone models: 35% fewer evaluation tokens with "
             "test-set gains comparable to native validation; at matched budgets, 21 points above fixed-budget "
             "evaluation and at least 31 points above prior statistical tests."},
    {"name": "Illustration only",
     "body": "The simulator below replaces the learned gate with a plain standard-error rule and uses made-up "
             "candidates. It is not the paper's method or data."},
]

IMPL_PATTERNS = [
    {"name": "Early reject on a noisy difference",
     "description": "After a minimum number of tasks, drop a candidate whose mean paired difference is clearly "
                    "below zero relative to its standard error.",
     "code": "def early_reject(diffs, min_n=8, z=2.0):\n    n = len(diffs)\n    if n < min_n:\n        return False\n    mean = sum(diffs) / n\n    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)\n    return mean / ((var / n) ** 0.5 + 1e-9) < -z"},
    {"name": "Stop when the decision is settled",
     "description": "Stop once the difference is far from zero in standard errors; otherwise keep sampling until the cap.",
     "code": "def settled(diffs, z=2.0):\n    n = len(diffs)\n    mean = sum(diffs) / n\n    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)\n    return abs(mean) / ((var / n) ** 0.5 + 1e-9) > z"},
]


def _validate(n_cand, budget, noise, seed):
    try:
        c, b, z, s = int(n_cand), int(budget), float(noise), int(seed)
    except (TypeError, ValueError):
        return None
    if not (1 <= c <= 2000 and 10 <= b <= 1000 and 0.0 <= z <= 5.0):
        return None
    return c, b, z, s


def simulate(n_cand=200, budget=100, noise=1.0, seed=0):
    """Compare fixed-budget and adaptive validation on toy candidates. Return (message, rows).
    rows = [policy, tasks used per candidate, wrong decisions, accuracy %]."""
    val = _validate(n_cand, budget, noise, seed)
    if val is None:
        return "Invalid input: candidates 1-2000, budget 10-1000, noise 0-5.", []
    c, b, z, s = val
    rng = np.random.default_rng(s)
    true_gain = rng.choice([-0.5, -0.1, 0.0, 0.1, 0.5], size=c, p=[0.3, 0.2, 0.2, 0.15, 0.15])
    sigma = z * rng.uniform(0.5, 1.5, size=c)  # noise differs per candidate
    diffs = rng.normal(true_gain[:, None], sigma[:, None], size=(c, b))
    truth = true_gain > 0

    fixed_dec = diffs[:, : max(10, b // 4)].mean(axis=1) > 0
    full_dec = diffs.mean(axis=1) > 0
    ad_dec = np.zeros(c, dtype=bool)
    ad_used = np.zeros(c)
    min_n = 8
    for i in range(c):
        n = b
        for k in range(min_n, b + 1, 4):
            d = diffs[i, :k]
            se = d.std(ddof=1) / np.sqrt(k) + 1e-9
            t = d.mean() / se
            if t < -2.0 or t > 3.0:
                n = k
                break
        ad_used[i] = n
        ad_dec[i] = diffs[i, :n].mean() > 0

    def row(name, used, dec):
        wrong = int(np.sum(dec != truth))
        return [name, f"{used:.1f}", str(wrong), f"{100 * (c - wrong) / c:.1f}"]

    rows = [
        row("Fixed, quarter budget", max(10, b // 4), fixed_dec),
        row("Fixed, full budget", b, full_dec),
        row("Adaptive (standard-error rule)", float(ad_used.mean()), ad_dec),
    ]
    saved = 100 * (1 - ad_used.mean() / b)
    msg = (f"Toy run: {c} candidates, cap {b} tasks, noise {z:.2f}. The adaptive rule used {ad_used.mean():.1f} tasks "
           f"per candidate on average, {saved:.0f}% below the full budget. Candidates whose true gain is near zero "
           f"stay wrong under every policy. Illustration only.")
    return msg, rows
