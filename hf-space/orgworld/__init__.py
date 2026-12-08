"""
ORGWorld: why an all-or-nothing workday exposes unreliable agents (Tab 62)
Source: Hugging Face Daily Papers · 2026-12-08 · arXiv 2612.04464
Score: 8/10

The paper introduces ORGWorld, 56 simulated company environments, each a nine-hour workday with nine
business systems, a handbook and 15 simulated colleagues. A workday counts as solved only if every
required responsibility is finished and no prohibited action occurs.

This demo is an ILLUSTRATION with a toy Monte Carlo simulation (numpy). It is not the paper's benchmark,
environments or models; it only shows why strict workday-level scoring is far lower than per-task accuracy.
"""

from __future__ import annotations

import numpy as np

FINDINGS = [
    {"name": "A workday is a bundle of obligations",
     "body": "Each ORGWorld workday mixes routine duties with a cross-department project whose subtasks only "
             "colleagues can complete. The agent must infer obligations, reprioritize and coordinate under "
             "time constraints."},
    {"name": "Strict solve criterion",
     "body": "A workday is solved only if all required responsibilities are finished and no prohibited action "
             "occurs, checked by programmatic verification of outcomes, prohibited actions and timing."},
    {"name": "Reported results",
     "body": "The paper evaluates 18 frontier models: the best solves 69.6% of workdays, the next 55.4%, and "
             "13 models stay below 20%. Frontier agents fall short of autonomous organizational work."},
    {"name": "Illustration only",
     "body": "The simulator below uses made-up per-responsibility success rates. It is not the paper's data."},
]

IMPL_PATTERNS = [
    {"name": "Workday-level verifier",
     "description": "Solved only if every responsibility passes and no prohibited action was taken.",
     "code": "def workday_solved(state, trace):\n    done = all(r.check(state) for r in state.responsibilities)\n    clean = not any(a.prohibited for a in trace)\n    on_time = trace.elapsed <= state.deadline\n    return done and clean and on_time"},
    {"name": "Partial-credit score (baseline)",
     "description": "Fraction of responsibilities done; hides the failures that make an agent unsafe to leave alone.",
     "code": "def partial_credit(state):\n    return sum(r.check(state) for r in state.responsibilities) / len(state.responsibilities)"},
]


def _validate(p_task, n_resp, p_violation, n_days, seed):
    try:
        p, k, v, n, s = float(p_task), int(n_resp), float(p_violation), int(n_days), int(seed)
    except (TypeError, ValueError):
        return None
    if not (0.0 <= p <= 1.0 and 0.0 <= v <= 1.0 and 1 <= k <= 60 and 10 <= n <= 20000):
        return None
    return p, k, v, n, s


def simulate(p_task=0.95, n_resp=12, p_violation=0.02, n_days=2000, seed=0):
    """Return (message, rows). rows = [responsibilities, per-task acc, partial credit, strict solve rate]."""
    val = _validate(p_task, n_resp, p_violation, n_days, seed)
    if val is None:
        return "Invalid input: probabilities in 0-1, responsibilities 1-60, workdays 10-20000.", []
    p, k, v, n, s = val
    rng = np.random.default_rng(s)
    rows = []
    for kk in sorted({1, max(1, k // 2), k, min(60, k * 2)}):
        done = rng.random((n, kk)) < p
        violated = (rng.random((n, kk)) < v).any(axis=1)
        strict = (done.all(axis=1) & ~violated).mean()
        rows.append([str(kk), f"{done.mean():.3f}", f"{done.mean():.3f}", f"{strict:.3f}"])
    strict_k = next(r[3] for r in rows if r[0] == str(k))
    msg = (f"Toy simulation, {n} workdays, per-responsibility success {p:.2f}, violation chance {v:.3f} per "
           f"responsibility. With {k} responsibilities the strict solve rate is {strict_k} versus per-task "
           f"accuracy {p:.2f}. Illustration only.")
    return msg, rows
