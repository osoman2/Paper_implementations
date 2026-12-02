"""
Freehand: the Bitter Lesson comes to agent harnesses (Tab 61)
Source: Hugging Face Daily Papers · 2026-12-02 · arXiv 2612.02442
Score: 9/10

The paper reports that a general-purpose harness that gives the model a shell, memory and a meter, and
presets as few decisions as possible, outperforms first-party and other harnesses across domains and
frontier models, with the gap growing as models get stronger.

This demo is an ILLUSTRATION with a toy simulation (numpy). It is not the paper's harness, models or
benchmarks; it only shows why a fixed workflow caps a strong model while a minimal harness does not.
"""

from __future__ import annotations

import numpy as np

FINDINGS = [
    {"name": "Give the model tools, not decisions",
     "body": "Freehand gives the model a shell, memory and a meter (a view of its own budget use) and presets "
             "as little else as possible: no fixed plan, no hard-coded step order, no forced sub-agents."},
    {"name": "Presets cap strong models",
     "body": "A scripted workflow encodes the designer's guess about the best strategy. It helps weak models, "
             "but a stronger model is held to the script's ceiling."},
    {"name": "The gap grows with model strength",
     "body": "The paper reports that the minimal harness gains the most as models grow stronger. The toy below "
             "reproduces only that qualitative shape."},
    {"name": "Illustration only",
     "body": "All numbers come from a toy simulation, not from the paper's models or benchmarks."},
]

IMPL_PATTERNS = [
    {"name": "Minimal harness loop",
     "description": "Shell, memory and a budget meter; the model decides every step.",
     "code": "def run(model, task, budget):\n    memory = []\n    while budget.left() > 0:\n        action = model.act(task, memory, meter=budget.report())\n        if action.kind == 'done':\n            return action.answer\n        obs = shell(action.cmd)\n        memory.append((action, obs))\n        budget.spend(obs.cost)"},
    {"name": "Scripted harness (baseline)",
     "description": "A fixed plan -> act -> verify pipeline that the model cannot reorder.",
     "code": "def run_scripted(model, task):\n    plan = model.plan(task)\n    for step in plan[:MAX_STEPS]:\n        obs = shell(model.act(step))\n    return model.verify(obs)"},
]

MODES = ("Scripted harness", "Minimal harness (shell + memory + meter)")


def _validate(n_tasks, budget, seed):
    try:
        n, b, s = int(n_tasks), int(budget), int(seed)
    except (TypeError, ValueError):
        return None
    if not (10 <= n <= 5000 and 2 <= b <= 60):
        return None
    return n, b, s


def _solve_rate(strength, mode, n, budget, rng):
    """Toy: a task needs `need` useful steps (3..12). Each step succeeds with prob ~ strength.
    Scripted: fixed ceiling of 6 steps and a wasted overhead step; minimal: full budget, adaptive retries."""
    need = rng.integers(3, 13, size=n)
    solved = 0
    for k in need:
        p = 0.35 + 0.6 * strength
        if mode == MODES[0]:
            steps = min(budget, 6)
            useful = steps - 1
            ok = useful >= k and rng.random() < p ** 0.5
        else:
            steps = budget
            done, left = 0, steps
            while left > 0 and done < k:
                left -= 1
                if rng.random() < p:
                    done += 1
            ok = done >= k
        solved += bool(ok)
    return solved / n


def compare(n_tasks=400, budget=14, seed=0):
    v = _validate(n_tasks, budget, seed)
    if v is None:
        return "Invalid input: tasks 10-5000, budget 2-60.", []
    n, b, s = v
    rows = []
    for strength in (0.2, 0.4, 0.6, 0.8, 1.0):
        r = []
        for mode in MODES:
            rng = np.random.default_rng(s)
            r.append(_solve_rate(strength, mode, n, b, rng))
        rows.append([f"{strength:.1f}", f"{r[0]:.3f}", f"{r[1]:.3f}", f"{r[1] - r[0]:+.3f}"])
    gap_first, gap_last = float(rows[0][3]), float(rows[-1][3])
    msg = (f"Toy simulation, {n} tasks, budget {b} steps. Gap between minimal and scripted harness goes from "
           f"{gap_first:+.3f} (weak model) to {gap_last:+.3f} (strong model). Illustration only.")
    return msg, rows
