"""
TwinEnv-Bench: why a greenhouse sandbox hides whether an agent can adapt to its host (Tab 65)
Source: Hugging Face Daily Papers · 2026-12-21 · arXiv 2612.28863
Score: 8/10

The paper introduces TwinEnv-Bench, a counterfactual benchmark of 93 scripting, systems and data-engineering
tasks. Each task is run in a baseline Linux sandbox and in a sandbox shifted by a single variable, with identical
prompts, workspaces and host-isolated verifiers. Shifts differ in whether the environment surfaces an error
(reactive adaptation) or changes behaviour silently (proactive adaptation).

This demo is an ILLUSTRATION: a toy Monte Carlo of pass rates in numpy, not the paper's tasks, models or results.
"""

from __future__ import annotations

import numpy as np

FINDINGS = [
    {"name": "The greenhouse problem",
     "body": "Agents are post-trained and evaluated in uniform containers with permissive defaults. Such a "
             "sandbox cannot tell whether a model adapts to a host that differs from the one it was trained on."},
    {"name": "Counterfactual pairs",
     "body": "TwinEnv-Bench pairs 93 scripting, systems and data-engineering tasks across a baseline sandbox and a "
             "sandbox with one variable shifted. Prompts, workspaces and verifiers are identical, so any pass-rate "
             "gap is attributable to the shift."},
    {"name": "Loud versus silent shifts",
     "body": "Some shifts surface an error when the agent runs a command, so it can react. Others are silent: "
             "the command succeeds but the result differs, and only an agent that checks the host proactively "
             "notices. The two call for different skills."},
    {"name": "Illustration only",
     "body": "The simulator below uses made-up probabilities for reaction and proactive checking. It shows why "
             "paired evaluation separates the two skills; it does not reproduce the paper's measurements."},
]

IMPL_PATTERNS = [
    {"name": "Paired evaluation",
     "description": "Run each task in a baseline and a single-variable-shifted environment, same prompt and verifier.",
     "code": "def paired_gap(run, tasks, base_env, shifted_env):\n    base = sum(run(t, base_env) for t in tasks) / len(tasks)\n    shifted = sum(run(t, shifted_env) for t in tasks) / len(tasks)\n    return base, shifted, base - shifted"},
    {"name": "Probe before acting",
     "description": "A proactive agent inspects the host first, so silent shifts do not go unnoticed.",
     "code": "def probe_host(sh):\n    return {k: sh(c) for k, c in {'os': 'uname -a', 'py': 'python3 --version', 'locale': 'locale'}.items()}"},
]

CONDITIONS = ["Baseline", "Loud shift", "Silent shift"]


def _validate(base, react, proact, loud_share, tasks, seed):
    try:
        b, r, p, ls = float(base), float(react), float(proact), float(loud_share)
        n, sd = int(tasks), int(seed)
    except (TypeError, ValueError):
        return None
    if not (all(0.0 <= v <= 1.0 for v in (b, r, p, ls)) and 20 <= n <= 20000):
        return None
    return b, r, p, ls, n, sd


def simulate(base=0.8, react=0.7, proact=0.2, loud_share=0.5, tasks=93, seed=0):
    """Return (message, rows). rows = [condition, pass %, gap vs baseline in points]."""
    val = _validate(base, react, proact, loud_share, tasks, seed)
    if val is None:
        return ("Invalid input: all probabilities 0..1, tasks 20..20000.", [])
    b, r, p, ls, n, sd = val
    rng = np.random.default_rng(sd)
    solvable = rng.random(n) < b          # tasks the agent solves in the greenhouse
    react_ok = rng.random(n) < r          # recovers after an error message
    proact_ok = rng.random(n) < p         # checks the host before the silent shift bites
    loud = solvable & react_ok
    silent = solvable & proact_ok
    pct = [100 * solvable.mean(), 100 * loud.mean(), 100 * silent.mean()]
    rows = [[CONDITIONS[i], f"{pct[i]:.1f}", f"{pct[i] - pct[0]:+.1f}"] for i in range(3)]
    mixed = ls * pct[1] + (1 - ls) * pct[2]
    msg = (f"Toy model, {n} paired tasks, greenhouse skill {b:.2f}, reactive recovery {r:.2f}, proactive "
           f"checking {p:.2f}. A benchmark with {100 * ls:.0f}% loud shifts would report {mixed:.1f}% on shifted hosts "
           f"against {pct[0]:.1f}% in the greenhouse. Illustration only, not the paper's results.")
    return msg, rows
