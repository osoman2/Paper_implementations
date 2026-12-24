"""
WorkX: why per-turn local/cloud routing saves tokens but costs some task quality (Tab 66)
Source: Hugging Face Daily Papers · 2026-12-23 · arXiv 2612.36899
Score: 8/10

WorkX is a desktop agent that, at each turn, picks an on-device or a cloud model from the turn's reasoning
complexity and anticipated tool use, keeping model-specific working contexts over one shared history.
Reported (nine simulated multi-turn conversations): hybrid inference cuts cloud tokens by 42.61% and estimated
API charges by 38.05%, while the mean composite score drops from 95.53 to 86.44.

This demo is an ILLUSTRATION: a toy Monte Carlo of a per-turn router in numpy, not WorkX or its results.
"""

from __future__ import annotations

import numpy as np

FINDINGS = [
    {"name": "Why route per turn",
     "body": "Cloud inference raises privacy and cost concerns; small on-device models handle many desktop "
             "steps but not long-horizon, tool-heavy ones. WorkX therefore chooses a model at every turn "
             "from the expected reasoning complexity and tool use."},
    {"name": "Shared history, separate contexts",
     "body": "Each model keeps its own working context over a single shared execution history, so a switch "
             "between local and cloud updates the context incrementally instead of re-sending everything."},
    {"name": "Reported trade-off",
     "body": "Across nine simulated multi-turn conversations the paper reports 42.61% fewer cloud tokens and "
             "38.05% lower estimated API charges, with the mean composite score falling from 95.53 to 86.44."},
    {"name": "On-device efficiency",
     "body": "The paper adds mixed-precision quantization, speculative decoding, hierarchical state caching and "
             "adaptive thermal control, reporting 2.83x and 3.40x decoding speedups over BF16 baselines. "
             "This demo does not model those."},
    {"name": "Illustration only",
     "body": "The simulator below uses made-up quality and price numbers. It shows the shape of the "
             "cost-versus-quality trade-off as the routing threshold moves; it does not reproduce the paper."},
]

IMPL_PATTERNS = [
    {"name": "Per-turn router",
     "description": "Send a turn to the cloud only when its expected complexity or tool use passes a threshold.",
     "code": "def route(turn, threshold=0.6):\n    score = max(turn['complexity'], 0.8 * turn['tool_use'])\n    return 'cloud' if score >= threshold else 'local'"},
    {"name": "Shared history, per-model context",
     "description": "Keep one history and a per-model cursor, so a switch only sends the unseen suffix.",
     "code": "class Session:\n    def __init__(self):\n        self.history, self.cursor = [], {'local': 0, 'cloud': 0}\n    def delta(self, model):\n        out = self.history[self.cursor[model]:]\n        self.cursor[model] = len(self.history)\n        return out"},
]

LOCAL_Q_EASY, LOCAL_Q_HARD, CLOUD_Q = 0.95, 0.55, 0.97  # toy per-turn quality, made up


def _validate(thr, turns, hard_share, seed):
    try:
        t, n, h, sd = float(thr), int(turns), float(hard_share), int(seed)
    except (TypeError, ValueError):
        return None
    if not (0.0 <= t <= 1.0 and 0.0 <= h <= 1.0 and 20 <= n <= 20000):
        return None
    return t, n, h, sd


def _turns(n, hard_share, rng):
    hard = rng.random(n) < hard_share
    complexity = np.where(hard, rng.beta(5, 2, n), rng.beta(2, 5, n))
    tool_use = np.clip(complexity + rng.normal(0, 0.15, n), 0, 1)
    return hard, complexity, tool_use


def simulate(threshold=0.6, turns=400, hard_share=0.35, seed=0):
    """Return (message, rows). rows = [policy, cloud turns %, cloud token cost, quality, quality delta]."""
    val = _validate(threshold, turns, hard_share, seed)
    if val is None:
        return ("Invalid input: threshold and hard share 0..1, turns 20..20000.", [])
    thr, n, hs, sd = val
    rng = np.random.default_rng(sd)
    hard, cx, tool = _turns(n, hs, rng)
    tokens = np.where(hard, 1800, 600)
    cloud = np.maximum(cx, 0.8 * tool) >= thr
    q_local = np.where(hard, LOCAL_Q_HARD, LOCAL_Q_EASY)
    q_hybrid = np.where(cloud, CLOUD_Q, q_local)
    base_cost = float(tokens.sum())
    hyb_cost = float(tokens[cloud].sum())
    base_q, hyb_q = 100 * CLOUD_Q, 100 * float(q_hybrid.mean())
    rows = [["Cloud only", "100.0", f"{base_cost:.0f}", f"{base_q:.1f}", "+0.0"],
            ["Hybrid router", f"{100 * cloud.mean():.1f}", f"{hyb_cost:.0f}", f"{hyb_q:.1f}", f"{hyb_q - base_q:+.1f}"]]
    saved = 100 * (1 - hyb_cost / base_cost) if base_cost else 0.0
    msg = (f"Toy model, {n} turns, {100 * hs:.0f}% hard, threshold {thr:.2f}. Routing sends "
           f"{100 * cloud.mean():.1f}% of turns to the cloud and saves {saved:.1f}% of cloud tokens at a quality "
           f"change of {hyb_q - base_q:+.1f} points. Illustration only, not the paper's results.")
    return msg, rows


def sweep(turns=400, hard_share=0.35, seed=0):
    """Rows of [threshold, cloud token savings %, quality change] for thresholds 0.1..0.9."""
    val = _validate(0.5, turns, hard_share, seed)
    if val is None:
        return []
    _, n, hs, sd = val
    out = []
    for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        _, rows = simulate(t, n, hs, sd)
        rng = np.random.default_rng(sd)
        hard, cx, tool = _turns(n, hs, rng)
        tokens = np.where(hard, 1800, 600)
        cloud = np.maximum(cx, 0.8 * tool) >= t
        out.append([f"{t:.1f}", f"{100 * (1 - tokens[cloud].sum() / tokens.sum()):.1f}", rows[1][4]])
    return out
