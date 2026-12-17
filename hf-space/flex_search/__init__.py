"""
FLEx: why failed attempts help test-time search only when you extrapolate away from them (Tab 64)
Source: Hugging Face Daily Papers · 2026-12-15 · arXiv 2612.21487
Score: 8/10

The paper ("Thanks for Failing: Better Test-Time Search from Wrong Attempts") observes that independent sampling
is diverse but ignores earlier failures, while sequential sampling uses failures but loses diversity and can get
stuck in a flawed line of reasoning. Failure Logit Extrapolation (FLEx) is a training-free contrastive decoding
step that extrapolates the difference between token-level logits from the two modes.

This demo is an ILLUSTRATION: a toy categorical "answer" model in numpy, not the paper's models, benchmarks or
exact formula. It shows only the qualitative trade-off between the three sampling modes.
"""

from __future__ import annotations

import numpy as np

FINDINGS = [
    {"name": "Two primitives with opposite strengths",
     "body": "Independent sampling draws every attempt from the same context, so answers stay diverse but "
             "failures are never used. Sequential sampling conditions on earlier failed attempts, but its "
             "answers collapse toward a few variants and can stay stuck in a flawed line of reasoning."},
    {"name": "FLEx: extrapolate the logit difference",
     "body": "FLEx is training-free. At each decoding step it takes the logits from independent sampling and "
             "from sequential sampling (context with failed attempts) and extrapolates their difference, "
             "a contrastive decoding step. The paper's exact formula is not reproduced here."},
    {"name": "Reported results",
     "body": "Across six math, coding and instruction-following benchmarks and eight models (4B to 235B), "
             "solve@8 improves by 3.3 points over independent sampling and 11.5 points over sequential sampling "
             "on average. The share of unique answers on four math benchmarks rises by 5.9 points. Gains grow "
             "with more failed attempts kept in context and with a larger sampling budget."},
    {"name": "Illustration only",
     "body": "The simulator below is a toy answer-distribution model with made-up penalties. Its extrapolation "
             "rule (move away from the logits of repeating the failed attempts) is this demo's assumption; it is "
             "not the paper's data, models or exact formula."},
]

IMPL_PATTERNS = [
    {"name": "Logit extrapolation step",
     "description": "Combine two logit vectors per decoding step; alpha = 0 recovers sequential sampling.",
     "code": "def flex_logits(z_ref, z_seq, alpha):\n    # extrapolate the logit difference between two sampling modes (toy rule)\n    return z_seq + alpha * (z_seq - z_ref)"},
    {"name": "solve@k estimate",
     "description": "Draw k attempts per problem and count the problem solved if any attempt is correct.",
     "code": "def solve_at_k(sample_fn, is_correct, k, n_problems):\n    solved = 0\n    for p in range(n_problems):\n        solved += any(is_correct(p, sample_fn(p)) for _ in range(k))\n    return solved / n_problems"},
]

MODES = ["Independent", "Sequential", "FLEx"]
_K = 12  # candidate answers; index 0 is correct


def _validate(margin, stuck, alpha, n_fail, trials, seed, hint=0.5):
    try:
        m, s, a = float(margin), float(stuck), float(alpha)
        nf, t, sd = int(n_fail), int(trials), int(seed)
        h = float(hint)
    except (TypeError, ValueError):
        return None
    if not (-3.0 <= m <= 3.0 and 0.0 <= s <= 6.0 and 0.0 <= a <= 3.0 and 0 <= nf <= 6 and 20 <= t <= 5000 and 0.0 <= h <= 3.0):
        return None
    return m, s, a, nf, t, sd, h


def _softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def _logits(margin, stuck, alpha, n_fail, rng, hint):
    """Return (independent, sequential, flex) logits over _K answers for one toy problem."""
    z_ind = rng.normal(scale=0.5, size=_K)
    z_ind[0] += margin  # the correct answer's edge; negative = a hard problem
    z_seq = z_ind.copy()
    wrong = np.arange(1, _K)
    anchor_idx = 0
    failed = rng.choice(wrong, size=min(n_fail, _K - 1), replace=False) if n_fail else np.array([], dtype=int)
    z_seq[failed] -= 2.0  # failed answers are no longer repeated
    if n_fail:
        # sequential sampling anchors on one flawed variant of the failures (loss of diversity)
        z_seq[0] += hint  # what the failed attempts reveal about the problem
        anchor = int(failed[0])
        neighbour = 1 + (anchor % (_K - 1))
        anchor_idx = neighbour if neighbour != anchor else (anchor % (_K - 1)) + 1
        z_seq[anchor_idx] += stuck
    # toy "failure logits": what the model would emit if it just repeated the failed lines of attempt
    z_fail = z_ind.copy()
    if n_fail:
        z_fail[failed] += 1.0
        z_fail[anchor_idx] += stuck
    z_flex = z_seq + alpha * (z_seq - z_fail)
    return z_ind, z_seq, z_flex


def simulate(margin=-0.5, stuck=3.0, alpha=0.7, n_fail=3, trials=400, seed=0, hint=0.5):
    """Return (message, rows). rows = [mode, solve@1 %, solve@8 %, unique answers per 8 attempts]."""
    val = _validate(margin, stuck, alpha, n_fail, trials, seed, hint)
    if val is None:
        return ("Invalid input: margin -3..3, stuck bias 0..6, alpha 0..3, failed attempts 0..6, hint 0..3, "
                "problems 20..5000.", [])
    m, s, a, nf, t, sd, h = val
    rng = np.random.default_rng(sd)
    hit1 = np.zeros(3)
    hit8 = np.zeros(3)
    uniq = np.zeros(3)
    for _ in range(t):
        zs = _logits(m, s, a, nf, rng, h)
        for i, z in enumerate(zs):
            p = _softmax(z)
            draws = rng.choice(_K, size=8, p=p)
            hit1[i] += draws[0] == 0
            hit8[i] += bool((draws == 0).any())
            uniq[i] += len(set(draws.tolist()))
    rows = [[MODES[i], f"{100 * hit1[i] / t:.1f}", f"{100 * hit8[i] / t:.1f}", f"{uniq[i] / t:.2f}"]
            for i in range(3)]
    msg = (f"Toy model, {t} problems, correct-answer margin {m:.1f}, flawed-anchor bias {s:.1f}, "
           f"{nf} failed attempts in context, failure hint {h:.1f}, alpha {a:.1f}. Compare solve@8 and unique answers across modes. "
           f"Illustration only, not the paper's results.")
    return msg, rows
