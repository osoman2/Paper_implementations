"""
3DGameAgentBench: why the request history, not the latest request, decides what to test (Tab 67)
Source: Hugging Face Daily Papers · 2026-12-25 · arXiv 2612.41291
Score: 8/10

3DGameAgentBench follows 65 browser-based 3D games through 529 user requests. Users add requirements and
revise or withdraw earlier ones. Testing only the latest request can miss a broken feature; reusing every
earlier test can penalize a change the user asked for. The benchmark lets the request history decide which
behaviors to test and what each test should expect.

This demo is an ILLUSTRATION: a toy request history and a toy build model, not the benchmark or its results.
"""

from __future__ import annotations

import numpy as np

FINDINGS = [
    {"name": "The problem",
     "body": "Over a multi-turn dialogue a user adds requirements and revises or withdraws earlier ones. "
             "A test suite tied only to the latest request can miss a feature that broke earlier."},
    {"name": "The opposite mistake",
     "body": "Reusing every earlier test penalizes an agent for a change the user requested, for example a "
             "withdrawn feature or a revised value that the old test still expects."},
    {"name": "The benchmark's answer",
     "body": "For each saved build, the request history determines which behaviors to test and what each "
             "test should expect. The paper covers 65 browser-based 3D games and 529 user requests, ranks "
             "agents on the delivered games, and replays selected tests across builds."},
    {"name": "Illustration only",
     "body": "The simulator below uses a made-up game with numbered features and a made-up agent that "
             "sometimes breaks an earlier feature. It shows why the three test policies disagree; it does "
             "not reproduce the paper's games, agents or numbers."},
]

IMPL_PATTERNS = [
    {"name": "Replay the history into expectations",
     "description": "Fold the request log into the set of live behaviors and their expected values.",
     "code": "def expected(history):\n    spec = {}\n    for op, feat, val in history:\n        if op in ('add', 'revise'):\n            spec[feat] = val\n        elif op == 'withdraw':\n            spec.pop(feat, None)\n    return spec"},
    {"name": "Grade a build against the folded spec",
     "description": "Test every live behavior with its current expectation; ignore withdrawn ones.",
     "code": "def grade(build, spec):\n    failed = [f for f, v in spec.items() if build.get(f) != v]\n    return 1 - len(failed) / max(len(spec), 1), failed"},
]


def _validate(requests, p_break, seed):
    try:
        n, p, sd = int(requests), float(p_break), int(seed)
    except (TypeError, ValueError):
        return None
    if not (5 <= n <= 500 and 0.0 <= p <= 1.0):
        return None
    return n, p, sd


def _history(n, rng):
    """Toy request log of (op, feature, value). Features are f0, f1, ..."""
    hist, live, nxt = [], {}, 0
    for _ in range(n):
        r = rng.random()
        if r < 0.55 or not live:
            hist.append(("add", f"f{nxt}", 1)); live[f"f{nxt}"] = 1; nxt += 1
        elif r < 0.80:
            f = sorted(live)[int(rng.integers(len(live)))]
            live[f] += 1; hist.append(("revise", f, live[f]))
        else:
            f = sorted(live)[int(rng.integers(len(live)))]
            del live[f]; hist.append(("withdraw", f, 0))
    return hist


def simulate(requests=40, p_break=0.05, seed=0):
    """Return (message, rows). rows = [policy, wrong verdicts, missed breaks, false failures, accuracy %]."""
    val = _validate(requests, p_break, seed)
    if val is None:
        return "Invalid input: requests 5..500, break probability 0..1.", []
    n, p, sd = val
    rng = np.random.default_rng(sd)
    hist = _history(n, rng)
    build, spec, seen_tests = {}, {}, {}   # seen_tests: every feature->value ever tested before
    stats = {k: [0, 0, 0] for k in ("latest", "all", "history")}  # missed, false, checks
    for op, feat, val_ in hist:
        # The toy agent applies the request, then may break one earlier live feature.
        if op in ("add", "revise"):
            build[feat] = val_
        else:
            build.pop(feat, None)
        others = [f for f in spec if f != feat]
        if others and rng.random() < p:
            victim = others[int(rng.integers(len(others)))]
            build[victim] = -1
        if op in ("add", "revise"):
            spec[feat] = val_
        else:
            spec.pop(feat, None)
        seen_tests.setdefault(feat, val_)  # the first expectation ever written for this feature
        truth_fail = {f for f, v in spec.items() if build.get(f) != v}
        # Policy 1: test only the request just made.
        latest_fail = {f for f in ([feat] if feat in spec else []) if build.get(f) != spec[f]}
        # Policy 2: re-run every test ever written, with its old expectation.
        old_exp = dict(seen_tests)
        all_fail = {f for f, v in old_exp.items() if build.get(f) != v}
        # Policy 3: history-derived spec.
        hist_fail = set(truth_fail)
        for key, fails in (("latest", latest_fail), ("all", all_fail), ("history", hist_fail)):
            stats[key][0] += len(truth_fail - fails)
            stats[key][1] += len(fails - truth_fail)
            stats[key][2] += max(len(spec | {f: 0 for f in fails}), 1)
    names = {"latest": "Latest request only", "all": "Reuse every earlier test", "history": "History-derived spec"}
    rows = []
    for key in ("latest", "all", "history"):
        m, f, c = stats[key]
        rows.append([names[key], str(m + f), str(m), str(f), f"{100 * max(0.0, 1 - (m + f) / c):.1f}"])
    msg = (f"Toy model, {n} requests, break probability {p:.2f}. The history-derived spec matches the true "
           f"state of the build by construction; the other two policies make {rows[0][1]} and {rows[1][1]} "
           f"wrong verdicts. Illustration only, not the paper's results.")
    return msg, rows


def show_history(requests=12, seed=0):
    """Rows of [step, operation, feature, value, live features after the step]."""
    val = _validate(requests, 0.0, seed)
    if val is None:
        return []
    n, _, sd = val
    rng = np.random.default_rng(sd)
    live, rows = {}, []
    for i, (op, f, v) in enumerate(_history(n, rng), 1):
        if op == "withdraw":
            live.pop(f, None)
        else:
            live[f] = v
        rows.append([str(i), op, f, str(v), ", ".join(f"{k}={x}" for k, x in sorted(live.items()))])
    return rows
