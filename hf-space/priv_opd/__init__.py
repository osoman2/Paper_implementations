"""
Privileged on-policy distillation for RAG: why a more informed teacher can supervise worse (Tab 60)
Source: Hugging Face Daily Papers · 2026-11-30 · arXiv 2611.36826
Score: 8/10

The paper reports that in on-policy distillation for retrieval-augmented generation, a teacher that sees
privileged information (e.g. the gold evidence) can give less useful supervision than a plain teacher,
because the student is updated on its OWN sampled tokens, where the teacher's informed predictions no
longer line up with the student's prefix. Aligning the supervised answer sequence is critical.

This demo is an ILLUSTRATION with a toy tabular student (numpy). It is not the paper's models, data or
training recipe; it only shows how prefix misalignment can erode the benefit of privileged information.
"""

from __future__ import annotations

import numpy as np

FINDINGS = [
    {"name": "On-policy distillation trains on the student's own tokens",
     "body": "The student samples an answer, and the teacher scores every position of that sample. "
             "Supervision therefore depends on how well the teacher handles prefixes it would not have written."},
    {"name": "A privileged teacher is sharp only on the gold prefix",
     "body": "A teacher that sees the gold evidence is confident about the gold answer. Once the student's prefix "
             "diverges from it, the teacher's confident tokens no longer match what should follow that prefix."},
    {"name": "Alignment of the answer sequence matters",
     "body": "The paper finds that aligning the supervised answer sequence is critical. In the toy below this is "
             "modelled as supervising each position against the gold continuation instead of the student's diverged prefix."},
    {"name": "Illustration only",
     "body": "All numbers in this tab come from a toy tabular student, not from the paper's models or benchmarks. "
             "The toy shows the cost of supervising on a diverged prefix; it does not reproduce the paper's ranking of "
             "privileged versus plain teachers."},
]

IMPL_PATTERNS = [
    {"name": "On-policy token supervision",
     "description": "Sample from the student, then pull each position toward the teacher distribution given that prefix.",
     "code": "def opd_step(theta, teacher_probs, sample, lr):\n    # theta: (L, V) logits; teacher_probs: (L, V)\n    for i in range(len(sample)):\n        p = softmax(theta[i])\n        theta[i] += lr * (teacher_probs[i] - p)\n    return theta"},
    {"name": "Aligned answer sequence",
     "description": "Condition the privileged teacher on the gold prefix and supervise on that aligned sequence.",
     "code": "def teacher_probs_aligned(gold, V, sharp):\n    q = np.full((len(gold), V), (1 - sharp) / (V - 1))\n    q[np.arange(len(gold)), gold] = sharp\n    return q"},
]

MODES = ("Plain teacher", "Privileged teacher (misaligned prefix)", "Privileged teacher (aligned sequence)")


def _validate(length, vocab, steps, sharp, base, seed):
    try:
        L, V, T, s, b, sd = int(length), int(vocab), int(steps), float(sharp), float(base), int(seed)
    except (TypeError, ValueError):
        return None
    if not (2 <= L <= 32 and 3 <= V <= 64 and 10 <= T <= 5000 and 0.0 < b < 1.0 and 0.0 < s < 1.0):
        return None
    return L, V, T, s, b, sd


def _softmax(x):
    z = np.exp(x - x.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def _dist(V, gold_tok, mass):
    q = np.full(V, (1.0 - mass) / (V - 1))
    q[gold_tok] = mass
    return q


def run(mode, length=8, vocab=12, steps=300, sharp=0.95, base=0.45, seed=0):
    """Train a toy student and return a list of (step, exact_match_rate, mean_token_accuracy)."""
    v = _validate(length, vocab, steps, sharp, base, seed)
    if v is None or mode not in MODES:
        return None
    L, V, T, s, b, sd = v
    rng = np.random.default_rng(sd)
    gold = rng.integers(0, V, size=L)
    theta = np.zeros((L, V))
    lr = 0.5
    rows = []
    every = max(1, T // 10)
    for step in range(1, T + 1):
        p = _softmax(theta)
        sample = np.array([rng.choice(V, p=p[i]) for i in range(L)])
        diverged = False
        for i in range(L):
            if mode == MODES[0]:
                q = _dist(V, gold[i], b)          # plain teacher: moderate, prefix-independent
            elif mode == MODES[1]:
                # privileged teacher is sharp only on the gold prefix; once the student's prefix diverges it
                # keeps being confident but about the student's own token (supervision no longer tied to gold)
                q = _dist(V, sample[i] if diverged else gold[i], s)
            else:
                q = _dist(V, gold[i], s)          # aligned: gold prefix for every position
            theta[i] += lr * (q - p[i])
            if sample[i] != gold[i]:
                diverged = True
        if step % every == 0 or step == T:
            pp = _softmax(theta)
            greedy = pp.argmax(axis=1)
            acc = float((greedy == gold).mean())
            em = float(np.prod(pp[np.arange(L), gold]))
            rows.append([step, round(em, 4), round(acc, 3)])
    return rows


def compare(length=8, vocab=12, steps=300, sharp=0.95, base=0.45, seed=0):
    """Return (markdown, rows) comparing the three supervision modes."""
    v = _validate(length, vocab, steps, sharp, base, seed)
    if v is None:
        return ("Enter values in range: length 2-32, vocab 3-64, steps 10-5000, 0 < sharpness < 1, 0 < plain-teacher mass < 1.", [])
    table = []
    finals = {}
    for m in MODES:
        res = run(m, *v[:2], v[2], v[3], v[4], v[5])
        finals[m] = res[-1]
        for r in res:
            table.append([m, r[0], r[1], r[2]])
    best = max(finals, key=lambda k: finals[k][1])
    md = (f"**Illustration only (toy tabular student, not the paper's models).** After {v[2]} steps, "
          f"P(gold sequence): " + "; ".join(f"{k} = {finals[k][1]}" for k in MODES) +
          f". Best here: **{best}**.")
    return md, table
