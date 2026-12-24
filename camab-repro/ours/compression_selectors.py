"""实验 B 的上下文选择器（纯 Python / numpy，无模型依赖，可单测）。"""
import math
import re
from collections import Counter

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text):
    return _TOKEN_RE.findall(text.lower())


def bm25_scores(segments, question, k1=1.5, b=0.75):
    """Okapi BM25：question 作为 query（词面模型），每个 segment 作为 document。"""
    docs = [_tokens(s) for s in segments]
    q = _tokens(question)
    n = len(docs)
    avgdl = sum(len(d) for d in docs) / max(n, 1)
    df = Counter()
    for d in docs:
        for t in set(d):
            df[t] += 1
    scores = np.zeros(n, dtype=float)
    for i, d in enumerate(docs):
        if not d:
            continue
        tf = Counter(d)
        dl = len(d)
        s = 0.0
        for t in q:
            if t not in tf:
                continue
            idf = math.log((n - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
            f = tf[t]
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl))
        scores[i] = s
    return scores


def num_to_keep(n, p):
    return max(1, min(n, int(math.ceil(p * n))))


def top_p_indices(scores, p):
    """按分数降序取 ceil(p*n) 个 index，返回按原文顺序（升序）排列的 index 列表。"""
    scores = np.asarray(scores, dtype=float)
    k = num_to_keep(len(scores), p)
    order = np.argsort(-scores, kind='stable')[:k]
    return sorted(int(i) for i in order)


def positive_indices(scores):
    """保留所有 score > 0 的段；若全 <= 0 则取 argmax 一个段。"""
    scores = np.asarray(scores, dtype=float)
    idx = [i for i in range(len(scores)) if scores[i] > 0]
    if not idx:
        idx = [int(np.argmax(scores))]
    return sorted(idx)


def random_indices(n, p, seed):
    k = num_to_keep(n, p)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=k, replace=False)
    return sorted(int(i) for i in idx)


def oracle_indices(supporting_facts_indices, n):
    """只保留 gold supporting facts 句子；若为空则退回全上下文。"""
    idx = sorted(set(int(i) for i in supporting_facts_indices if 0 <= int(i) < n))
    if not idx:
        idx = list(range(n))
    return idx
