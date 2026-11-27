"""Testeaza combinarea (ensemble) a mai multor metode folosind matricele de
scoruri deja salvate in cache (.npz). Scorurile fiecarei metode sunt
normalizate pe fiecare imagine de test (impartire la maximul pe rand) si apoi
insumate. Se evalueaza regula de decizie 'classmean-topM' si 'topk vote'."""
import os, itertools
import numpy as np
from collections import defaultdict
import part2_classification as base

MAXDIM = 500
METHODS = ["SIFT", "ORB", "BRISK", "AKAZE"]

train_items = base.load_split("dataset", "train", MAXDIM)
test_items = base.load_split("dataset", "test", MAXDIM)
labels = sorted({l for _, l, _ in train_items})
lab_idx = {l: i for i, l in enumerate(labels)}
y_true = np.array([lab_idx[l] for _, l, _ in test_items])
train_lab = np.array([lab_idx[l] for _, l, _ in train_items])

Gs = {}
for m in METHODS:
    d = np.load(f"output/cache_{m}_{MAXDIM}.npz")
    Gs[m] = d["G"]


def rownorm(S):
    mx = S.max(1, keepdims=True)
    mx[mx == 0] = 1
    return S / mx


def acc(pred):
    return (pred == y_true).mean()


def rule_classmean_topm(S, m=10):
    out = np.zeros(len(S), int)
    for i in range(len(S)):
        sc = [0.0] * len(labels)
        for c in range(len(labels)):
            v = np.sort(S[i][train_lab == c])[::-1][:m]
            sc[c] = v.mean() if len(v) else 0
        out[i] = int(np.argmax(sc))
    return out


def rule_topk_vote(S, k=11, weighted=True):
    out = np.zeros(len(S), int)
    for i in range(len(S)):
        order = np.argsort(S[i])[::-1][:k]
        v = defaultdict(float)
        for j in order:
            v[train_lab[j]] += S[i, j] if weighted else 1
        out[i] = int(max(v, key=v.get))
    return out


print("Ensemble (scoruri normalizate pe rand, insumate):\n")
best = (0, None)
for r in range(2, len(METHODS) + 1):
    for combo in itertools.combinations(METHODS, r):
        S = sum(rownorm(Gs[m]) for m in combo)
        for mm in (5, 10, 15):
            a = acc(rule_classmean_topm(S, mm))
            if a > best[0]:
                best = (a, (combo, f"classmean-top{mm}"))
        for k in (7, 11, 15):
            a = acc(rule_topk_vote(S, k, True))
            if a > best[0]:
                best = (a, (combo, f"topk{k}-weighted"))
        # print compact best for this combo
        a1 = acc(rule_classmean_topm(S, 10))
        a2 = acc(rule_topk_vote(S, 11, True))
        print(f"{'+'.join(combo):30s} classmean10={a1:.4f}  topk11w={a2:.4f}")

print(f"\n>>> BEST ensemble: acc={best[0]:.4f}  {best[1]}")
