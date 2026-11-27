"""Calibrare: calculeaza o data matricea de scoruri test x train pentru o
metoda, apoi testeaza instant mai multe reguli de decizie pentru a gasi cea
mai buna acuratete. Salveaza matricele in .npy pentru reutilizare."""
import os, sys, time
import numpy as np, cv2
from collections import defaultdict
import part2_classification as base
import part2_improved as imp

METHOD = sys.argv[1] if len(sys.argv) > 1 else "SIFT"
MAXDIM = int(sys.argv[2]) if len(sys.argv) > 2 else 500
RATIO = 0.75
CACHE = f"output/cache_{METHOD}_{MAXDIM}.npz"
os.makedirs("output", exist_ok=True)

train_items = base.load_split("dataset", "train", MAXDIM)
test_items = base.load_split("dataset", "test", MAXDIM)
labels = sorted({l for _, l, _ in train_items})
lab_idx = {l: i for i, l in enumerate(labels)}
y_true = np.array([lab_idx[l] for _, l, _ in test_items])
train_lab = np.array([lab_idx[l] for _, l, _ in train_items])

if os.path.exists(CACHE):
    d = np.load(CACHE)
    G, INL = d["G"], d["INL"]
    print("Loaded cache", CACHE)
else:
    train_data, norm = imp.compute_with_kp(train_items, METHOD)
    test_data, _ = imp.compute_with_kp(test_items, METHOD)
    nT, nR = len(test_data), len(train_data)
    G = np.zeros((nT, nR)); INL = np.zeros((nT, nR))
    t0 = time.time()
    for i, td in enumerate(test_data):
        for j, tr in enumerate(train_data):
            gm = imp.good_matches(td["desc"], tr["desc"], norm, RATIO)
            G[i, j] = len(gm)
            INL[i, j] = imp.ransac_inliers(td["kp"], tr["kp"], gm) if gm else 0
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{nT}  ({time.time()-t0:.0f}s)")
    np.savez(CACHE, G=G, INL=INL)
    print("Saved cache", CACHE)

counts = np.array([(train_lab == c).sum() for c in range(len(labels))])
print("train per class:", dict(zip(labels, counts)))


def acc(pred):
    return (pred == y_true).mean()


def rule_single_max(S):
    return S.argmax(1).astype(int)  # label of best single train image
    # convert below


def pred_from_trainidx(idx):
    return train_lab[idx]


def rule_best_train(S):
    return train_lab[S.argmax(1)]


def rule_classmax(S):
    # per-class max score, pick class
    out = np.zeros(len(S), int)
    for i in range(len(S)):
        best = [-1] * len(labels)
        for c in range(len(labels)):
            m = S[i][train_lab == c]
            best[c] = m.max() if len(m) else -1
        out[i] = int(np.argmax(best))
    return out


def rule_classmean_topm(S, m=5):
    out = np.zeros(len(S), int)
    for i in range(len(S)):
        sc = [0.0] * len(labels)
        for c in range(len(labels)):
            v = np.sort(S[i][train_lab == c])[::-1][:m]
            sc[c] = v.mean() if len(v) else 0
        out[i] = int(np.argmax(sc))
    return out


def rule_topk_vote(S, k=7, weighted=False):
    out = np.zeros(len(S), int)
    for i in range(len(S)):
        order = np.argsort(S[i])[::-1][:k]
        v = defaultdict(float)
        for j in order:
            v[train_lab[j]] += S[i, j] if weighted else 1
        out[i] = int(max(v, key=v.get))
    return out


print(f"\n==== {METHOD} ====")
print("best-train  G  :", round(acc(rule_best_train(G)), 4))
print("best-train  INL:", round(acc(rule_best_train(INL)), 4))
print("class-max   G  :", round(acc(rule_classmax(G)), 4))
print("class-max   INL:", round(acc(rule_classmax(INL)), 4))
for m in (3, 5, 10):
    print(f"classmean-top{m} G  :", round(acc(rule_classmean_topm(G, m)), 4))
    print(f"classmean-top{m} INL:", round(acc(rule_classmean_topm(INL, m)), 4))
for k in (3, 5, 7, 11):
    print(f"topk{k} vote    G  :", round(acc(rule_topk_vote(G, k)), 4),
          "| weighted:", round(acc(rule_topk_vote(G, k, True)), 4))
    print(f"topk{k} vote    INL:", round(acc(rule_topk_vote(INL, k)), 4),
          "| weighted:", round(acc(rule_topk_vote(INL, k, True)), 4))
