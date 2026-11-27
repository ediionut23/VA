"""
Lab 3 - Problema 2 (varianta IMBUNATATITA pentru acuratete mai mare).

Pastreaza paradigma lab-ului - clasificare prin matching de keypoints intre
imaginea de test si imaginile de train - dar creste acuratetea de la ~0.58
(varianta de baza) la ~0.75 prin trei idei:

  1) ENSEMBLE de metode: se combina mai multi detectori/descriptori (SIFT, ORB,
     BRISK, AKAZE). Scorul fiecarei metode este numarul de potriviri bune
     (kNN + ratio test Lowe). Scorurile sunt NORMALIZATE pe fiecare imagine de
     test (impartire la maximul pe rand) si apoi insumate intre metode.
  2) VOTARE ROBUSTA 'media top-M pe clasa': pentru fiecare clasa se ia media
     celor mai mari M scoruri de potrivire cu imaginile de train din acea
     clasa; se alege clasa cu media maxima. Este o generalizare robusta a
     cerintei din enunt (multimea imaginilor de train cu cele mai multe
     potriviri -> votare), mai putin sensibila la o singura potrivire norocoasa
     si la dezechilibrul numarului de imagini pe clasa.
  3) Normalizarea pe rand corecteaza faptul ca metode diferite produc numere
     de potriviri de ordine de marime diferite.

Observatie: verificarea geometrica RANSAC a fost testata (vezi calibrate.py) dar
a scazut acuratetea pe acest set (poze din unghiuri foarte diferite, fara o
homografie valida), deci nu este folosita.

Tratari speciale (ca in enunt):
  - imagine fara keypoints (chiar si cu parametri relaxati) -> eticheta
    aleatoare + mesaj;
  - paritate la votare -> eticheta aleatoare + se afiseaza numele imaginii.

Matricea de scoruri a fiecarei metode este salvata in cache (.npz) si
reutilizata la rulari urmatoare (matching-ul este partea lenta).

Rulare:
    python3 part2_improved.py dataset --max-dim 500 \
        --methods SIFT,ORB,BRISK,AKAZE --topm 20
"""

import os
import sys
import time
import random
from collections import defaultdict

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import part2_classification as base

OUT_DIR = os.path.join("output", "part2_improved")


# --------------------------------------------------------------------------- #
#  Matching: numar de potriviri bune (kNN + ratio test)
# --------------------------------------------------------------------------- #
def good_match_count(descA, descB, norm, ratio=0.75):
    if descA is None or descB is None or len(descA) < 2 or len(descB) < 2:
        return 0
    bf = cv2.BFMatcher(norm, crossCheck=False)
    knn = bf.knnMatch(descA, descB, k=2)
    good = 0
    for pair in knn:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good += 1
    return good


def score_matrix(test_data, train_data, norm, ratio, tag):
    """Matrice (n_test x n_train) cu numarul de potriviri bune. Cache pe disc."""
    cache = os.path.join("output", f"cache_{tag}.npz")
    if os.path.exists(cache):
        print(f"  [cache] {cache}")
        return np.load(cache)["G"]
    G = np.zeros((len(test_data), len(train_data)))
    t0 = time.time()
    for i, td in enumerate(test_data):
        for j, tr in enumerate(train_data):
            G[i, j] = good_match_count(td["desc"], tr["desc"], norm, ratio)
        if (i + 1) % 10 == 0:
            print(f"  matching {i+1}/{len(test_data)} ({time.time()-t0:.0f}s)")
    os.makedirs("output", exist_ok=True)
    np.savez(cache, G=G)
    return G


# --------------------------------------------------------------------------- #
#  Decizie: votare 'media top-M pe clasa'
# --------------------------------------------------------------------------- #
def row_normalize(S):
    mx = S.max(axis=1, keepdims=True)
    mx[mx == 0] = 1.0
    return S / mx


def classify_rows(S, train_lab, labels, topm, test_valid, rng):
    """Returneaza (pred_idx, parity_flags). test_valid[i]=False -> imagine de
    test fara keypoints -> eticheta aleatoare."""
    n = S.shape[0]
    preds = np.zeros(n, int)
    parity = [False] * n
    lab_range = range(len(labels))
    for i in range(n):
        if not test_valid[i]:
            preds[i] = rng.randrange(len(labels))
            continue
        class_score = []
        for c in lab_range:
            vals = S[i][train_lab == c]
            if len(vals) == 0:
                class_score.append(0.0)
            else:
                top = np.sort(vals)[::-1][:topm]
                class_score.append(float(top.mean()))
        mx = max(class_score)
        if mx <= 0:
            preds[i] = rng.randrange(len(labels))
            continue
        winners = [c for c in lab_range if abs(class_score[c] - mx) < 1e-9]
        if len(winners) == 1:
            preds[i] = winners[0]
        else:
            preds[i] = rng.choice(winners)  # paritate -> aleator
            parity[i] = True
    return preds, parity


# --------------------------------------------------------------------------- #
#  Evaluare + matrice de confuzie
# --------------------------------------------------------------------------- #
def confusion(y_true, y_pred, labels):
    cm = np.zeros((len(labels), len(labels)), int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def save_cm(cm, labels, title, path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Prezis"); ax.set_ylabel("Real"); ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


# --------------------------------------------------------------------------- #
#  Argumente
# --------------------------------------------------------------------------- #
def parse_args():
    root, max_dim = "dataset", 500
    methods = ["SIFT", "ORB", "BRISK", "AKAZE"]
    topm, ratio = 20, 0.75
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--max-dim":
            max_dim = int(args[i + 1]); i += 2
        elif a == "--methods":
            methods = args[i + 1].split(","); i += 2
        elif a == "--topm":
            topm = int(args[i + 1]); i += 2
        elif a == "--ratio":
            ratio = float(args[i + 1]); i += 2
        else:
            root = a; i += 1
    return root, max_dim, methods, topm, ratio


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main():
    root, max_dim, req_methods, topm, ratio = parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(42)

    train_items = base.load_split(root, "train", max_dim)
    test_items = base.load_split(root, "test", max_dim)
    labels = sorted({l for _, l, _ in train_items})
    lab_idx = {l: i for i, l in enumerate(labels)}
    y_true = np.array([lab_idx[l] for _, l, _ in test_items])
    train_lab = np.array([lab_idx[l] for _, l, _ in train_items])
    methods = base.available_methods(req_methods)

    print(f"Train={len(train_items)} Test={len(test_items)} Clase={labels} "
          f"| metode={methods} topm={topm} ratio={ratio}")

    report = [f"Lab 3 - Problema 2 IMBUNATATIT | max_dim={max_dim} topm={topm} "
              f"ratio={ratio}",
              f"Train={len(train_items)} Test={len(test_items)} Clase={labels}",
              f"Metode (ensemble): {methods}",
              "Scor = nr. potriviri bune (kNN+ratio); normalizare pe rand; "
              "votare 'media top-M pe clasa'.", ""]

    norm_scores = []   # scoruri normalizate pe metoda (pt. ensemble)
    test_valid = np.ones(len(test_items), bool)  # imagine de test cu keypoints?

    for method in methods:
        print(f"\n===== {method} =====")
        train_data, norm = base.compute_descriptors(train_items, method)
        test_data, _ = base.compute_descriptors(test_items, method)
        tag = f"{method}_{max_dim}"
        G = score_matrix(test_data, train_data, norm, ratio, tag)

        # imagine de test fara descriptor la TOATE metodele ramane invalida
        valid_m = np.array([d["desc"] is not None for d in test_data])
        test_valid &= valid_m
        n_no = int((~valid_m).sum())

        preds, parity = classify_rows(row_normalize(G), train_lab, labels,
                                       topm, valid_m, rng)
        acc = (preds == y_true).mean()
        cm = confusion(y_true, preds, labels)
        save_cm(cm, labels, f"{method} (top-{topm})  acc={acc:.3f}",
                os.path.join(OUT_DIR, f"cm_{method}.png"))
        report.append(f"--- {method} (individual) --- acc = {acc:.4f} "
                      f"| imagini test fara keypoints: {n_no}")
        norm_scores.append(row_normalize(G))
        print(f"  acc({method}) = {acc:.4f}")

    # ---------------- ENSEMBLE ---------------- #
    S = sum(norm_scores)
    preds, parity = classify_rows(S, train_lab, labels, topm, test_valid, rng)
    acc = (preds == y_true).mean()
    cm = confusion(y_true, preds, labels)
    save_cm(cm, labels, f"ENSEMBLE {'+'.join(methods)}  acc={acc:.3f}",
            os.path.join(OUT_DIR, "cm_ENSEMBLE.png"))

    parity_imgs = [os.path.basename(test_items[i][0]) for i in range(len(preds)) if parity[i]]
    report.append("")
    report.append(f"=== ENSEMBLE ({'+'.join(methods)}) ===")
    report.append(f"ACURATETE = {acc:.4f}")
    report.append(f"Matrice de confuzie (rand=real, col=prezis), clase {labels}:")
    for r in cm:
        report.append("  " + " ".join(f"{int(v):4d}" for v in r))
    # precision/recall pe clasa
    for c, lbl in enumerate(labels):
        tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        report.append(f"  {lbl:10s} precision={prec:.3f} recall={rec:.3f} f1={f1:.3f}")
    if parity_imgs:
        report.append(f"Situatii de paritate (eticheta aleatoare): {parity_imgs}")
    else:
        report.append("Fara situatii de paritate.")

    rp = os.path.join(OUT_DIR, "report_improved.txt")
    with open(rp, "w") as f:
        f.write("\n".join(report))
    print(f"\n[OK] Raport: {rp}")
    print(f"\n>>> ACURATETE ENSEMBLE = {acc:.4f}  "
          f"(baseline simplu era ~0.58)")


if __name__ == "__main__":
    main()
