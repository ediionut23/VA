"""
Lab 3 - Vedere Artificiala
Problema 2: Clasificare pe baza de keypoints matching.

Dataset: imagini din 3 locatii din Iasi (BCU, BVD_COPOU, UAIC), impartite in
train/ si test/.

Pasi rezolvati:
  a) Pentru toate imaginile se calculeaza keypoints + descriptori (mai multe
     metode de detectie).
  b) Pentru fiecare imagine din test se face matching cu toate imaginile din
     train (ambele proceduri OpenCV: Brute-Force si kNN).
  c) Se determina multimea imaginilor de train cu numar MAXIM de potriviri cu
     imaginea de test.
  d) Daca multimea are o singura imagine -> aceasta da eticheta. Daca are mai
     multe -> votare dupa eticheta (locatie). In caz de paritate -> eticheta
     aleatoare (se afiseaza numele imaginii de test cu paritate).
  e) Se calculeaza acuratetea clasificarii si matricea de confuzie.

Observatii implementate:
  - Se testeaza mai multe metode de detectie si ambele proceduri de matching.
  - Daca o metoda nu gaseste niciun keypoint pe o imagine, se relaxeaza
     parametrii; daca tot nu se poate, se afiseaza mesaj si se continua.
     O imagine de test fara keypoints primeste eticheta aleatoare.

Rulare:
    python3 part2_classification.py [cale_dataset] [--max-dim N] [--methods SIFT,ORB]
Implicit dataset = ./dataset, max-dim = 480.
"""

import os
import sys
import glob
import random
from collections import Counter, defaultdict

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
    HAVE_SK = True
except Exception:
    HAVE_SK = False


OUT_DIR = os.path.join("output", "part2")
IMG_EXT = ("*.jpg", "*.JPG", "*.jpeg", "*.JPEG", "*.png", "*.PNG")


# --------------------------------------------------------------------------- #
#  Detectori
# --------------------------------------------------------------------------- #
def feat_create(name, **kwargs):
    """Rezolva <name>_create din cv2 sau din cv2.xfeatures2d (OpenCV 5 a mutat
    BRISK/AKAZE/KAZE/SURF in xfeatures2d)."""
    fn = f"{name}_create"
    if hasattr(cv2, fn):
        return getattr(cv2, fn)(**kwargs)
    if hasattr(cv2, "xfeatures2d") and hasattr(cv2.xfeatures2d, fn):
        return getattr(cv2.xfeatures2d, fn)(**kwargs)
    raise AttributeError(f"{fn} indisponibil")


def make_detector(name, relaxed=False):
    """Creeaza un detector. 'relaxed' = parametri mai permisivi (pt. imagini
    pe care detectia initiala nu a gasit keypoints)."""
    if name == "SIFT":
        return (feat_create("SIFT", nfeatures=800,
                            contrastThreshold=0.01 if relaxed else 0.04),
                cv2.NORM_L2)
    if name == "SURF":
        return (feat_create("SURF", hessianThreshold=100 if relaxed else 400),
                cv2.NORM_L2)
    if name == "KAZE":
        return (feat_create("KAZE", threshold=0.0003 if relaxed else 0.001),
                cv2.NORM_L2)
    if name == "ORB":
        return (feat_create("ORB", nfeatures=2000 if relaxed else 800,
                            fastThreshold=5 if relaxed else 20), cv2.NORM_HAMMING)
    if name == "BRISK":
        return (feat_create("BRISK", thresh=10 if relaxed else 30), cv2.NORM_HAMMING)
    if name == "AKAZE":
        return (feat_create("AKAZE", threshold=0.0003 if relaxed else 0.001),
                cv2.NORM_HAMMING)
    raise ValueError(name)


def available_methods(requested):
    ok = []
    for m in requested:
        try:
            make_detector(m)
            ok.append(m)
        except Exception as e:
            print(f"[info] metoda {m} indisponibila: {e}")
    return ok


# --------------------------------------------------------------------------- #
#  Incarcare dataset
# --------------------------------------------------------------------------- #
def list_images(folder):
    files = []
    for e in IMG_EXT:
        files.extend(glob.glob(os.path.join(folder, e)))
    return sorted(set(files))


def load_split(root, split, max_dim):
    """Returneaza lista de (path, label, gray_image)."""
    items = []
    split_dir = os.path.join(root, split)
    for label in sorted(os.listdir(split_dir)):
        cls_dir = os.path.join(split_dir, label)
        if not os.path.isdir(cls_dir):
            continue
        for p in list_images(cls_dir):
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)  # pasul 1: grayscale
            if img is None:
                print(f"[warn] nu pot citi {p}")
                continue
            h, w = img.shape
            s = float(max_dim) / max(h, w)
            if s < 1.0:
                img = cv2.resize(img, (int(w * s), int(h * s)))
            items.append((p, label, img))
    return items


# --------------------------------------------------------------------------- #
#  a) Descriptori pentru toate imaginile (cu relaxare parametri)
# --------------------------------------------------------------------------- #
def compute_descriptors(items, method):
    """Returneaza lista de dict cu path,label,kp_count,desc. Trateaza cazul
    'niciun keypoint' prin relaxarea parametrilor."""
    det, norm = make_detector(method)
    det_relaxed, _ = make_detector(method, relaxed=True)
    out = []
    for path, label, gray in items:
        kps, desc = det.detectAndCompute(gray, None)
        if desc is None or len(kps) == 0:
            kps, desc = det_relaxed.detectAndCompute(gray, None)  # relaxare
            if desc is None or len(kps) == 0:
                print(f"[info] {method}: 0 keypoints pentru {os.path.basename(path)} "
                      f"chiar si cu parametri relaxati -> imagine ignorata/eticheta aleatoare.")
        out.append({"path": path, "label": label,
                    "kp": 0 if kps is None else len(kps), "desc": desc})
    return out, norm


# --------------------------------------------------------------------------- #
#  b) Matching test vs. train (BF + kNN)
# --------------------------------------------------------------------------- #
def count_matches(descA, descB, norm, mode, ratio=0.75):
    if descA is None or descB is None or len(descA) == 0 or len(descB) == 0:
        return 0
    if mode == "bf":
        bf = cv2.BFMatcher(norm, crossCheck=True)
        return len(bf.match(descA, descB))
    # knn + ratio test
    bf = cv2.BFMatcher(norm, crossCheck=False)
    knn = bf.knnMatch(descA, descB, k=2)
    good = 0
    for pair in knn:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good += 1
    return good


# --------------------------------------------------------------------------- #
#  c,d) Determinare eticheta pentru o imagine de test
# --------------------------------------------------------------------------- #
def classify_one(test_desc, train_data, norm, mode, labels, rng):
    """Returneaza (eticheta_prezisa, flag_paritate)."""
    if test_desc is None:
        return rng.choice(labels), False  # fara keypoints -> eticheta aleatoare

    scores = []
    for tr in train_data:
        if tr["desc"] is None:
            continue  # imagine de train fara keypoints -> exclusa
        n = count_matches(test_desc, tr["desc"], norm, mode)
        scores.append((n, tr["label"]))

    if not scores:
        return rng.choice(labels), False

    max_n = max(s[0] for s in scores)
    if max_n == 0:
        return rng.choice(labels), False

    # c) multimea imaginilor de train cu numar maxim de potriviri
    best = [lbl for (n, lbl) in scores if n == max_n]

    # d) o singura imagine -> eticheta ei; altfel votare
    if len(best) == 1:
        return best[0], False

    votes = Counter(best)
    top = votes.most_common()
    maxv = top[0][1]
    winners = [lbl for lbl, v in top if v == maxv]
    if len(winners) == 1:
        return winners[0], False
    # paritate -> eticheta aleatoare dintre castigatori
    return rng.choice(winners), True


# --------------------------------------------------------------------------- #
#  e) Acuratete + matrice de confuzie
# --------------------------------------------------------------------------- #
def evaluate(y_true, y_pred, labels, method, mode):
    if HAVE_SK:
        acc = accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred, labels=labels)
    else:
        acc = np.mean([a == b for a, b in zip(y_true, y_pred)])
        idx = {l: i for i, l in enumerate(labels)}
        cm = np.zeros((len(labels), len(labels)), int)
        for t, p in zip(y_true, y_pred):
            cm[idx[t], idx[p]] += 1

    tag = f"{method}_{mode}"
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Prezis")
    ax.set_ylabel("Real")
    ax.set_title(f"Confusion matrix - {method} / {mode}\nacc = {acc:.3f}")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, f"confusion_{tag}.png")
    plt.savefig(path, dpi=120)
    plt.close()
    return acc, cm, path


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def parse_args():
    root = "dataset"
    max_dim = 480
    methods = ["SIFT", "ORB", "BRISK", "AKAZE"]
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--max-dim":
            max_dim = int(args[i + 1]); i += 2
        elif args[i] == "--methods":
            methods = args[i + 1].split(","); i += 2
        else:
            root = args[i]; i += 1
    return root, max_dim, methods


def main():
    root, max_dim, req_methods = parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(42)

    if not os.path.isdir(os.path.join(root, "train")) or \
       not os.path.isdir(os.path.join(root, "test")):
        print(f"Dataset invalid: astept {root}/train si {root}/test")
        sys.exit(1)

    print("Incarc imaginile...")
    train_items = load_split(root, "train", max_dim)
    test_items = load_split(root, "test", max_dim)
    labels = sorted({lbl for _, lbl, _ in train_items})
    print(f"Train: {len(train_items)} imagini | Test: {len(test_items)} imagini | "
          f"Clase: {labels}")

    methods = available_methods(req_methods)
    report = [f"Lab 3 - Problema 2 | dataset={root} | max_dim={max_dim}",
              f"Train={len(train_items)} Test={len(test_items)} Clase={labels}",
              f"Metode testate: {methods}"]

    summary = []
    for method in methods:
        print(f"\n===== Metoda: {method} =====")
        print("a) calculez descriptori (train+test)...")
        train_data, norm = compute_descriptors(train_items, method)
        test_data, _ = compute_descriptors(test_items, method)

        n_no_kp_tr = sum(1 for d in train_data if d["desc"] is None)
        n_no_kp_te = sum(1 for d in test_data if d["desc"] is None)
        report.append(f"\n########## METODA {method} ##########")
        report.append(f"Imagini train fara keypoints: {n_no_kp_tr} | "
                      f"test fara keypoints: {n_no_kp_te}")

        for mode in ("bf", "knn"):
            print(f"b-d) matching mod={mode} ...")
            y_true, y_pred = [], []
            parity_imgs = []
            for td in test_data:
                pred, parity = classify_one(td["desc"], train_data, norm,
                                             mode, labels, rng)
                y_true.append(td["label"])
                y_pred.append(pred)
                if parity:
                    parity_imgs.append(os.path.basename(td["path"]))

            acc, cm, cm_path = evaluate(y_true, y_pred, labels, method, mode)
            summary.append((method, mode, acc))
            report.append(f"\n--- {method} / matching={mode} ---")
            report.append(f"Acuratete = {acc:.4f}")
            report.append("Matrice de confuzie (rand=real, col=prezis), "
                          f"ordine clase {labels}:")
            for r in cm:
                report.append("  " + " ".join(f"{int(v):4d}" for v in r))
            if parity_imgs:
                report.append(f"Situatii de paritate (eticheta aleatoare) la "
                              f"{len(parity_imgs)} imagini: {parity_imgs}")
            else:
                report.append("Fara situatii de paritate.")
            report.append(f"Matrice confuzie salvata: {cm_path}")
            if HAVE_SK:
                report.append(classification_report(y_true, y_pred, labels=labels,
                                                     zero_division=0))
            print(f"    acc({method},{mode}) = {acc:.4f}")

    report.append("\n================ SUMAR ACURATETE ================")
    for m, mode, acc in summary:
        report.append(f"  {m:6s} / {mode:3s} : {acc:.4f}")

    rp = os.path.join(OUT_DIR, "report_part2.txt")
    with open(rp, "w") as f:
        f.write("\n".join(report))
    print(f"\n[OK] Raport salvat in {rp}")
    print("\n".join(report[-(len(summary) + 2):]))


if __name__ == "__main__":
    main()
