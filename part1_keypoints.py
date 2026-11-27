"""
Lab 3 - Vedere Artificiala
Problema 1: Keypoints pe o imagine.

Se calculeaza keypoints cu mai multe metode (Harris, SIFT, ORB, BRISK, AKAZE,
optional SURF daca OpenCV e compilat cu modulele nonfree).

Pasi rezolvati:
  a) Ploteaza imaginea cu keypoints marcate.
  b) Compara metodele: numarul de keypoints + distributia pe o grila 8x8
     (regiuni ne-suprapuse).
  c) Blureaza imaginea (filtru medie + Gaussian de dimensiuni diferite),
     calculeaza keypoints pe imaginea blurata si face matching intre original
     si blurata cu metodele Brute-Force si kNN (ratio test). Monitorizeaza
     numarul de potriviri.
  d) Roteste imaginea originala si repeta analiza de la c).
  e) Adauga zgomot Gaussian (deviatii standard diferite) si repeta analiza.

Rezultatele (imagini .png si un raport .txt) se salveaza in output/part1/.

Rulare:
    python3 part1_keypoints.py [cale_imagine]
Daca nu se da nicio cale, se foloseste sample.jpg din folderul curent.
"""

import os
import sys
import math

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # fara display, salvam direct in fisiere
import matplotlib.pyplot as plt


OUT_DIR = os.path.join("output", "part1")
GRID = 8  # grila 8x8 pentru comparatia pozitionarii


# --------------------------------------------------------------------------- #
#  Detectori / descriptori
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


def build_detectors():
    """Construieste dictionarul de metode disponibile in instalarea curenta.

    Fiecare intrare: name -> (detector_object_or_None, norm_type, is_harris)
    'norm_type' este folosit pentru matching (L2 pentru SIFT/SURF, HAMMING
    pentru descriptorii binari ORB/BRISK/AKAZE).
    """
    methods = {}

    # SIFT (descriptor float -> NORM_L2)
    try:
        methods["SIFT"] = (feat_create("SIFT"), cv2.NORM_L2, False)
    except Exception as e:
        print(f"[info] SIFT indisponibil: {e}")

    # SURF (nonfree; de obicei indisponibil in opencv-contrib pip)
    try:
        methods["SURF"] = (feat_create("SURF", hessianThreshold=400), cv2.NORM_L2, False)
    except Exception:
        print("[info] SURF indisponibil (modul nonfree necompilat) - se continua fara el.")

    # ORB (binar -> NORM_HAMMING)
    try:
        methods["ORB"] = (feat_create("ORB", nfeatures=2000), cv2.NORM_HAMMING, False)
    except Exception as e:
        print(f"[info] ORB indisponibil: {e}")

    # KAZE (descriptor float -> NORM_L2)
    try:
        methods["KAZE"] = (feat_create("KAZE"), cv2.NORM_L2, False)
    except Exception as e:
        print(f"[info] KAZE indisponibil: {e}")

    # BRISK (binar)
    try:
        methods["BRISK"] = (feat_create("BRISK"), cv2.NORM_HAMMING, False)
    except Exception as e:
        print(f"[info] BRISK indisponibil: {e}")

    # AKAZE (binar)
    try:
        methods["AKAZE"] = (feat_create("AKAZE"), cv2.NORM_HAMMING, False)
    except Exception as e:
        print(f"[info] AKAZE indisponibil: {e}")

    # Harris - doar detectie (nu are descriptor propriu)
    methods["Harris"] = (None, None, True)

    return methods


def harris_keypoints(gray, block_size=2, ksize=3, k=0.04, thresh_ratio=0.01):
    """Detectie colturi Harris -> lista de cv2.KeyPoint."""
    gray_f = np.float32(gray)
    resp = cv2.cornerHarris(gray_f, block_size, ksize, k)
    resp = cv2.dilate(resp, None)
    ys, xs = np.where(resp > thresh_ratio * resp.max())
    kps = [cv2.KeyPoint(float(x), float(y), 3.0) for x, y in zip(xs, ys)]
    return kps


def detect(method_name, det_tuple, gray, return_desc=False):
    """Returneaza (keypoints, descriptors). Pentru Harris descriptors=None."""
    detector, _, is_harris = det_tuple
    if is_harris:
        return harris_keypoints(gray), None
    if return_desc:
        kps, desc = detector.detectAndCompute(gray, None)
        return kps, desc
    return detector.detect(gray, None), None


# --------------------------------------------------------------------------- #
#  a) Plotare keypoints
# --------------------------------------------------------------------------- #
def plot_all_keypoints(img_bgr, gray, methods):
    counts = {}
    n = len(methods)
    cols = 3
    rows = math.ceil(n / cols)
    plt.figure(figsize=(5 * cols, 4 * rows))
    for i, (name, dt) in enumerate(methods.items(), 1):
        kps, _ = detect(name, dt, gray)
        counts[name] = len(kps)
        vis = cv2.drawKeypoints(
            img_bgr, kps, None, color=(0, 255, 0),
            flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT)
        ax = plt.subplot(rows, cols, i)
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{name}  ({len(kps)} keypoints)")
        ax.axis("off")
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "a_keypoints_all_methods.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"[a] Salvat {path}")
    return counts


# --------------------------------------------------------------------------- #
#  b) Distributia pe grila 8x8
# --------------------------------------------------------------------------- #
def grid_distribution(kps, shape):
    h, w = shape[:2]
    grid = np.zeros((GRID, GRID), dtype=int)
    for kp in kps:
        x, y = kp.pt
        c = min(int(x / w * GRID), GRID - 1)
        r = min(int(y / h * GRID), GRID - 1)
        grid[r, c] += 1
    return grid


def compare_positioning(gray, methods, report):
    report.append("\n=== b) Comparatie metode: numar keypoints + distributie 8x8 ===")
    names = list(methods.keys())
    plt.figure(figsize=(5 * len(names), 4.5))
    for i, name in enumerate(names, 1):
        kps, _ = detect(name, methods[name], gray)
        grid = grid_distribution(kps, gray.shape)
        report.append(f"\n[{name}] total keypoints = {len(kps)}")
        report.append("Distributie pe grila 8x8 (nr. keypoints / regiune):")
        for row in grid:
            report.append("  " + " ".join(f"{v:4d}" for v in row))
        nonzero = int(np.count_nonzero(grid))
        report.append(f"Regiuni acoperite: {nonzero}/{GRID*GRID} | "
                      f"max/regiune={grid.max()} | medie={grid.mean():.1f}")
        ax = plt.subplot(1, len(names), i)
        im = ax.imshow(grid, cmap="viridis")
        ax.set_title(f"{name}\n{len(kps)} kp, {nonzero}/64 reg.")
        for r in range(GRID):
            for c in range(GRID):
                ax.text(c, r, grid[r, c], ha="center", va="center",
                        color="white", fontsize=7)
        plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "b_grid_distribution.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"[b] Salvat {path}")


# --------------------------------------------------------------------------- #
#  Matching (BF + kNN) intre doua imagini pentru o metoda data
# --------------------------------------------------------------------------- #
def match_pair(method_name, det_tuple, grayA, grayB, ratio=0.75):
    """Returneaza (n_bf, n_knn, vis_image) sau (None,None,None) daca nu se poate."""
    detector, norm, is_harris = det_tuple
    if is_harris:
        return None, None, None  # Harris nu are descriptor -> fara matching

    kA, dA = detector.detectAndCompute(grayA, None)
    kB, dB = detector.detectAndCompute(grayB, None)
    if dA is None or dB is None or len(kA) == 0 or len(kB) == 0:
        return 0, 0, None

    # Brute-Force cu crossCheck
    bf = cv2.BFMatcher(norm, crossCheck=True)
    bf_matches = bf.match(dA, dB)
    n_bf = len(bf_matches)

    # kNN + Lowe ratio test (crossCheck trebuie False pentru knnMatch)
    bf2 = cv2.BFMatcher(norm, crossCheck=False)
    knn = bf2.knnMatch(dA, dB, k=2)
    good = []
    for pair in knn:
        if len(pair) == 2:
            m, nn = pair
            if m.distance < ratio * nn.distance:
                good.append(m)
    n_knn = len(good)

    bf_matches = sorted(bf_matches, key=lambda m: m.distance)
    vis = cv2.drawMatches(
        cv2.cvtColor(grayA, cv2.COLOR_GRAY2BGR), kA,
        cv2.cvtColor(grayB, cv2.COLOR_GRAY2BGR), kB,
        bf_matches[:40], None,
        flags=cv2.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS)
    return n_bf, n_knn, vis


def run_matching_experiment(gray, methods, make_variant, variants, tag, report, save_vis_for=None):
    """Ruleaza matching original vs. varianta pentru fiecare metoda & varianta.

    make_variant(gray, param) -> gray_variant
    variants: lista de (eticheta, param)
    """
    report.append(f"\n=== {tag} ===")
    desc_methods = [n for n in methods if not methods[n][2]]  # fara Harris
    header = f"{'metoda':8s} | " + " | ".join(
        f"{lbl:>22s}" for lbl, _ in variants)
    report.append(header)
    report.append("-" * len(header))

    first_vis_saved = False
    for name in desc_methods:
        cells = []
        for lbl, param in variants:
            gvar = make_variant(gray, param)
            n_bf, n_knn, vis = match_pair(name, methods[name], gray, gvar)
            cells.append(f"BF={n_bf:>4} kNN={n_knn:>4}")
            # salveaza o vizualizare reprezentativa
            if (save_vis_for == name and vis is not None and not first_vis_saved):
                p = os.path.join(OUT_DIR, f"{tag.split()[0].lower()}_match_{name}.png")
                cv2.imwrite(p, vis)
                first_vis_saved = True
        report.append(f"{name:8s} | " + " | ".join(f"{c:>22s}" for c in cells))


# ---- generatoare de variante ---------------------------------------------- #
def make_mean_blur(gray, k):
    return cv2.blur(gray, (k, k))


def make_gauss_blur(gray, k):
    return cv2.GaussianBlur(gray, (k, k), 0)


def make_rotation(gray, angle):
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h), borderValue=0)


def make_gauss_noise(gray, sigma):
    noise = np.random.normal(0, sigma, gray.shape).astype(np.float32)
    noisy = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"
    if not os.path.exists(img_path):
        print(f"Imaginea '{img_path}' nu exista.")
        sys.exit(1)

    os.makedirs(OUT_DIR, exist_ok=True)
    np.random.seed(42)

    img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    # redimensionare pentru viteza, pastrand aspectul
    h, w = img_bgr.shape[:2]
    scale = 640.0 / max(h, w)
    if scale < 1.0:
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)  # pasul 1: grayscale

    methods = build_detectors()
    report = [f"Lab 3 - Problema 1 | imagine: {img_path} | dimensiune: {gray.shape}"]
    report.append("Metode disponibile: " + ", ".join(methods.keys()))

    # a) plotare
    counts = plot_all_keypoints(img_bgr, gray, methods)
    report.append("\n=== a) Numar keypoints / metoda ===")
    for name, c in counts.items():
        report.append(f"  {name:8s}: {c}")

    # b) comparatie pozitionare 8x8
    compare_positioning(gray, methods, report)

    # c) blur (mean + gaussian de dimensiuni diferite)
    run_matching_experiment(
        gray, methods, make_mean_blur,
        [("mean 3x3", 3), ("mean 7x7", 7), ("mean 15x15", 15)],
        "c1) MATCHING original vs. MEAN BLUR", report, save_vis_for="SIFT")
    run_matching_experiment(
        gray, methods, make_gauss_blur,
        [("gauss 3x3", 3), ("gauss 7x7", 7), ("gauss 15x15", 15)],
        "c2) MATCHING original vs. GAUSSIAN BLUR", report, save_vis_for="ORB")

    # d) rotatie + aceleasi comparatii
    run_matching_experiment(
        gray, methods, make_rotation,
        [("rot 15 deg", 15), ("rot 45 deg", 45), ("rot 90 deg", 90)],
        "d) MATCHING original vs. ROTATED", report, save_vis_for="SIFT")

    # e) zgomot gaussian (deviatii standard diferite)
    run_matching_experiment(
        gray, methods, make_gauss_noise,
        [("sigma 10", 10), ("sigma 25", 25), ("sigma 50", 50)],
        "e) MATCHING original vs. GAUSSIAN NOISE", report, save_vis_for="AKAZE")

    report_path = os.path.join(OUT_DIR, "report_part1.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(report))
    print(f"\n[OK] Raport salvat in {report_path}")
    print("\n".join(report))


if __name__ == "__main__":
    main()
