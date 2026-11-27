# Lab 3 — Vedere Artificială: Keypoints & Clasificare

Rezolvarea Laboratorului 3 (Vedere Artificială), în Python + OpenCV. Tema are
două probleme: analiza keypoints-urilor pe o imagine și clasificarea unor
imagini din trei locații din Iași pe baza potrivirii de keypoints.

## Structura proiectului

```
.
├── part1_keypoints.py          # Problema 1
├── part2_classification.py     # Problema 2 — varianta fidelă enunțului
├── part2_improved.py           # Problema 2 — varianta îmbunătățită (ensemble)
├── calibrate.py                # calibrarea regulii de decizie (per metodă)
├── ensemble_calibrate.py       # testarea combinării metodelor
├── sample.jpg                  # imaginea folosită la Problema 1
├── dataset/
│   ├── train/{BCU,BVD_COPOU,UAIC}/   # 400 imagini
│   └── test/{BCU,BVD_COPOU,UAIC}/    # 83 imagini
└── output/
    ├── part1/                  # imagini keypoints/matching + report_part1.txt
    ├── part2/                  # matrice de confuzie + report_part2.txt
    └── part2_improved/         # matrice de confuzie + report_improved.txt
```

## Instalare

```bash
pip3 install opencv-contrib-python numpy matplotlib scikit-learn
```

## Rulare

```bash
# Problema 1 (folosește sample.jpg; se poate da și altă cale de imagine)
python3 part1_keypoints.py

# Problema 2 — varianta de bază
python3 part2_classification.py dataset --max-dim 400 --methods SIFT,ORB,BRISK,AKAZE

# Problema 2 — varianta îmbunătățită (ensemble)
python3 part2_improved.py dataset --max-dim 500 --methods SIFT,ORB,BRISK,AKAZE --topm 20
```

## Problema 1 — Keypoints

Se calculează keypoints cu mai multe metode: **SIFT, ORB, KAZE, BRISK, AKAZE**
și **Harris corner detection** (≥ 3 metode, conform cerinței). *SURF* este
detectat automat dacă e disponibil, dar în OpenCV-ul standard este exclus
(algoritm patentat / nonfree) — codul continuă fără el.

Subpuncte rezolvate:
- **a)** plotarea imaginii cu keypoints marcate pentru fiecare metodă;
- **b)** comparație între metode: numărul de keypoints + distribuția pe o grilă
  **8×8** de regiuni ne-suprapuse (tabel în raport + heatmap);
- **c)** blurare (filtru **medie** și **Gaussian**, dimensiuni 3×3, 7×7, 15×15),
  apoi matching original vs. blurat cu **Brute-Force** și **kNN** (ratio test
  Lowe), monitorizând numărul de potriviri;
- **d)** **rotație** (15°, 45°, 90°) cu aceleași comparații;
- **e)** **zgomot Gaussian** (σ = 10, 25, 50) cu aceleași comparații.

Rezultatele se salvează în `output/part1/`.

## Problema 2 — Clasificare pe locații

Dataset cu 3 locații din Iași: **BCU, BVD_COPOU, UAIC**, împărțit în
`train/` (400 imagini) și `test/` (83 imagini).

Algoritm (conform enunțului): pentru fiecare imagine de test se face matching
cu toate imaginile de train (Brute-Force și kNN), se determină imaginile de
train cu numărul maxim de potriviri, iar eticheta se stabilește prin votare.
La paritate se asignează etichetă aleatoare (se afișează numele imaginii).
Se calculează acuratețea și matricea de confuzie. Imaginile fără keypoints sunt
tratate separat (relaxare de parametri, apoi mesaj / etichetă aleatoare).

### Varianta de bază (`part2_classification.py`)

| Metodă | Brute-Force | kNN |
|--------|-------------|-----|
| SIFT   | 0.530 | 0.578 |
| ORB    | 0.470 | 0.530 |
| BRISK  | 0.542 | 0.470 |
| AKAZE  | 0.470 | 0.554 |

### Varianta îmbunătățită (`part2_improved.py`)

Îmbunătățiri (rămânând în paradigma de matching de keypoints):
1. **Ensemble** de metode (SIFT + ORB + BRISK + AKAZE), cu scorurile fiecărei
   metode **normalizate pe fiecare imagine de test** și însumate;
2. **Votare robustă „media top-M pe clasă"** (M = 20), care corectează și
   dezechilibrul numărului de imagini pe clasă;
3. S-a testat verificarea geometrică **RANSAC** (homografie), dar a scăzut
   acuratețea pe acest set (poze din unghiuri foarte diferite), deci nu este
   folosită — detaliat în cod și în `calibrate.py`.

**Acuratețe ensemble = 0.747** (față de 0.578 la varianta de bază).

| Clasă | Precision | Recall | F1 |
|-------|-----------|--------|----|
| BCU       | 0.867 | 0.867 | 0.87 |
| BVD_COPOU | 0.900 | 0.333 | 0.49 |
| UAIC      | 0.690 | 0.976 | 0.81 |

- Macro-F1 ≈ 0.72 · Weighted-F1 ≈ 0.71

## Observații

- Dataset-ul face parte dintr-un set mai mare creat de cercetătorii Institutului
  de Informatică al Academiei Române, filiala Iași.
- SURF nu este disponibil în OpenCV-ul standard (algoritm patentat / nonfree).
