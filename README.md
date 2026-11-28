# MNCC-DDPM — Conditional Diffusion for Inverse Design of Ultraslim Acoustic Metamaterials

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

A conditional denoising diffusion model that inverts a thermoviscous acoustic
simulator: given a **target absorption spectrum**, it generates **10-dimensional
meta-element geometries** that reproduce it. Trained and evaluated on a
paper-faithful reproduction of the *modified non-uniform coiled-up channel*
(MNCC) design space from Zeng et al. (2026).

The point of the exercise: geometry → spectrum is **many-to-one**. A regression
model learns an averaged, often infeasible geometry. A conditional diffusion
model learns the whole conditional distribution, returns **diverse, valid**
candidates, and is then **re-simulated and ranked** by the same physics model
that produced its labels.

---

## Headline result

60 held-out targets, 8 candidates each, error measured on the 400–900 Hz
conditioning band (51 points):

| Method | RMSE mean | RMSE best-of-8 | Diversity |
|---|---:|---:|---:|
| **Diffusion (DDPM)** | **0.0116** | **0.0056** | 2.85 |
| Regression MLP (1 design) | 0.0484 | 0.0484 | 0.00 |
| Nearest-neighbour retrieval | 0.0344 | 0.0240 | 3.40 |
| Random training design | 0.4002 | 0.2426 | 4.41 |

Full band (200–1500 Hz, **not** the conditioning band): **0.0091 mean /
0.0043 best-of-8**.

The 60 targets are the **top 1 %** by mean absorptance — only 0.98 % of the
48,000 training designs reach that level. The model hits them with 471
examples and does **not** memorise: the median distance from a generated
design to its nearest training design is **1.138** standardised units, versus
**1.132** for genuinely unseen test designs.

![Target vs generated](mncc_artifacts/figures/06_target_vs_generated.png)

*Eight samples per target, re-simulated. The match holds across the whole
200–1500 Hz band even though only 400–900 Hz was conditioned on.*

| | |
|---|---|
| ![Design card](mncc_artifacts/figures/11_generated_design_card.png) | ![Training](mncc_artifacts/figures/03_training_curve.png) |

---

## From dataset generation to trained model

The repository is self-contained end to end:

1. **Dataset generation** — `notebooks/paper_dataset_reproduction.ipynb` rebuilds
   the 60,005-design Track B dataset from the paper's geometry family and
   thermoviscous labeller, producing `data/mncc_dataset.npz` (already committed).
2. **Training and evaluation** — `notebooks/MNCC_DDPM_pipeline.ipynb` consumes
   that dataset, trains the conditional DDPM, runs the full evaluation suite, and
   writes `mncc_artifacts/`.
3. **Inference** — `notebooks/mncc_demo.ipynb` loads the committed checkpoint and
   generates designs for stored or hand-made targets.

See `project_content.md` for the full research dossier (domain primer, Track A
prototype, Track B design space, physics, verification status, roadmap).

## Quick start

### Colab (recommended)

1. Upload this folder to `MyDrive/mncc-ddpm`.
2. Open `notebooks/MNCC_DDPM_pipeline.ipynb` in Colab.
3. **Runtime → Change runtime type → T4 GPU**.
4. **Runtime → Run all**.

The full pipeline — dataset validation, physics check, 150 epochs of training,
the whole evaluation suite, figures and a checkpoint — takes **~5 minutes** on a
T4. Artifacts land in `/content/mncc_artifacts` and are backed up to Drive.

The notebook ships **unexecuted**; `notebooks/MNCC_DDPM_pipeline_executed.ipynb`
is the same notebook with outputs from a real run.

### Local

```bash
pip install -r requirements.txt
jupyter lab notebooks/mncc_demo.ipynb   # inference only, uses mncc_artifacts/
```

```python
import sys
sys.path.insert(0, "src")
import mncc_inference as mncc

mncc.load("mncc_artifacts")                       # validates arch, steps, band, physics
target = mncc.reference_spectrum(index=0)          # a realistic held-out target
res = mncc.generate_designs(target, n=4, n_candidates=64, seed=0)

print(res.rmse)                                    # band RMSE per candidate
mncc.gallery(res, 4)
mncc.design_card(res.x[0], target=target)
```

---

## Repository layout

```text
mncc-ddpm/
├── notebooks/
│   ├── paper_dataset_reproduction.ipynb   # Track B dataset generation (executed)
│   ├── MNCC_DDPM_pipeline.ipynb            # full pipeline, unexecuted
│   ├── MNCC_DDPM_pipeline_executed.ipynb   # same, with outputs from a real run
│   └── mncc_demo.ipynb                     # inference-only demo
├── src/
│   └── mncc_inference.py                   # physics, design space, DDPM, metrics, I/O
├── data/
│   ├── mncc_dataset.npz                    # 60,005 designs × 131-point spectra (~30 MB)
│   ├── reference_units.csv                 # 9 published units + model predictions
│   └── dataset_card.md                     # provenance and caveats
├── mncc_artifacts/                         # trained model + evaluation outputs
│   ├── mncc_ddpm.pt
│   ├── demo_targets.npz
│   ├── results.json
│   ├── run_summary.md
│   └── figures/
├── docs/
│   ├── COLAB_GUIDE.md
│   ├── MODEL_CARD.md
│   └── PIPELINE_NOTES.md
├── project_content.md                 # authoritative research dossier (Track A/B)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## The problem

An ultraslim absorber (41 × 3.5 × 50 mm) can only absorb low frequencies by
folding long channels into a shallow box. Each MNCC cell has five geometric
channels separated by four staggered panels, giving **seven equivalent
acoustic channels** after the paper's Table S2 transformation.

A design is ten numbers in millimetres:

```text
X = [w1, w2, w3, w4, l1, l2, l3, l4, d2, l0]
w5 = 38 - (w1 + w2 + w3 + w4)          # derived, width budget
```

| Parameter | Meaning | Range [mm] |
|---|---|---:|
| `w1` | narrow neck | 2.5–5.0 |
| `w2` | wide compliance | 17.5–26.5 |
| `w3` | narrow neck | 1.0–2.0 |
| `w4` | narrow neck | 1.0–2.0 |
| `l1` | first panel | 15–45 |
| `l2` | second panel | 0.5–3.0 |
| `l3` | third panel | 15–45 |
| `l4` | fourth panel | 0.5–15 |
| `d2` | tube diameter | 1.0–3.0 |
| `l0` | tube length | 1.5–15 |

Two coupled length constraints make the box only **80.8 %** feasible, so
`repair()` projects arbitrary samples onto the feasible set and is verified to
succeed 100 % of the time on 100,000 random designs.

The labeller is the paper's thermoviscous transmission-line model
(`ktube = 0.4588`, `scale = 0.9828`, calibrated on UCC/NUCC and validated on
held-out MNCC at ~2.1 % mean resonance error).

---

## Method

- **Data.** 60,005 designs: 48,000 train / 6,000 val / 6,000 test / 5 published
  reference units. Spectra are 131 points, 200–1500 Hz at 10 Hz.
- **Model.** ε-prediction residual MLP (10 → 256, five blocks), **1.53 M
  parameters**, cosine noise schedule with `T = 200`, classifier-free guidance.
- **Conditioning.** The trustworthy **400–900 Hz band (51 points)**. Conditioning
  on the full spectrum would let the model fit regions the labeller does not
  reproduce reliably.
- **Inference.** Generate-and-filter: sample many candidates, **re-simulate each
  one with the physics model**, rank by band RMSE, keep the best. 480 designs
  take **~2 s** on a T4 (~4 ms per design).
- **Training.** 150 epochs, batch 512, Adam, 106 s on a Colab T4.

---

## Evaluation suite

Beyond the headline comparison the pipeline reports:

**Novelty** — median distance to the nearest training design, generated vs.
unseen test: `1.138` vs `1.132`. Generated designs are as novel as real held-out
designs.

**Non-uniqueness** — a pair of training designs with spectrum RMSE `0.028` but a
design-space distance of `6.9` (typical random pair: `4.4`). The inverse problem
is genuinely one-to-many.

**Robustness to detuning**

| Frequency shift | Diffusion best-of-32 | Closest training spectrum |
|---|---:|---:|
| 0 % | 0.0045 | 0.0263 |
| 3 % | 0.0059 | 0.0284 |
| 6 % | 0.0100 | 0.0313 |
| 10 % | 0.0171 | 0.0356 |
| 15 % | 0.0396 | 0.0449 |

**Guidance sweep** — the conditional model alone (`scale = 1.0`) is optimal;
stronger guidance buys diversity at large accuracy cost.

| Scale | RMSE mean | RMSE best-of-8 | Diversity |
|---:|---:|---:|---:|
| 0.0 | 0.3927 | 0.2331 | 4.37 |
| **1.0** | **0.0129** | **0.0051** | 2.85 |
| 2.0 | 0.0821 | 0.0100 | 3.58 |
| 3.0 | 0.2631 | 0.0432 | 5.07 |
| 4.0 | 0.3785 | 0.1656 | 5.78 |

**Hand-made targets** — a feasible two-peak target is matched to `0.023`
(better than the closest training spectrum, `0.026`); a deliberately infeasible
flat plateau fails (`0.416` vs retrieval `0.178`). The model interpolates
within the data manifold and has no fallback for unachievable targets.

**Design metrics** — generated vs. original designs, mean over 60 targets:

| Metric | Generated | Original |
|---|---:|---:|
| mean α (400–800 Hz) | 0.74 | 0.74 |
| −α ≥ 0.7 bandwidth [Hz] | 144.5 | 144.0 |
| α ≥ 0.9 bandwidth [Hz] | 33.7 | 33.3 |
| λ / thickness | 12.20 | 12.35 |
| paper FOM (Eq. 8) | 6.27 | 6.37 |
| folding factor | 3.17 | 3.19 |

The generated geometries are physically consistent with the originals, not just
curve-fitted to the target.

**Checkpoint integrity** — reloading the saved model reproduces in-memory
samples with a maximum difference of `0.00e+00`.

---

## Honest limitations

- **Analytical labels.** No FEM/COMSOL or experimental validation. Do not
  present generated geometries as manufacturable without it.
- **Parametric topology only.** The model varies dimensions of a fixed MNCC
  layout; it does not invent new connectivity.
- **Single cell.** The paper's 0.91 broadband result over 390–875 Hz uses five
  coupled cells. A single cell cannot reach a flat 0.9 plateau — the hand-made
  plateau target is a deliberate negative control.
- **Wide compliance channels.** `w2` and `w5` can exceed the paper's calibrated
  0.5–5 mm width range; their labels are approximate.
- **Targets are the top 1 %.** The headline comparison uses the highest-absorbing
  held-out targets, which is the hard and desirable regime but not a
  representative sample.
- **No uncertainty quantification.** Generated designs carry an RMSE, not a
  calibrated confidence interval.
- **No classical-optimizer baseline yet.** Differential evolution / CMA-ES on
  the same simulator is the natural competitor and is not included.

---

## Citation

If you use the physics model or design family, cite the source paper:

```bibtex
@article{zeng2026mncc,
  title   = {3D printed broadband ultraslim sound-absorbing metamaterial via high dissipation},
  author  = {Zeng, K. and Li, Z. and Guo, Z. and Chen, Y. and Yang, G. and Hu, C. and Assouar, B. and Wang, Z.},
  journal = {Virtual and Physical Prototyping},
  volume  = {21},
  number  = {1},
  pages   = {e2669702},
  year    = {2026},
  doi     = {10.1080/17452759.2026.2669702}
}
```

This repository is an independent research prototype: the dataset is a
paper-faithful *synthetic* reproduction, and the diffusion model is not part of
the original publication.

## License

MIT — see [LICENSE](LICENSE).
