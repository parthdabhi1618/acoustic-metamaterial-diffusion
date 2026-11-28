# Project Content — Generative Design of Ultraslim Acoustic Metamaterials

> **What this file is.** A standalone dossier for the project in this folder. It is written so that a person or an AI agent can understand the project from zero, without opening any other file, and so that the strongest verified facts can be reused in a resume, portfolio, or interview.
>
> **Snapshot date:** 2026-11-26. **Repo root (this machine):** `/Users/parthdabhi/sandboxed_dir/GAI`.
>
> **Rule used throughout:** where prose documentation and the executed notebook outputs disagree, the executed outputs win. Every such disagreement found is listed in §8.3. Nothing in this file is invented; numbers are quoted from notebook outputs or measured from the shipped dataset.

---

## Table of contents

- [0. How to use this file](#0-how-to-use-this-file)
- [1. What the project is](#1-what-the-project-is)
- [2. Domain primer (acoustics and generative design)](#2-domain-primer-acoustics-and-generative-design)
- [3. Repository map](#3-repository-map)
- [4. Track A — Conditional DDPM pipeline (complete prototype)](#4-track-a--conditional-ddpm-pipeline-complete-prototype)
- [5. Track B — Paper-faithful MNCC dataset reproduction](#5-track-b--paper-faithful-mncc-dataset-reproduction)
- [6. Data reference (schemas, units, invariants)](#6-data-reference-schemas-units-invariants)
- [7. How to run everything](#7-how-to-run-everything)
- [8. Verification status and known discrepancies](#8-verification-status-and-known-discrepancies)
- [9. Limitations, risks, and honest caveats](#9-limitations-risks-and-honest-caveats)
- [10. Roadmap and next steps](#10-roadmap-and-next-steps)
- [11. Glossary](#11-glossary)
- [12. Technical FAQ (interview-ready)](#12-technical-faq-interview-ready)
- [13. Resume / portfolio kit](#13-resume--portfolio-kit)
- [14. Agent handbook (read this before editing)](#14-agent-handbook-read-this-before-editing)
- [Appendix A — Evidence map](#appendix-a--evidence-map)
- [Appendix B — Citation and attribution](#appendix-b--citation-and-attribution)
- [Appendix C — Changelog](#appendix-c--changelog)

---

## 0. How to use this file

| Reader | Read first | Why |
|---|---|---|
| Recruiter / non-technical | §1, §13 | What it is and copy-paste resume text |
| Engineer / interviewer | §1, §2, §4, §5, §12 | Technical story and defensible numbers |
| AI agent asked to modify code | §0.1, §1.3, §3, §6, §14 | Status, schemas, invariants, pitfalls |
| AI agent asked to extend the ML work | §4.3–4.5, §5, §6, §10 | What exists, what is missing, what to build next |
| Someone reproducing results | §7, §8, Appendix A | Commands and evidence |

### 0.1 The project in 60 seconds

This is a **generative inverse-design** project for **ultraslim acoustic metamaterials**: given a target sound-absorption spectrum, a **conditional diffusion model** proposes several candidate cell geometries instead of one averaged optimum. Because no FEM-labelled dataset was available, a **thermoviscous acoustic transmission-line simulator** was implemented from a 2026 paper (Zeng et al.) and used to label synthetic designs. Every generated candidate is then **re-simulated with the same physics model** and ranked by spectral RMSE (generate-and-filter).

The repo contains two related tracks:

1. **Track A — complete prototype:** a 1.54 M-parameter conditional DDPM trained on **206,508** physics-labelled designs of a 13-parameter six-channel serpentine cell; 81-point spectra from 200–1000 Hz; full evaluation against regression, retrieval, and random baselines. Code, notebooks, docs and recorded results are present. **The trained checkpoint and generated artifacts are not in the repo** (they are gitignored / were saved to Google Drive).
2. **Track B — faithful reproduction:** the earlier prototype's geometry was not the paper's geometry. Track B rebuilds the paper's actual **MNCC** (modified non-uniform coiled-up channel) design space and physics labeller, calibrates two constants on UCC/NUCC units and validates on held-out MNCC units (**2.1 % mean resonance-frequency error**), then exports **60,005** design–spectrum pairs (10-D geometry, 131 frequency points, 200–1500 Hz) with train/val/test splits. **A DDPM has not yet been trained on this dataset** — that is the main next step.

### 0.2 Ready-to-paste context block for another agent

```text
PROJECT: Generative inverse design of ultraslim acoustic metamaterials.
ROOT: /Users/parthdabhi/sandboxed_dir/GAI

Two tracks, two different data schemas. Do not mix them.

TRACK A (prototype, complete):
- File: MNCC_diffusion_pipeline.ipynb (executed, 43 cells), deper/src/mnc_inference.py.
- Design: 13 numbers [w1..w6, g1..g5, d2, l0] in mm; six-channel serpentine;
  41 x 3.5 x 50 mm cell; widths sum to 37.5 mm.
- Spectrum: 81 points, 200-1000 Hz, 10 Hz step.
- Data: 206,508 training designs, 2,000 held-out; DDPM 1.54M params, 200 steps.
- Trained artifacts (mnc_artifacts/mnc_ddpm.pt, demo_targets.npz, results.json)
  are NOT in the repo. mnc_demo.ipynb will fail without them.
- Recorded result: best-of-8 spectral RMSE 0.0146 vs 0.0212 retrieval and
  0.1807 regression, on 60 held-out targets, guidance 1.0.

TRACK B (paper-faithful dataset, complete):
- File: paper_dataset_reproduction.ipynb (executed, 28 cells).
- Design: 10 numbers [w1,w2,w3,w4,l1,l2,l3,l4,d2,l0] in mm; MNCC with
  5 geometric / 7 equivalent channels; w5 = 38 - (w1+w2+w3+w4).
- Spectrum: 131 points, 200-1500 Hz, 10 Hz step.
- Data: paper_dataset/mncc_dataset.npz, 60,005 designs (60,000 sampled + 5 published);
  splits 48,000 train / 6,000 val / 6,000 test / 5 reference.
- Calibration: ktube=0.4588, scale=0.9828; held-out MNCC mean |error| 2.1%.
- No diffusion model has been trained on Track B yet.

RULES:
- Units are millimetres; alpha is absorptance/absorption coefficient in [0, 1].
- Never pass a 13-D design to Track B code or a 10-D design to Track A code.
- Labels are analytical model predictions, not FEM or measurements.
- Treat deper/src/mnc_inference.py as the canonical Track A source.
- Do not edit generated files (paper_dataset/*, *.npz) by hand; rerun the notebook.
- See project_content.md §14 for invariants and pitfalls, §8.3 for known doc/code
  discrepancies.
```

### 0.3 Key facts

| Item | Value |
|---|---|
| Domain | Acoustics / acoustic metamaterials / generative inverse design |
| Core method | Conditional denoising diffusion probabilistic model (DDPM) + physics-based generate-and-filter |
| Language / stack | Python 3.9+, PyTorch, NumPy, SciPy, Matplotlib, Jupyter |
| Physics | Thermoviscous duct model, transfer-matrix impedance chain, empirical end corrections (Zeng et al. 2026) |
| Track A data | 206,508 labelled designs (13-D), 2,000 held-out; 81 frequency points |
| Track B data | 60,005 labelled designs (10-D), 131 frequency points; 30 MB `.npz` |
| Model size | 1.54 M parameters, 5 residual MLP blocks, width 256, 200 diffusion steps |
| Best recorded accuracy | Best-of-8 spectral RMSE **0.0146** (Track A, 60 targets) |
| Physics validation | **2.1 %** mean resonance-frequency error on held-out MNCC units (Track B) |
| Public repo | `https://github.com/parthdabhi1618/acoustic-metamaterial-diffusion` |
| Status | Track A code and recorded results complete, artifacts missing; Track B dataset complete; Track B model not trained |

---

## 1. What the project is

### 1.1 The problem

A sound absorber works by letting acoustic energy into a structure, trapping it in resonances, and dissipating it through viscous and thermal boundary-layer losses. The engineering goal is a **thin** panel (here 3.5 mm thick) that absorbs strongly over a **broad low-frequency band** (hundreds of Hz). The forward problem — geometry → absorption spectrum — is well defined by physics but expensive to evaluate with FEM. The **inverse problem** — target spectrum → geometry — is what a designer actually wants, and it is **one-to-many**: many different channel layouts can produce nearly the same spectrum.

### 1.2 The approach

1. Implement an **analytical physics simulator** of the absorber cell, fast enough to label 10⁵ designs.
2. Use it to generate a large synthetic dataset of `(geometry, spectrum)` pairs.
3. Train a **conditional DDPM** that samples geometries conditioned on a target spectrum.
4. At inference, sample many candidates, **re-simulate each with the physics model**, and return the best few ranked by RMSE.
5. Evaluate accuracy, diversity, novelty, robustness, and design quality against baselines.

```text
target spectrum α(f) ──► conditional DDPM ──► N candidate geometries
                                                    │
                                                    ▼
                                   physics simulator (re-simulate all)
                                                    │
                                                    ▼
                                   rank by RMSE to target ──► top-k designs
```

This is a **surrogate-labelled generative design** pipeline: the diffusion model learns the conditional distribution, and the physics model acts as both labeler and verifier.

### 1.3 The two tracks (important)

| | Track A — prototype | Track B — paper reproduction |
|---|---|---|
| Notebook | `MNCC_diffusion_pipeline.ipynb` | `paper_dataset_reproduction.ipynb` |
| Question | Can a conditional DDPM generate useful cell geometries from spectra? | Can the published paper's actual design space and physics be reproduced faithfully? |
| Geometry | 6-channel serpentine, 13 parameters | Paper's MNCC, 5 geometric / 7 equivalent channels, 10 parameters |
| Frequency grid | 81 points, 200–1000 Hz | 131 points, 200–1500 Hz |
| Data | 206,508 training + 2,000 test designs | 60,005 designs (60,000 sampled + 5 published) |
| Model | Trained DDPM, full evaluation | **Not trained yet** — dataset and labeller only |
| Artifacts in repo | No checkpoint, no `results.json`, no `mnc_dataset.npz` | Yes: `paper_dataset/mncc_dataset.npz`, CSV, dataset card |
| Status | Complete as a research prototype | Complete as a dataset reproduction; model is next |

**Why two tracks?** Track A invented its own six-channel geometry and its own path-length formula, then fitted a global `LSCALE = 0.9` on the paper's three UCC units and reported those same units as "verification". That design space does not contain any published unit, so Track A is a *new synthetic family inspired by* the paper, not a reproduction of it. Track B fixes this: parameterisation, effective-length formulas, end-correction constants and validity ranges come from the paper; the remaining calibration constants (two numbers, `ktube` and `scale`) are fitted on UCC/NUCC and validated on the held-out MNCC family.

> **Naming trap:** Track A's notebook is also called "MNCC", but its geometry is a 6-channel serpentine abstraction. The real MNCC is Track B's 5-geometric-channel / 7-equivalent-channel design. Always say which track you mean.

### 1.4 What is done vs. not done

Done:

- [x] Vectorised thermoviscous transmission-line simulator (Track A) with lookup-table acceleration.
- [x] 206,508-design synthetic dataset with evolutionary enrichment; 2,000 held-out designs.
- [x] Conditional DDPM (1.54 M params) trained for 60 epochs; sampling with classifier-free guidance.
- [x] Generate-and-filter inference, feasibility projection (`repair`), design metrics and plots.
- [x] Evaluation vs regression, nearest-neighbour retrieval, random; novelty, non-uniqueness, guidance sweep, robustness, hand-made targets.
- [x] Reusable inference module (`mnc_inference.py`) with checkpoint validation.
- [x] Paper-faithful MNCC physics reproduction, calibration on UCC/NUCC, validation on held-out MNCC.
- [x] 60,005-pair MNCC dataset with splits, quality/bandwidth labels, dataset card, reference CSV.
- [x] Documentation: usage guide, model card, interview prep (this file supersedes/consolidates them).

Not done / missing:

- [ ] Track A trained artifacts (`mnc_artifacts/`) are not in the repo, so the demo notebook is not runnable out of the box.
- [ ] Track B has **no trained diffusion model** yet.
- [ ] No FEM (COMSOL) or experimental validation of any design.
- [ ] No fabrication, no measured spectra.
- [ ] No uncertainty quantification on generated designs.
- [ ] No free-form topology generation (parametric family only).

### 1.5 Why it matters

- **Design speed:** once trained, inference is seconds on CPU; the expensive part is offline dataset labelling.
- **Diversity:** a generative model returns multiple plausible geometries, which is what a designer wants for trade-offs (bandwidth, thickness, manufacturability).
- **Data efficiency:** the physics labeller removes the need for a large FEM campaign, at the cost of model bias.
- **Transferable pattern:** the same "fast physics labeller → conditional generative model → re-simulate and rank" pattern applies to other inverse-design problems in acoustics, photonics, and mechanics.

---

## 2. Domain primer (acoustics and generative design)

### 2.1 Absorption, impedance, and the reflection coefficient

For normal incidence, the absorption coefficient is

$$
\alpha(f) = 1 - \left|\frac{Z_s(f) - 1}{Z_s(f) + 1}\right|^2,
$$

where \(Z_s = Z_{\text{surface}} S_{\text{front}} / (\rho_0 c_0)\) is the **specific surface impedance** normalised by the air characteristic impedance. \(\alpha = 1\) means perfect absorption; \(\alpha = 0\) means perfect reflection. The complex \(Z_s\) encodes both resistance (dissipation) and reactance (resonance).

### 2.2 Why an ultraslim absorber is hard

A flat panel much thinner than the wavelength reflects almost everything. To absorb at low frequency, the structure must present a **large effective acoustic path** in a small thickness. The paper's trick is a **coiled-up channel**: the sound follows a folded path, so a 3.5 mm-thick cell can host a quarter-wave-like resonance at hundreds of Hz. The ratio

$$
\lambda / \text{thickness}
$$

is a common deep-subwavelength figure of merit; values around 12 are reported in the Track A evaluation for a 50 mm cell at the band edge.

### 2.3 Thermoviscous losses

Inside narrow channels, the viscous and thermal boundary layers occupy a significant fraction of the cross-section. The standard model replaces air density and compressibility with complex, frequency-dependent quantities:

$$
\rho_e = \frac{\rho_0}{\psi_v}, \qquad
C_e = \frac{\gamma - (\gamma-1)\psi_h}{\gamma P_0},
$$

$$
k = \omega\sqrt{\rho_e C_e}, \qquad
Z_c = \frac{1}{S}\sqrt{\frac{\rho_e}{C_e}}.
$$

The loss functions satisfy \(\psi \to 1\) for a wide (lossless) duct and \(\psi \to 0\) for a very narrow one. For a **rectangular** duct, \(\psi\) is a double series over odd modes; for a **circular** tube, the classical Stinson form is

$$
\psi = 1 - \frac{2 J_1(x)}{x J_0(x)}, \qquad
x = \sqrt{\frac{-j\omega\rho_0}{\nu}}\, r,
$$

with \(\nu = \mu/\rho_0\) for the viscous problem and \(\nu' = \kappa/(\rho_0 C_v)\) for the thermal problem.

### 2.4 Impedance chain

A duct of length \(L\) terminated by a load \(Z_L\) has input impedance

$$
Z_{\text{in}} = Z_c \frac{Z_L + j Z_c \tan(kL)}{Z_c + j Z_L \tan(kL)},
$$

and a rigidly closed duct has \(Z_{\text{rigid}} = -j Z_c \cot(kL)\). Starting at the rigid back wall, the code cascades channels backwards, then the embedded tube, then adds an empirical end correction:

$$
Z_{\text{end}} = \frac{\varepsilon\sqrt{2\omega\rho_0\mu} + j\omega\rho_0\delta d_2}{S_{\text{tube}}}.
$$

\(\varepsilon\) and \(\delta\) are fitted constants from the paper (Table S3); their values differ per configuration.

### 2.5 Coiled-up channel families

- **UCC** — uniform coiled-up channel: all channels have the same width.
- **NUCC** — non-uniform coiled-up channel: widths vary.
- **MNCC** — modified non-uniform coiled-up channel: 5 geometric channels separated by 4 staggered panels, represented in the paper's equivalent circuit as **7 cascade channels** (Table S2). This is Track B's design family.

### 2.6 Inverse design and why diffusion

The forward map geometry → spectrum is many-to-one. A regression network trained with MSE learns the **conditional mean**, and the mean of several valid geometries is usually **not a valid geometry**. A conditional diffusion model learns the **whole conditional distribution** \(p(\text{geometry} \mid \text{spectrum})\), so it can return diverse valid candidates. Classifier-free guidance then lets the user trade target adherence against diversity/validity at inference time.

The pipeline's reliability comes from **generate-and-filter**: the generative model proposes, and the physics model disposes (re-simulates and ranks). This corrects sampling error but cannot exceed the fidelity of the forward model.

---

## 3. Repository map

### 3.1 Tree

```text
GAI/
├── project_content.md                  ← this file (standalone dossier)
├── MNCC_diffusion_pipeline.ipynb       ← Track A, executed end-to-end (43 cells, ~1.0 MB)
├── paper_dataset_reproduction.ipynb    ← Track B, executed end-to-end (28 cells, ~0.8 MB)
├── paper_dataset/                      ← Track B outputs
│   ├── mncc_dataset.npz                ← 60,005 designs, 30 MB
│   ├── reference_units.csv             ← 9 published units + model predictions
│   └── dataset_card.md                 ← provenance, design space, calibration, caveats
├── Dataset_reproduction_files/         ← portable copy of Track B bundle
│   ├── paper_dataset/                  ← same three files
│   ├── paper_dataset_reproduction.ipynb
│   ├── Artical_broadband absorption (2).pdf
│   └── Suppliment material_Broadband freq absoprtion (1) (1).docx.pdf
├── Dataset_reproduction_files.zip      ← zipped bundle (~33 MB)
├── Artical_broadband absorption (2).pdf            ← main paper
├── Suppliment material_Broadband freq absoprtion (1) (1).docx.pdf  ← supplementary info
├── deper/                              ← git repo: Track A code + docs
│   ├── README.md
│   ├── .gitignore                      ← ignores mnc_artifacts/, mnc_dataset.npz
│   ├── src/mnc_inference.py            ← canonical Track A module (753 lines)
│   ├── notebooks/
│   │   ├── mnc_demo.ipynb              ← inference-only demo (needs artifacts)
│   │   ├── MNCC_diffusion_pipeline.ipynb  ← older 42-cell source-only variant
│   │   ├── diffusion_pipeline.ipynb    ← executed Track A pipeline (43 cells)
│   │   └── hp_run.ipynb                ← demo variant (same sources as mnc_demo)
│   ├── docs/
│   │   ├── how_to_use_this_model.md    ← usage / verification guide
│   │   └── interview_prep.md           ← interview Q&A (untracked in git)
│   └── assets/figures/                 ← 4 exported exploratory PNGs
└── .venv/                              ← local Python environment (not part of the project)
```

Noise to ignore: `.DS_Store`, `.ipynb_checkpoints/`.

### 3.2 File-by-file

| File | What it is | Status / notes |
|---|---|---|
| `project_content.md` | This dossier | Created 2026-11-26; intended to be the single onboarding document |
| `MNCC_diffusion_pipeline.ipynb` | Track A full research pipeline, Parts 0–10 | **Executed**; outputs contain the result numbers used here |
| `paper_dataset_reproduction.ipynb` | Track B reproduction, Parts 0–10 | **Executed**; writes `paper_dataset/` |
| `paper_dataset/mncc_dataset.npz` | Track B dataset | 60,005 × 10 designs, 60,005 × 131 spectra, metadata |
| `paper_dataset/reference_units.csv` | Paper's 9 quantitative units + model predictions | Used for the calibration/validation table |
| `paper_dataset/dataset_card.md` | Dataset card | Human-readable provenance and caveats |
| `Dataset_reproduction_files/` | Portable copy of Track B | Same content as `paper_dataset/` plus notebook and PDFs |
| `Dataset_reproduction_files.zip` | Zipped portable bundle | Convenient for sharing |
| `deper/src/mnc_inference.py` | Canonical Track A library: physics, design space, DDPM, sampling, metrics, plots, I/O | 753 lines; import builds lookup tables (~2 s) |
| `deper/notebooks/diffusion_pipeline.ipynb` | Executed Track A pipeline | Same sources as root notebook (only cell 0 whitespace differs) |
| `deper/notebooks/MNCC_diffusion_pipeline.ipynb` | Older Track A variant | 42 cells, source-only; not the canonical executed version |
| `deper/notebooks/mnc_demo.ipynb` | Inference demo with widgets | Requires `mnc_artifacts/`; fails without it |
| `deper/notebooks/hp_run.ipynb` | Demo variant | Same code as `mnc_demo.ipynb` |
| `deper/docs/how_to_use_this_model.md` | Usage guide | Accurate on API; use with §8.3 context |
| `deper/docs/interview_prep.md` | Interview prep | Useful, but contains the ~1e−16 claim contradicted by output |
| `deper/README.md` | Short project README | Points to demo and docs |
| `deper/assets/figures/*.png` | Exported exploratory figures | Not used by code |

### 3.3 Duplicates and legacy files

- `MNCC_diffusion_pipeline.ipynb` (root) and `deper/notebooks/diffusion_pipeline.ipynb` are the same executed pipeline; the root copy is the one to read.
- `deper/notebooks/MNCC_diffusion_pipeline.ipynb` is an older 42-cell source-only variant; do not treat it as canonical.
- `deper/notebooks/mnc_demo.ipynb` and `hp_run.ipynb` share identical code.
- `Dataset_reproduction_files/` duplicates `paper_dataset/` and the Track B notebook; it is a sharing bundle, not a second source of truth.
- The `.venv/` is a local environment, not a deliverable.

---

## 4. Track A — Conditional DDPM pipeline (complete prototype)

Canonical files: `MNCC_diffusion_pipeline.ipynb` (executed), `deper/src/mnc_inference.py`.
Everything below refers to Track A unless stated otherwise.

### 4.1 The design (what the model generates)

A design is **13 numbers in millimetres** describing a fixed six-channel serpentine cell:

| Index | Name | Meaning | Constraint |
|---|---|---|---|
| 0–5 | `w1 … w6` | channel widths | each ≥ 1 mm; sum fixed at **37.5 mm** |
| 6–10 | `g1 … g5` | gap at each serpentine turn | 1.5–12 mm |
| 11 | `d2` | embedded-tube inner diameter | 1–3 mm |
| 12 | `l0` | embedded-tube length | 3–35 mm |

Cell envelope: **41 mm × 3.5 mm × 50 mm** (width × thickness × height), wall thickness 0.5 mm, interior height 49 mm. The width budget is

$$
w_1+\dots+w_6 = 41 - 7 \times 0.5 = 37.5\ \text{mm}.
$$

Additional feasibility constraints (`valid()`):

- \(w_1 \ge d_2 + 1\) (the tube must fit in channel 1),
- \(l_0 \le 49 - g_1 - 3\) and \(l_0 \ge 3\),
- \(1.5 \le g_i \le 12\), \(1 \le d_2 \le 3\).

`repair()` projects arbitrary vectors onto the feasible set: exact projection for widths (preserve the 37.5 mm sum and per-channel minima `[2, 1, 1, 1, 1, 1]`), clipping for gaps and tube, with coupled constraints \(d_2 \le w_1 - 1\) and \(l_0 \le 49 - g_1 - 3\). Every returned design is therefore manufacturable within the family.

**This is a parametric topology family, not free-form shape generation.** The model varies dimensions of a fixed layout.

### 4.2 The physics simulator

Implemented twice:

- `alpha_one(w, g, d2, l0, f)` — slow loop reference for one design; prints/returns \(\alpha\) and \(Z_s\).
- `alpha_batch(w, g, d2, l0)` — vectorised over a batch of designs; returns `(B, 81)` spectra.

Steps (all lengths in mm, converted to m internally):

1. Compute effective channel lengths:

Define \(\text{hop}_0 = \text{hop}_6 = 0\) and, for \(i=1,\dots,5\),

$$
\text{hop}_i = \frac{w_i + w_{i+1}}{2} + 0.5,
$$

where \(w_1,\dots,w_6\) are the six channel widths (1-based here). Then

$$
L_i = \left(49 - g_i\right) + \tfrac12\text{hop}_{i-1} + \tfrac12\text{hop}_i,
\qquad i=1,\dots,6,
$$

with \(g_6 := g_5\) for the last channel. Subtract the tube length from the first channel, \(L_1 \mathrel{-}= l_0\) (the tube occupies the first channel), then multiply every \(L_i\) by the calibration constant `LSCALE = 0.9`.

2. For each channel (from the rigid end backwards), compute \(\psi_v,\psi_h\) for a rectangular duct of cross-section \(w_i \times 3.5\) mm, then \(k, Z_c\), then cascade with the transfer-matrix formula.
3. Add the circular tube of diameter `d2`, length `l0 + 0.5` mm, using the Stinson loss function.
4. Add the end correction with `EPS = 3.0`, `DEL = 0.3` (paper Table S3, MNCC-1 values).
5. Normalise by the front area \(41 \times 3.5\) mm² and compute \(\alpha = 1 - |(Z_s-1)/(Z_s+1)|^2\).

Constants at the top of `mnc_inference.py`: \(\rho_0=1.204\), \(c_0=343\), \(\eta=1.81\times10^{-5}\), \(\kappa=0.0258\), \(C_p=1005\), \(\gamma=1.4\), \(P_0=101325\). The rectangular series keeps `MTERMS = 15` odd modes per direction (converged for 200–1000 Hz).

**Speed trick.** \(\psi\) depends only on duct width (or tube diameter) and frequency, so the code tabulates it once on fine grids:

- channel widths: 0.5–40 mm, 0.05 mm step,
- tube diameters: 0.8–3.6 mm, 0.02 mm step,
- frequencies: 200–1000 Hz, 10 Hz step.

`lut()` interpolates linearly. `alpha_batch` is vectorised over designs and frequency; `batched_alpha` chunks large matrices in blocks of 5000. This makes 150,000 labels feasible in ~19 s.

**Verification recorded in the notebook:**

- Rectangular series vs exact parallel-plate limit: agreement within ~0.3 % (printed values differ in the third decimal).
- `0 <= alpha <= 1` for all training designs: `True`.
- Batched vs loop implementation: **max absorption difference 2.41e−05** (not 1e−16; see §8.3).
- UCC peak check (Track A, before Track B's improved calibration):
  - N=2: model 350 Hz vs paper 364 Hz (−3.8 %);
  - N=4: model 272 / 1162 Hz vs paper 315 / 1096 Hz (−13.7 % / +6.0 %);
  - N=6: model 228 / 786 Hz vs paper 249 / 780 Hz (−8.4 % / +0.8 %).

These UCC deviations are why Track B redoes the calibration properly on a held-out family.

### 4.3 Dataset construction

From the executed notebook (Part 3):

1. Draw **150,000** random valid designs:
   - widths log-normal, normalised to sum to 37.5 mm;
   - gaps uniform 1.5–12 mm;
   - tube diameter uniform 1–3 mm;
   - tube length uniform 3–35 mm.
2. Simulate all with `batched_alpha`; **19 s**; best mean \(\alpha\) over 400–800 Hz = **0.73**.
3. Hold out the **first 2,000** as the test set (random designs only; never used for training or enrichment).
4. **Evolutionary enrichment**, 5 rounds:
   - take the 3,000 training designs with the highest mean \(\alpha\) over 400–800 Hz;
   - make 10 offspring each by ~10 % log-normal perturbation;
   - keep valid offspring, re-simulate.
5. Drop designs whose maximum \(\alpha\) never exceeds 0.5.
6. Result: **206,508** training designs; **17,241** with mean \(\alpha_{400-800} > 0.7\); test set **2,000**.
7. Save `mnc_dataset.npz` with `Xtr, Atr, Xte, Ate, FREQ` (not present in the repo).

The held-out set is deliberately random, not enriched, so evaluation is not biased toward easy high-absorption targets.

### 4.4 The diffusion model

**Type:** conditional DDPM with \(\epsilon\)-prediction, cosine noise schedule, classifier-free guidance.

**Design standardisation:** \(x \leftarrow (x-\mu)/\sigma\) over the 13 dimensions; \(\mu,\sigma\) stored in the checkpoint.

**Conditioning:** spectrum \(c = (\alpha - 0.5)/0.3\), an 81-vector.

**Schedule:** \(T = 200\) steps, cosine schedule (Nichol & Dhariwal, \(s=0.008\)):

$$
\bar\alpha_t = \frac{\cos^2\left(\frac{t/T+s}{1+s}\frac{\pi}{2}\right)}{\cos^2\left(\frac{s}{1+s}\frac{\pi}{2}\right)},
\qquad
\beta_t = 1 - \frac{\bar\alpha_t}{\bar\alpha_{t-1}}.
$$

**Forward process:** \(x_t = \sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\epsilon\).

**Network (`Denoiser`):**

- input linear 13 → 256;
- sinusoidal embedding of the diffusion step, MLP 256 → 256;
- spectrum conditioner 81 → 256;
- learned **null embedding** for the unconditional path (10 % condition dropout during training);
- 5 pre-norm residual blocks: LayerNorm, SiLU, linear 256 → 512 → 256, added to input;
- output LayerNorm + linear 256 → 13;
- **1.54 M parameters**.

**Training:**

- `init_diffusion(Xtr)` sets \(\mu,\sigma\) and builds the schedule;
- AdamW, lr \(10^{-3}\), weight decay \(10^{-4}\);
- OneCycleLR;
- 60 epochs, batch 512;
- gradient-norm clipping at 1.0;
- 10 % condition dropout;
- recorded loss: 0.5028 at epoch 0 → 0.2402 at epoch 59; **166 s on CUDA**;
- CPU training is possible but slower (~25 min per the docs).

**Why diffusion:** see §2.6.

### 4.5 Sampling and ranking

`sample_x(cond, n_per, scale)`:

1. Start from Gaussian noise \(x_T \sim \mathcal N(0,I)\).
2. For \(t = T-1,\dots,0\):
   - unconditional prediction \(\epsilon_u = \epsilon_\theta(x_t,t,c,\text{drop}=\text{all})\);
   - conditional prediction \(\epsilon_c = \epsilon_\theta(x_t,t,c,\text{no drop})\);
   - guided noise \(\epsilon = \epsilon_u + s(\epsilon_c - \epsilon_u)\);
   - reverse step \(x_{t-1} = (x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon)/\sqrt{\alpha_t} + \sigma_t z\).
3. De-standardise: \(x \leftarrow x\sigma + \mu\).
4. `repair()` onto the feasible set.
5. Reshape to `(K, n_per, 13)`.

`generate_designs(target, n, scale=1.0, n_candidates=None, seed=None)`:

- sample `n_candidates` designs for one target;
- re-simulate all with the physics model (`evaluate`);
- compute RMSE to the target;
- return the best `n` as a `Generated` dataclass: `x (n,13)`, `alpha (n,81)`, `rmse (n,)`, `target (81,)`.

Default demo settings: guidance 1.0, 64 candidates → top 4; 256 candidates for hard targets.

**Guidance scale behaviour:** \(s=0\) ignores the target; \(s=1\) is plain conditional sampling; \(s>1\) follows the target more strictly but reduces validity/diversity.

### 4.6 Evaluation results (recorded)

Evaluation protocol: the **60 best-absorbing held-out spectra**, 8 candidates per target, guidance 1.0. Numbers are from the executed notebook.

#### Main comparison

| Method | RMSE (mean) | RMSE (best of 8) | Diversity |
|---|---:|---:|---:|
| Diffusion (DDPM) | 0.0406 | **0.0146** | 3.33 |
| Regression MLP (1 design) | 0.1807 | 0.1807 | 0.00 |
| Nearest-neighbour retrieval | **0.0289** | 0.0212 | 3.82 |
| Random training designs | 0.3564 | 0.2405 | 4.96 |

**Honest reading:** nearest-neighbour retrieval has the best *mean* RMSE in-distribution; the diffusion model wins on **best-of-8** (0.0146 vs 0.0212) and produces diverse designs. The regression baseline is much worse because the inverse map is one-to-many. This nuance matters in interviews and resumes.

#### Novelty

Median distance to the nearest training design, in standardised design space:

- generated designs: **1.265**
- unseen held-out designs: **1.246**

Comparable, so the model is not simply memorising training designs.

#### Non-uniqueness

Two different geometries with nearly identical spectra: spectrum RMSE **0.025**, design distance **8.0** (typical random pair: **4.8**). This demonstrates the one-to-many structure of the inverse problem.

#### Guidance sweep

| Scale | RMSE (mean) | RMSE (best of 8) | Diversity |
|---:|---:|---:|---:|
| 0.0 | 0.3591 | 0.2395 | 4.86 |
| 1.0 | **0.0378** | **0.0132** | 3.34 |
| 2.0 | 0.0425 | 0.0132 | 3.36 |
| 3.0 | 0.0715 | 0.0240 | 3.51 |
| 4.0 | 0.1618 | 0.0405 | 4.77 |

Scale 1.0 gives the best mean accuracy; scale 2.0 matches best-of-8 but slightly worsens the mean. This is why 1.0 is the default. The main-comparison table and this sweep use independent sampling draws, so their scale-1.0 rows differ slightly (0.0406 vs 0.0378 mean RMSE).

#### Robustness to frequency-shifted targets

20 base targets, 32 candidates each; RMSE of the best candidate:

| Shift | Diffusion best-of-32 | Closest training spectrum |
|---:|---:|---:|
| 0 % | 0.0098 | 0.0231 |
| 3 % | 0.0124 | 0.0237 |
| 6 % | 0.0165 | 0.0230 |
| 10 % | 0.0281 | 0.0242 |
| 15 % | 0.0532 | 0.0329 |

The model beats retrieval up to ~6 % shift; beyond that it degrades faster than retrieval because the target leaves the training distribution.

#### Hand-made targets

| Target | Closest training spectrum | Best of 256 generated | Median of top 32 |
|---|---:|---:|---:|
| Feasible two-peak spectrum | 0.045 | 0.180 | 0.226 |
| Deliberately infeasible 0.9 plateau over 400–800 Hz | 0.156 | 0.562 | 0.589 |

The plateau is not reachable by a single cell; the paper's broadband result uses five coupled cells. This is a useful negative control.

#### Design metrics (mean of 60 targets, best generated vs original)

| Metric | Generated | Original |
|---|---:|---:|
| Mean \(\alpha\) (400–800 Hz) | 0.43 | 0.43 |
| Bandwidth \(\alpha \ge 0.7\) (Hz) | 78.67 | 78.50 |
| Bandwidth \(\alpha \ge 0.9\) (Hz) | 28.83 | 29.00 |
| \(\lambda /\) thickness at band start | 11.76 | 11.79 |
| Paper-style FOM (Eq. 8) | 3.35 | 3.35 |
| Folding factor | 5.16 | 5.14 |

The generated designs recover the original design's performance almost exactly, which is expected because the targets were produced by the originals. The FOM is computed from a **single simulated cell** and is **not comparable** to the paper's measured 18.53 (a five-cell assembly).

### 4.7 Artifacts and checkpoint

`save_artifacts(path)` writes:

| File | Content |
|---|---|
| `mnc_ddpm.pt` | PyTorch checkpoint: `state_dict`, `mu`, `sd`, `arch {D:13, C:81, h:256, nb:5}`, `tsteps: 200`, `physics {FREQ, LSCALE, EPS, DEL, W, T, TW, HIN}`, `train_meta` |
| `demo_targets.npz` | 300 reference spectra `A (300,81)` and their original designs `X (300,13)` |
| `results.json` | All evaluation numbers (comparison, guidance sweep, robustness, novelty, design metrics) |

**These files are not in the repo.** They were created in Colab at `/content/mnc_artifacts` and backed up to `/content/drive/MyDrive/mnc_backup/mnc_artifacts`. The demo notebook raises a clear `FileNotFoundError` if they are missing. To use the demo, either restore the Drive backup and set `MNC_ARTIFACT_DIR`, or retrain from the pipeline notebook.

`load(path, strict=True)` validates before restoring:

- architecture exactly `{D:13, C:81, h:256, nb:5}`;
- `tsteps == 200`;
- `mu`/`sd` shape `(13,)`, finite, `sd > 0`;
- physics constants against the module (FREQ, LSCALE, EPS, DEL, W, T, TW, HIN).

A mismatch raises `ValueError` with `strict=True`; with `strict=False` a physics mismatch is a warning (architecture/timestep mismatches still raise). The checkpoint is a pickled Python dict, so only load trusted files (`torch.load(..., weights_only=False)`).

Reload test recorded: max difference between original and restored model samples = **0.00e+00**.

### 4.8 How to use Track A (API)

```python
import sys
sys.path.insert(0, "deper/src")          # run from repo root
import mnc_inference as mnc

meta = mnc.load("deper/mnc_artifacts")   # requires the checkpoint
target = mnc.reference_spectrum(index=0) # realistic target
result = mnc.generate_designs(target, n=4, scale=1.0, n_candidates=64, seed=0)

mnc.gallery(result, k=4)
fig, metrics = mnc.design_card(result.x[0], target=target)
```

Other helpers:

- `mnc.reference_design(index)` — original design behind a reference spectrum.
- `mnc.shift_spectrum(a, frac)` — shift a spectrum by `frac` (0.05 = +5 %); reliable to about ±6 %.
- `mnc.alpha_batch(w, g, d2, l0)` — simulate arbitrary designs.
- `mnc.alpha_one(w, g, d2, l0, f)` — loop reference.
- `mnc.repair(x)` — project onto feasible set.
- `mnc.render_mask(x)` — pixel cross-section (0 air, 1 wall, 2 tube; 0.5 mm pixels).
- `mnc.design_metrics(x)` / `mnc.design_card(x)` — engineering summary.
- `mnc.valid(w, g, d2, l0)` — feasibility mask.

**Without artifacts**, you can still import the module and use the physics:

```bash
cd /Users/parthdabhi/sandboxed_dir/GAI
.venv/bin/python -c "
import sys; sys.path.insert(0, 'deper/src')
import mnc_inference as m
print(m.D, m.NF, m.FREQ[0], m.FREQ[-1], m.AVAIL)
"
```

This prints `13 81 200.0 1000.0 37.5`.

---

## 5. Track B — Paper-faithful MNCC dataset reproduction

Canonical file: `paper_dataset_reproduction.ipynb` (executed).
Outputs: `paper_dataset/mncc_dataset.npz`, `paper_dataset/reference_units.csv`, `paper_dataset/dataset_card.md`.

### 5.1 Goal and source

The notebook rebuilds, from the paper itself, the design space and physics labeller of the **modified non-uniform coiled-up channel (MNCC)** meta-element, checks the model against every quantitative number the paper publishes, and exports a dataset of `(geometry, absorption spectrum)` pairs for training a conditional diffusion model.

Source paper:

> K. Zeng, Z. Li, Z. Guo, Y. Chen, G. Yang, C. Hu, B. Assouar, Z. Wang, *3D printed broadband ultraslim sound-absorbing metamaterial via high dissipation*, **Virtual and Physical Prototyping 21(1), e2669702 (2026)**, doi:10.1080/17452759.2026.2669702, plus Supplementary Information (S2–S3, Tables S1–S7).

The paper publishes no raw dataset: only 9 units with two modes each (Table 1) plus figures. Track B therefore produces a **paper-faithful synthetic dataset**: the paper's geometry family labelled by the paper's analytical model.

**What the paper reports (context, not this project's results):**

- a 3.5 mm-thick, 3D-printed absorber with broadband absorption of about **0.91 over 390–875 Hz** when **five cells are coupled in parallel**;
- a measured paper-style figure of merit of **18.53** for that five-cell assembly;
- analytical and COMSOL comparisons for the UCC, NUCC and MNCC families, with fitted end-correction constants.

This project reproduces the single-cell physics and design space; it does **not** reproduce the five-cell assembly or the measured result.

### 5.2 Geometry and design vector

The MNCC cell is the same 41 × 3.5 × 50 mm envelope, with:

- **5 geometric channels** separated by **4 staggered panels**;
- wall/panel thickness \(t_0 = t_1 = 0.5\) mm;
- internal cavity height \(H = 49\) mm;
- duct depth \(T = 3.5\) mm;
- width budget:

$$
w_1+w_2+w_3+w_4+w_5 = 41 - 6 \times 0.5 = 38\ \text{mm}.
$$

So `w5` is **derived**, not a free parameter.

A design is **10 numbers in millimetres**:

```text
X = [w1, w2, w3, w4, l1, l2, l3, l4, d2, l0]
w5 = 38 - (w1 + w2 + w3 + w4)
```

| Parameter | Meaning | Range [mm] | Source |
|---|---|---:|---|
| `w1` | narrow neck | 2.5–5.0 | 3.5 mm in every MNCC, ±30 % |
| `w2` | wide compliance | 17.5–26.5 | parametric study, Fig. 5(D)ii |
| `w3` | narrow neck | 1.0–2.0 | 1.0 mm; manufacturing lower bound |
| `w4` | narrow neck | 1.0–2.0 | 1.1 mm |
| `w5` | wide compliance | derived | width budget |
| `l1` | first panel | 15–45 | parametric study, Fig. 5(D)i |
| `l2` | second panel | 0.5–3 | 1.0 mm |
| `l3` | third panel | 15–45 | parametric study, Fig. 5(D)iii |
| `l4` | fourth panel | 0.5–15 | 1.5 mm (MNCC-1..3), 11.5 mm (MNCC-4) |
| `d2` | tube diameter | 1.0–3.0 | 1.5 / 2.0 mm; 1 mm lower bound |
| `l0` | tube length | 1.5–15 | 4–15 mm (Table S6) |

Feasibility (`feasible()`):

- every channel at least 1 mm wide (`w5 >= 1`, `w1 >= 1`, `w3 >= 1`, `w4 >= 1`; `w2` is wide by range);
- equivalent channel lengths positive and at least 2 mm where required:
  - \(L_1 = H - (l_0 - t_1) - l_1 \ge 0.5\),
  - \(L_4 = H - l_2/2 - l_3 + t_0 + w_3/2 \ge 2\),
  - \(L_6 = H - l_3 - l_4/2 + w_4/2 \ge 2\),
  - \(L_2, L_3, L_5 > 0\).

Acceptance rate of the sampling box: **0.808**. All published MNCC units are feasible.

### 5.3 Physics model

Same thermoviscous transmission-line theory as Track A, but with the paper's MNCC effective-length formulas and no global `LSCALE`.

1. **Loss functions.** `psi_rect(a, b, om, nu_)` is a double series over odd modes (30 per direction) for a rectangular duct; `psi_circ(r, om, nu_)` is the Stinson form. `props(psv, psh, om, S)` returns \(k\) and \(Z_c\).

2. **MNCC → 7 equivalent channels** (Table S2, verbatim in `mncc()`):

Let \(w_5 = 38-(w_1+w_2+w_3+w_4)\), \(l_p = l_0 - t_1\). The equivalent widths are

$$
\begin{aligned}
w_{e,1} &= w_1,\\
w_{e,2} &= \sqrt{(w_1+t_0+w_2)^2 + (l_1/2)^2},\\
w_{e,3} &= \sqrt{(w_2+t_0)^2 + ((H-l_1)/3)^2},\\
w_{e,4} &= w_3,\\
w_{e,5} &= w_3+t_0+w_4,\\
w_{e,6} &= w_4,\\
w_{e,7} &= w_5,
\end{aligned}
$$

and the equivalent lengths are

$$
\begin{aligned}
L_1 &= H - l_p - l_1,\\
L_2 &= \sqrt{(w_1/2+t_0)^2 + (l_1/2)^2},\\
L_3 &= \sqrt{(w_2+t_0)^2 + (H-l_1/2-l_2/2)^2},\\
L_4 &= H - l_2/2 - l_3 + t_0 + w_3/2,\\
L_5 &= (w_3+w_4)/2 + t_0,\\
L_6 &= H - l_3 - l_4/2 + w_4/2,\\
L_7 &= 1.1H.
\end{aligned}
$$

3. **Impedance chain.** Start at the rigid back wall, cascade channels 7 → 1, then the circular tube of diameter `d2` and length `l0`, then the end correction:

$$
Z_t = Z_c \frac{Z_{ch} + jZ_c\tan(k\,l_0\,\kappa_{\text{tube}})}{Z_c + jZ_{ch}\tan(k\,l_0\,\kappa_{\text{tube}})},
$$

$$
Z_e = \frac{\varepsilon\sqrt{2\omega\rho_0\mu} + j\omega\rho_0\delta d_2}{S_t},
\qquad
Z_s = \frac{(Z_t+Z_e)S_{\text{front}}}{\rho_0 c_0},
\qquad
\alpha = 1-\left|\frac{Z_s-1}{Z_s+1}\right|^2.
$$

4. **Constants.** For sampled designs, \(\varepsilon = 3.0\), \(\delta = 0.3\) (MNCC-1 values from Table S3); published MNCC-1..3 use their own \(\varepsilon,\delta\), while MNCC-4 and HRET-AP use the same defaults because the paper gives no Table S3 row for them.

5. **Numerics.** Loss functions are tabulated on a 2 Hz grid from 100–2500 Hz (891 widths × 1201 frequencies, 281 diameters × 1201 frequencies; **9 s**). The dataset is evaluated on 200–1500 Hz at 10 Hz (131 points). Batched vs loop agreement on the published MNCC units: max \(|batch-loop|\) ≈ **1e−9**.

**Note on the paper's printed equations.** The notebook states that equations S8/S10 as typeset are dimensionally inconsistent; it uses the standard low-reduced-frequency form with the same modal structure and checks it against the exact parallel-plate limit. Max deviation on the test slit: **6.39e−3** (about 0.6 %).

### 5.4 Calibration and validation

Two quantities are not fixed by the paper's equations:

- `ktube` — effective tube length as a multiple of `l0`;
- `scale` — multiplier on the effective channel lengths.

They are fitted on the **UCC + NUCC** units (6 units, 12 published peaks) by minimising the mean squared relative error of the first two resonance frequencies, using a grid search followed by Nelder–Mead. Then the model is **validated on the MNCC family** (3 units, 6 peaks), which is held out.

Recorded fit:

```text
grid best : ktube=0.45  scale=1.00  mse=0.0030
refined   : ktube=0.459 scale=0.983 mse=0.0029   (24 s)
```

Exact stored values: `ktube = 0.45878906249999996`, `scale = 0.9828125000000001`.

Error table (from the executed notebook):

| Unit | f1 model | f1 paper | err % | f2 model | f2 paper | err % |
|---|---:|---:|---:|---:|---:|---:|
| UCC-N2 | 378 | 364 | +3.8 | 2332 | 2204 | +5.8 |
| UCC-N4 | 312 | 315 | −1.0 | 1148 | 1096 | +4.7 |
| UCC-N6 | 250 | 249 | +0.4 | 800 | 780 | +2.6 |
| NUCC-1 | 206 | 200 | +3.0 | 756 | 771 | −1.9 |
| NUCC-2 | 252 | 250 | +0.8 | 792 | 770 | +2.9 |
| NUCC-3 | 258 | 300 | **−14.0** | 862 | 927 | −7.0 |
| MNCC-1 | 312 | 300 | +4.0 | 564 | 560 | +0.7 |
| MNCC-2 | 360 | 350 | +2.9 | 596 | 598 | −0.3 |
| MNCC-3 | 394 | 400 | −1.5 | 618 | 640 | −3.4 |

Calibration mean |error| = **4.0 %** (max **14.0 %**); validation mean |error| = **2.1 %** (max **4.0 %**).

**Important discrepancy:** the notebook prose says NUCC-3 is "excluded from the fit and reported as an outlier", but the executed code's calibration set is `[r for r in REF if r['family'] in ('UCC','NUCC')]`, which **includes NUCC-3**. The 4.0 % calibration mean and 14.0 % max therefore include it. See §8.3.

NUCC-3 is a known outlier: its Table S5 row has only five widths with the sixth marked "–", and its last channel is 15.8 mm wide, where the S20 effective-length formula overestimates the path.

### 5.5 Dataset generation

From the executed notebook (Part 8):

1. Draw **60,000** feasible designs by **Latin hypercube** sampling over the paper's box.
2. Label with `alpha_batch_mncc` on the 2 Hz table grid, then subsample to 200–1500 Hz at 10 Hz.
3. Compute:
   - `quality` = mean absorptance over 400–800 Hz;
   - `bandwidth` = longest contiguous run with \(\alpha \ge 0.7\), in Hz (10 Hz step);
   - `broadband` = `bandwidth >= 100` Hz (used for reporting, not stored as a separate key).
4. Split by design: 80 % train / 10 % val / 10 % test.
5. Append the **5 published MNCC units** (MNCC-1..4 and HRET-AP), with split `reference` and source `published`. MNCC-1..3 use their own \(\varepsilon,\delta\) from the paper; MNCC-4 and HRET-AP have no Table S3 row and use the MNCC-1 defaults (3.0, 0.3).

Recorded statistics:

```text
simulated 60,000 designs in 57.1 s
alpha range: [0.010, 1.000]   NaN: 0

dataset: X (60005, 10)  A (60005, 131)  FREQ (131,)
quality (mean alpha 400-800 Hz): median 0.43  p90 0.59  max 0.82
broadband (alpha>=0.7 for >=100 Hz): 37 % of sampled designs
alpha>=0.9 anywhere: 86 %
split sizes: {'train': 48000, 'val': 6000, 'test': 6000, 'reference': 5}
```

Sampling-box distribution (from 20,000 test draws): `w1` 2.50–5.00 (median 3.74), `w2` 17.50–26.50 (22.01), `w3` 1.00–2.00 (1.50), `w4` 1.00–2.00 (1.50), `l1` 15–45 (27.69), `l2` 0.5–3 (1.77), `l3` 15–45 (29.16), `l4` 0.5–15 (7.42), `d2` 1.0–3.0 (2.01), `l0` 1.5–15 (7.43), `w5` 3.01–15.44 (9.25).

### 5.6 Outputs

| File | Content |
|---|---|
| `paper_dataset/mncc_dataset.npz` | `X (60005,10)`, `A (60005,131)`, `FREQ (131,)`, `w5 (60005,)`, `quality`, `bandwidth`, `split`, `source`, `meta` (JSON string) |
| `paper_dataset/reference_units.csv` | 9 published units with dimensions, Table 1 targets, model predictions |
| `paper_dataset/dataset_card.md` | Provenance, design space, calibration, caveats |

`Dataset_reproduction_files/` is a portable copy of the same bundle (plus the notebook and PDFs); `Dataset_reproduction_files.zip` is the zipped version.

### 5.7 What Track B does not include

- No diffusion model training. The notebook's Part 10 explicitly names the next step: train the conditional DDPM on `X`/`A` with the same architecture but 10 design dimensions and 131 conditioning points, condition on the trustworthy 400–900 Hz band, and report RMSE after re-simulation.
- No coupled five-element assembly (the paper's broadband 0.91 result), no porous composite, no diffuse-field estimate.
- No FEM or experimental validation.

---

## 6. Data reference (schemas, units, invariants)

### 6.1 Track A data (not present in repo)

`mnc_dataset.npz`:

| Key | Shape | Meaning |
|---|---|---|
| `Xtr` | (206508, 13) | training designs [mm] |
| `Atr` | (206508, 81) | training spectra, 200–1000 Hz |
| `Xte` | (2000, 13) | held-out designs |
| `Ate` | (2000, 81) | held-out spectra |
| `FREQ` | (81,) | 200, 210, …, 1000 Hz |

`mnc_artifacts/demo_targets.npz`: `A (300,81)`, `X (300,13)`.
`mnc_artifacts/results.json`: evaluation numbers.
`mnc_artifacts/mnc_ddpm.pt`: checkpoint (see §4.7).

### 6.2 Track B data (present)

`paper_dataset/mncc_dataset.npz`:

| Key | Shape / dtype | Meaning |
|---|---|---|
| `X` | (60005, 10) float32 | `[w1,w2,w3,w4,l1,l2,l3,l4,d2,l0]` [mm] |
| `A` | (60005, 131) float32 | normal-incidence absorptance on `FREQ` |
| `FREQ` | (131,) float32 | 200, 210, …, 1500 Hz |
| `w5` | (60005,) float32 | derived `38 - (w1+w2+w3+w4)` |
| `quality` | (60005,) float32 | mean absorptance 400–800 Hz |
| `bandwidth` | (60005,) float32 | longest run with \(\alpha \ge 0.7\), in Hz |
| `split` | (60005,) `<U9` | `train`, `val`, `test`, `reference` |
| `source` | (60005,) `<U9` | `sampled` or `published` |
| `meta` | 0-d string | JSON: source paper, DOI, calibration, seed, etc. |

Counts: train 48,000; val 6,000; test 6,000; reference 5. Source: sampled 60,000; published 5.

`paper_dataset/reference_units.csv` columns:

```text
unit,family,w1,w2,w3,w4,w5,l1,l2,l3,l4,d2,l0,eps,delta,f1_paper,f1_model,f2_paper,f2_model,a1_paper,a2_paper
```

9 rows: UCC-N2/N4/N6, NUCC-1/2/3, MNCC-1/2/3. The dataset additionally contains MNCC-4 and HRET-AP (not in the CSV).

### 6.3 Units and invariants

- All lengths are **millimetres** in the data and API; the physics converts to metres internally.
- \(\alpha\) is **absorptance / absorption coefficient in [0, 1]**, not dB, not a percentage.
- Track A frequency grid: 81 points, 200–1000 Hz, 10 Hz step.
- Track B frequency grid: 131 points, 200–1500 Hz, 10 Hz step.
- Track A widths sum to **37.5 mm**; Track B widths plus `w5` sum to **38 mm**.
- Track A design length is **13**; Track B design length is **10**.
- `w5` in Track B is derived; never treat it as an independent input.
- Published MNCC units use their own `eps`/`delta`; sampled designs use 3.0/0.3.

### 6.4 Read-only sanity snippets

```bash
cd /Users/parthdabhi/sandboxed_dir/GAI
.venv/bin/python - <<'PY'
import json
import numpy as np

d = np.load("paper_dataset/mncc_dataset.npz", allow_pickle=True)
print({k: d[k].shape for k in d.files})
print(json.loads(str(d["meta"]))["calibration"])
print(np.unique(d["split"], return_counts=True))
print("alpha range", d["A"].min(), d["A"].max())
print("first design", d["X"][0])
PY
```

Expected: `X (60005, 10)`, `A (60005, 131)`, splits `reference 5 / test 6000 / train 48000 / val 6000`, alpha range `0.010…1.000`.

---

## 7. How to run everything

### 7.1 Environment

- Python 3.9+; the local `.venv` on this machine is Python **3.15.2** with numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, torch 2.15.0 (snapshot 2026-11-26).
- Required: `numpy`, `scipy`, `matplotlib`, `torch`.
- Optional: `ipywidgets` for the demo notebook; `jupyter` to run notebooks.
- CPU is sufficient for inference and Track B; GPU recommended for Track A training.

```bash
cd /Users/parthdabhi/sandboxed_dir/GAI
.venv/bin/python -c "import numpy, scipy, matplotlib, torch; print('ok')"
.venv/bin/jupyter lab
```

### 7.2 Run Track B (dataset reproduction)

Open `paper_dataset_reproduction.ipynb` and run all cells. It writes to `paper_dataset/`. Runtime ≈ 2 minutes on a laptop CPU; the table build is ~9 s, dataset simulation ~57 s. It is deterministic with `SEED = 0` (Latin hypercube seeds derived from it).

Expected final reload check: `round-trip identical`.

### 7.3 Run Track A inference (requires artifacts)

1. Restore `mnc_artifacts/` (from the Drive backup) to `deper/mnc_artifacts/` or set `MNC_ARTIFACT_DIR`.
2. Open `deper/notebooks/mnc_demo.ipynb`.
3. It loads the checkpoint, validates the reference dataset, generates candidates for a reference target, shows a design card, and offers an `ipywidgets` explorer.

Without artifacts, the notebook raises `FileNotFoundError` with instructions. You can still import the module and use the physics (see §4.8).

### 7.4 Retrain Track A

Open `MNCC_diffusion_pipeline.ipynb` and run from the top. It:

- builds the physics tables and generates 150,000 random designs (~19 s);
- enriches to ~206k training designs;
- trains the DDPM for 60 epochs (a few minutes on GPU; ~25 min CPU);
- evaluates baselines, novelty, guidance, robustness, hand-made targets, design metrics;
- saves `mnc_artifacts/` (relative to the notebook's working directory; at the repo root when run from the root) and optionally backs up to Google Drive. The demo notebook in `deper/notebooks/` expects `deper/mnc_artifacts/`, so copy the folder there or set `MNC_ARTIFACT_DIR`.

Training call: `train_ddpm(Xtr, Atr, epochs=60, bs=512, lr=1e-3)` after `init_diffusion(Xtr)`.

### 7.5 Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: mnc_inference` | add `deper/src` to `sys.path` |
| `FileNotFoundError ... mnc_ddpm.pt` | artifacts missing; restore `mnc_artifacts/` or retrain |
| `ValueError: physics constants ... differ` | `mnc_inference.py` edited after training; restore constants, retrain, or `strict=False` |
| RMSE of all candidates > 0.2 | target outside the family's reach; use a realistic target or more candidates |
| `weights_only` error | checkpoint contains NumPy arrays; use `torch.load(..., weights_only=False)` |
| Track B `w5` negative or infeasible | check the width budget `w1+w2+w3+w4 < 38` and `feasible()` |
| Notebook writes to the wrong folder | run from repo root; `OUT = Path('paper_dataset')` |

---

## 8. Verification status and known discrepancies

### 8.1 What has been verified

- Track A batched simulator vs loop implementation: max absorption difference **2.41e−05**.
- Track A \(\alpha \in [0,1]\) for all training designs: `True`.
- Track A rectangular series vs exact parallel-plate limit: within ~0.3 %.
- Track A checkpoint reload: identical samples with the same seed (**0.00e+00** difference).
- Track B batched vs loop on published MNCC units: max difference ≈ **1e−9**.
- Track B rectangular series vs parallel-plate limit: max deviation **6.39e−3** (~0.6 %).
- Track B dataset round-trip: reloaded arrays identical; no NaN; \(\alpha \in [0.010, 1.000]\).
- Track B published units are feasible under `feasible()`: `True`.
- Track B calibration/validation error table reproduced from the executed notebook.

### 8.2 What cannot be verified from this repo

- Track A's trained checkpoint and `results.json` are absent, so the Track A evaluation numbers are **recorded outputs**, not reproducible here without retraining.
- No FEM/COMSOL comparison exists.
- No experimental measurements exist.
- The paper's raw data is not available; Track B compares only to the published peak frequencies/absorptances.
- GPU nondeterminism means a retrain may not reproduce the exact loss curve.

### 8.3 Known discrepancies and doc/code mismatches

These were found while writing this dossier. Prefer the code/executed outputs over the prose.

1. **Track A batch-vs-loop error.** `deper/docs/interview_prep.md` claims agreement to ~1e−16 in two places. The executed notebook prints **2.41e−05** (lookup-table interpolation). Still small, but not 1e−16.
2. **Track B NUCC-3 "excluded from fit".** The notebook prose says NUCC-3 is excluded from the fit and reported as an outlier, but the code's calibration set includes all UCC/NUCC units, including NUCC-3. The 4.0 % calibration mean and 14.0 % max include it. Either fix the prose or change `CAL` to exclude it; do not claim both.
3. **Track A's "verification" on UCC.** Track A fitted `LSCALE` on the three UCC units and then reported the same units as verification. Track B correctly calibrates on UCC/NUCC and validates on held-out MNCC. When describing Track A, say "calibration check", not "independent validation".
4. **Missing Track A artifacts.** `deper/README.md` says `mnc_artifacts/` is "not included here", and `.gitignore` ignores it. The demo notebook cannot run without restoring or retraining. Do not tell a user to "just run the demo".
5. **`mnc_dataset.npz` missing.** Track A's dataset is also absent (gitignored). It is regenerated by Part 3 of the pipeline notebook.
6. **Notebook variants.** `deper/notebooks/MNCC_diffusion_pipeline.ipynb` is an older 42-cell source-only variant; the canonical executed pipeline is the root `MNCC_diffusion_pipeline.ipynb` (43 cells) / `deper/notebooks/diffusion_pipeline.ipynb`. `mnc_demo.ipynb` and `hp_run.ipynb` are code-identical.
7. **Untracked interview doc.** `deper/docs/interview_prep.md` is untracked in git (`git status` shows `?? docs/interview_prep.md`). It is local-only.
8. **Dataset card wording.** `paper_dataset/dataset_card.md` says "One family is used for calibration (UCC + NUCC, 6 units / 12 published peaks) and a different family for validation (MNCC, 3 units / 6 peaks)" — true, but it also says "Mean |frequency error|: 4.0 % on calibration", which includes the NUCC-3 outlier as executed.
9. **Track A design is not the paper's MNCC.** The Track A notebook name and some docs can mislead. Track A is a 6-channel serpentine family; Track B is the paper's 5-channel / 7-equivalent-channel MNCC.
10. **`reference_units.csv` vs dataset reference split.** The CSV has 9 published units; the dataset's `reference` split has 5 published MNCC units (3 from the CSV + MNCC-4 + HRET-AP). Do not assume the CSV covers the split.

---

## 9. Limitations, risks, and honest caveats

### 9.1 Scientific limitations

- **Labels are analytical, not measured.** The training targets come from a semi-empirical transmission-line model. Absolute absorptance levels inherit that model's bias; resonance frequencies are more reliable than magnitudes. The paper itself fits end-correction constants to COMSOL, so the model is not first-principles.
- **Parametric topology only.** Track A varies dimensions of a fixed six-channel serpentine; Track B varies dimensions of a fixed MNCC layout. Neither generates new connectivity. Free-form topology would need a 2D/3D solver for labels.
- **Single cell.** The paper's broadband 0.91 absorption over 390–875 Hz uses five coupled cells; a single cell cannot reach a flat 0.9 plateau. Track A's hand-made plateau experiment confirms this (best RMSE 0.562).
- **Validity ranges.** The paper's model is stated valid for channel widths 0.5–5 mm, channel lengths 10–50 mm, and 200–1500 Hz. Track B samples wide compliance channels (`w2` up to 26.5 mm, `w5` up to ~15.4 mm) outside the calibrated width range; those act as lumped compliances and their labels are approximate.
- **Frequency-shift robustness.** Track A degrades beyond ~6 % target shift; at 10–15 % it is worse than nearest-neighbour retrieval.
- **No uncertainty quantification.** Generated designs come with an RMSE, not a calibrated confidence interval. A shortlist should be verified with FEM or experiment.
- **Schematic drawings.** Track B's cross-section renderer is a schematic; the 7-equivalent-channel model does not correspond to a unique drawing.
- **Track B model absent.** The paper-faithful dataset exists, but no diffusion model has been trained on it. Do not claim Track B generative results.

### 9.2 Engineering risks

- **Checkpoint is a pickle.** `torch.load(..., weights_only=False)` executes code; only load trusted artifacts.
- **Physics/checkpoint drift.** Editing constants in `mnc_inference.py` makes old checkpoints invalid; `load(strict=True)` raises. This is intentional.
- **Duplicate notebooks.** Editing the wrong variant is easy. Canonical: root pipeline for Track A, `paper_dataset_reproduction.ipynb` for Track B.
- **Generated data in git.** `.npz` files are large; `.gitignore` excludes Track A artifacts. Do not commit 30 MB datasets without intent.
- **Colab/Drive paths.** The demo defaults to `/content/drive/MyDrive/mnc_backup/mnc_artifacts` in Colab; locally it expects `deper/mnc_artifacts`. Set `MNC_ARTIFACT_DIR` to override.

### 9.3 Ethical / professional framing

- This is a **research prototype**, not a validated design tool.
- Do not present generated geometries as manufacturable without FEM and experimental verification.
- Do not present the paper's measured results as this project's results.
- Cite Zeng et al. (2026) for the physics and design family.

---

## 10. Roadmap and next steps

Priority order:

1. **Train a DDPM on Track B.** Use the Track A architecture with `D=10`, `C=131`; condition on the trustworthy 400–900 Hz band (or full 200–1500 Hz with a mask); implement MNCC-aware `repair()` and feasibility projection; evaluate with generate-and-filter and the same baselines.
2. **Re-run the evaluation suite on Track B.** Report RMSE, diversity, novelty, guidance sweep, robustness, and design metrics in the paper's design space.
3. **FEM-in-the-loop validation.** Simulate a shortlist in COMSOL thermoviscous acoustics (or another FEM) and compare resonance frequencies/magnitudes; quantify surrogate bias.
4. **Experimental validation.** Print 1–3 designs and measure normal-incidence absorption in an impedance tube; compare to the model.
5. **Constraint-aware sampling.** Replace post-hoc `repair()` with constrained sampling (projection during reverse diffusion) to reduce validity loss at high guidance.
6. **Multi-objective conditioning.** Add bandwidth, FOM, or thickness as conditioning/targets; consider classifier guidance or Pareto sampling.
7. **Uncertainty quantification.** Ensemble or conformal calibration of RMSE; flag out-of-distribution targets.
8. **Package and test.** Add unit tests for physics limits, schema validation, checkpoint round-trip; publish artifacts with a clear license.
9. **Optional:** free-form topology with a pixel/voxel representation and a 2D solver; distillation/fewer sampling steps for real-time design.

---

## 11. Glossary

| Term | Meaning |
|---|---|
| **Absorptance / absorption coefficient** | Fraction of incident acoustic energy absorbed, \(\alpha \in [0,1]\). Used interchangeably here for normal incidence. |
| **Specific impedance \(Z_s\)** | Surface impedance normalised by \(\rho_0 c_0\); \(\alpha = 1-\lvert(Z_s-1)/(Z_s+1)\rvert^2\). |
| **Thermoviscous losses** | Viscous friction and thermal conduction in the boundary layer of narrow ducts; modelled by complex density/compressibility. |
| **Boundary layer thickness** | \(\sqrt{2\eta/(\rho_0\omega)}\); at 400 Hz it is ~0.109 mm, comparable to narrow channels. |
| **Quarter-wave resonance** | A folded path of effective length \(L\) resonates near \(c_0/(4L)\); the basis of low-frequency absorption in a thin cell. |
| **Coiled-up channel** | A channel folded inside the cell to increase effective path length without increasing thickness. |
| **UCC / NUCC / MNCC** | Uniform / non-uniform / modified non-uniform coiled-up channel families in Zeng et al. |
| **Equivalent channel** | One of the 7 straight ducts used to represent the MNCC's 5 geometric channels in the transmission-line model. |
| **End correction** | Empirical impedance added at a tube mouth, with constants \(\varepsilon,\delta\). |
| **DDPM** | Denoising diffusion probabilistic model; learns to reverse a noise process. |
| **Classifier-free guidance** | Sampling trick combining conditional and unconditional noise predictions with weight \(s\). |
| **Generate-and-filter** | Sample many candidates, re-simulate, keep the best by target RMSE. |
| **Repair / projection** | Map an unconstrained network output onto the feasible geometry set. |
| **RMSE** | Root-mean-square error between spectra; lower is better. |
| **Diversity** | Mean pairwise distance between candidates in standardised design space. |
| **Novelty** | Median distance from generated designs to the nearest training design; compare to held-out designs. |
| **FOM (Eq. 8)** | Paper-style figure of merit: \(\alpha_{\text{avg}}(\Delta f/f_c)(\lambda_{\max}/V^{1/3})\). |
| **Folding factor** | Acoustic path length divided by cell height. |
| **Latin hypercube** | Stratified sampling scheme used for Track B's design space. |
| **LSCALE / ktube / scale** | Calibration constants for effective path/tube length. |

---

## 12. Technical FAQ (interview-ready)

**Q: What problem does this solve, and why diffusion?**
A: Inverse design: target absorption spectrum → cell geometry. Geometry → spectrum is many-to-one, so a regression model learns an averaged, usually invalid geometry. A conditional diffusion model learns the full conditional distribution and returns diverse valid candidates; classifier-free guidance trades accuracy against diversity at inference.

**Q: Why not just use a regression network?**
A: It was implemented as a baseline. It gets RMSE 0.1807 versus 0.0406 (mean) / 0.0146 (best-of-8) for diffusion, because MSE regression collapses the one-to-many map to a mean.

**Q: Where did the labels come from?**
A: A from-scratch analytical thermoviscous transmission-line model from Zeng et al. (2026): rectangular/circular duct loss functions, transfer-matrix impedance chain, empirical end correction. No FEM-labelled data was available. Track A labels 150k designs in ~19 s; Track B labels 60k in ~57 s.

**Q: Walk me through the physics.**
A: \(\psi_v,\psi_h\) from duct geometry and frequency → complex \(\rho_e,C_e\) → \(k,Z_c\) → cascade from the rigid back wall through the channels, tube, and end correction → \(Z_s\) → \(\alpha=1-|(Z_s-1)/(Z_s+1)|^2\). Quarter-wave resonance in the folded path explains low-frequency absorption in a 3.5 mm cell.

**Q: How did you make the simulator fast?**
A: \(\psi\) depends only on width/diameter and frequency, so tabulate once on fine grids and linearly interpolate. Vectorise over designs and frequency; chunk large batches. This turns 10⁵ labels into seconds/minutes. Batch vs loop differs by 2.41e−05 in Track A (interpolation), ~1e−9 in Track B on published units.

**Q: Explain the dataset enrichment.**
A: Random geometries are rarely broadband absorbers. Five rounds: select the top 3,000 by mean \(\alpha_{400-800}\), perturb each by ~10 % log-normal, keep valid offspring, re-simulate. After dropping designs with max \(\alpha \le 0.5\), 206,508 training designs remain; 17,241 have mean \(\alpha_{400-800}>0.7\). The 2,000-design test set is random and never enriched, so evaluation stays honest.

**Q: What is classifier-free guidance and how does `scale` behave?**
A: During training, 10 % of condition vectors are replaced by a learned null embedding. At sampling, \(\epsilon=\epsilon_u+s(\epsilon_c-\epsilon_u)\). \(s=0\) ignores the target, \(s=1\) is standard conditional, \(s>1\) follows the target more strictly but reduces validity/diversity. The sweep chose 1.0 (best mean; 2.0 matches best-of-8 but slightly worse mean).

**Q: Why 200 steps and a cosine schedule?**
A: Cosine gives a smoother signal-to-noise decay than linear and is standard for quality; 200 steps is a quality/speed compromise. Sampling 64 candidates takes seconds on CPU.

**Q: What does `repair()` do?**
A: Projects the denoiser's unconstrained output onto the feasible set: exact projection preserving the 37.5 mm width sum with per-channel minima; clipping for gaps and tube; coupled constraints \(d_2 \le w_1-1\), \(l_0 \le 49-g_1-3\). Every returned design is feasible for the family.

**Q: Explain generate-and-filter.**
A: Diffusion proposes many plausible candidates; the same physics model re-simulates each and ranks by RMSE to the target. It corrects sampling error and turns a distributional model into a reliable shortlist, but accuracy is capped by forward-model fidelity.

**Q: How do you know it isn't memorising?**
A: Novelty test: median distance to the nearest training design is 1.265 for generated designs vs 1.246 for unseen held-out designs (standardised units). Non-uniqueness analysis also shows different geometries with near-identical spectra (RMSE 0.025, design distance 8.0 vs typical 4.8), so the one-to-many structure is real.

**Q: What are the limitations?**
A: Parametric topology only; analytical labels, not FEM/measurement; single cell, so no flat 0.9 plateau; wide compliance channels outside the calibrated width range; frequency shifts beyond ~6 % degrade; no uncertainty quantification; Track B model not trained yet.

**Q: How would you improve it?**
A: FEM-in-the-loop/active learning; differentiable or neural surrogate for high-fidelity labels; free-form topology with a 2D solver; constraint-aware diffusion instead of post-hoc repair; multi-objective conditioning; distillation for fewer steps; uncertainty quantification before manufacturing.

**Q: How is the model shipped and how do you prevent silent breakage?**
A: One checkpoint bundles weights, standardisation, architecture, timestep count, and physics constants. `load()` validates all of them against the module and raises on mismatch (or warns with `strict=False`). The demo is inference-only, so it cannot overwrite artifacts. A reload test reproduces identical samples from the same seed.

**Q: What's the role of `mu`/`sd`?**
A: Design dimensions have different scales; standardising to zero mean/unit variance stabilises DDPM training and makes the noise process isotropic. They are stored in the checkpoint so inference matches training.

**Q: Why does Track B exist if Track A works?**
A: Track A's geometry is not the paper's; it invented a serpentine family and fitted a global constant on the same units it later called verification. Track B reproduces the paper's actual MNCC parameterisation and effective-length formulas, calibrates on UCC/NUCC, and validates on held-out MNCC (2.1 % mean error). It is the honest dataset for future generative work.

---

## 13. Resume / portfolio kit

> Use only claims you can defend. This kit is written to be truthful for this repo as of 2026-11-26. Do not claim fabrication, measurement, FEM validation, or a trained Track B model.

### 13.1 One-line summaries

**Short (resume headline):**
> Generative AI for acoustic metamaterials: conditional diffusion models that design ultraslim sound absorbers from target absorption spectra, trained on 200k+ physics-labelled geometries.

**Medium (portfolio card):**
> Built an end-to-end generative inverse-design pipeline for 3D-printable acoustic metamaterials: a from-scratch thermoviscous acoustics simulator labels 200k+ cell geometries, a 1.54M-parameter conditional DDPM proposes candidates from a target spectrum, and physics re-simulation ranks them. Best-of-8 spectral RMSE 0.015 vs 0.021 for retrieval and 0.181 for regression. Also reproduced a 2026 paper's MNCC dataset (60k pairs, 2.1% held-out resonance error).

**Technical (GitHub description):**
> Conditional DDPM + thermoviscous transmission-line simulator for inverse design of ultraslim acoustic metamaterial cells; physics-labelled dataset, generate-and-filter inference, baselines, and a paper-faithful MNCC dataset reproduction.

**2-minute spoken pitch:**
> This project inverts an acoustic design problem. The forward problem — geometry to absorption spectrum — is solved by a thermoviscous transmission-line model I implemented from a 2026 paper. The inverse problem is one-to-many, so instead of a regression model I trained a conditional diffusion model on about 200,000 physics-labelled designs. At inference it proposes candidates, and the same physics model re-simulates and ranks them. On held-out targets the best-of-8 spectral RMSE is 0.015, better than nearest-neighbour retrieval at 0.021 and far better than regression at 0.18. I also went back and reproduced the paper's actual MNCC design space and physics, calibrated on one family and validated on a held-out family at 2.1 % resonance error, and exported a 60,000-design dataset. The honest limitation is that labels are analytical, not FEM or measured, so the next step is FEM-in-the-loop validation and training the diffusion model on the paper-faithful dataset.

### 13.2 Resume bullets (choose 3–5)

1. **Built an end-to-end generative inverse-design pipeline** (Python/PyTorch) mapping 81-point absorption spectra (200–1000 Hz) to 13-parameter acoustic-cell geometries; trained a **1.54M-parameter conditional DDPM** on **206,508** physics-labelled designs with a cosine schedule and classifier-free guidance.
2. **Implemented a vectorised thermoviscous acoustics simulator** (rectangular/circular duct loss models, transfer-matrix impedance chain, end corrections) with lookup-table acceleration; labelled **150,000 designs in 19 s** and verified against analytical limits and a loop reference.
3. **Designed an evolutionary data-enrichment pipeline** (5 rounds; top-3,000 × 10 perturbations) that raised high-performance designs to **17,241** while keeping a **2,000-design** held-out test set.
4. **Added generate-and-filter inference** (64 candidates by default; 8 per target in the main evaluation): diffusion candidates re-simulated and ranked by spectral RMSE; achieved **best-of-8 RMSE 0.0146** vs **0.0212** for nearest-neighbour retrieval and **0.1807** for a regression baseline, with novelty comparable to unseen designs.
5. **Reproduced the dataset and physics of a 2026 peer-reviewed paper**: implemented the MNCC 7-equivalent-channel model, calibrated two constants on UCC/NUCC and validated on held-out MNCC (**2.1 % mean resonance-frequency error**), and generated **60,005** design–spectrum pairs with train/val/test splits and a dataset card.
6. **Shipped a reusable inference library and documentation**: checkpoint validation for architecture, diffusion steps and physics constants; model card, usage guide, troubleshooting, and a bit-identical reload test.

### 13.3 Short resume entry (2 lines)

> **Generative design of ultraslim acoustic metamaterials** — Python, PyTorch, NumPy/SciPy
> Built a physics-labelled conditional diffusion pipeline (206k designs, 1.54M-param DDPM) that turns target absorption spectra into candidate cell geometries; best-of-8 spectral RMSE 0.015. Reproduced a 2026 paper's MNCC dataset (60k pairs, 2.1% held-out resonance error).

### 13.4 Long resume entry (project section)

> **Generative Inverse Design of Ultraslim Acoustic Metamaterials** — Research project, 2026
> - Implemented a thermoviscous acoustic transmission-line simulator from a 2026 paper (rectangular/circular duct losses, transfer-matrix impedance chain, empirical end corrections) and vectorised it with lookup tables; labelled 150k designs in 19 s.
> - Trained a 1.54M-parameter conditional DDPM (200 steps, cosine schedule, classifier-free guidance) on 206,508 physics-labelled geometries; added generate-and-filter inference and feasibility projection.
> - Evaluated against regression, nearest-neighbour retrieval and random baselines on 60 held-out targets: best-of-8 spectral RMSE 0.0146 vs 0.0212 retrieval and 0.1807 regression; novelty comparable to unseen designs.
> - Reproduced the paper's MNCC design space and physics, calibrated two constants on UCC/NUCC and validated on held-out MNCC (2.1% mean resonance error); exported 60,005 design–spectrum pairs with splits and documentation.
> - Packaged a reusable inference module with strict checkpoint validation and model card; documented limitations (analytical labels, single cell, parametric topology).

### 13.5 Skills and keywords

**Languages / libraries:** Python, PyTorch, NumPy, SciPy, Matplotlib, Jupyter, Git.
**ML:** generative models, denoising diffusion probabilistic models (DDPM), classifier-free guidance, conditional generation, surrogate modelling, baselines and evaluation, data augmentation/enrichment.
**Science / engineering:** acoustics, acoustic metamaterials, thermoviscous losses, transmission-line/impedance modelling, inverse design, sensitivity/robustness analysis, Latin hypercube sampling, evolutionary search.
**Engineering practices:** reproducible notebooks, seeded experiments, checkpoint validation, dataset cards, technical documentation, unit/limit checks.

**ATS keywords:** generative design, diffusion model, inverse design, acoustic metamaterial, sound absorption, thermoviscous acoustics, surrogate model, PyTorch, scientific machine learning, Python, NumPy, data generation, model evaluation.

### 13.6 Claims to avoid (important)

- ❌ "Designed, fabricated, and measured a physical prototype" — no fabrication or measurement.
- ❌ "FEM/COMSOL validated" — labels are analytical.
- ❌ "Published a paper" — the paper is the source, not this work.
- ❌ "State-of-the-art" — no such claim is supported.
- ❌ "Achieved 0.91 broadband absorption" — that is the paper's five-cell assembly, not this project.
- ❌ "Trained on experimental data" — no.
- ❌ "Production-ready design tool" — research prototype.
- ❌ "Trained a diffusion model on the paper-faithful MNCC dataset" — not yet; only the dataset exists.
- ✅ Do say: "physics-labelled synthetic dataset", "generate-and-filter", "best-of-8 RMSE", "held-out resonance error", "research prototype", "no experimental validation yet".

### 13.7 Metrics bank (for resumes and interviews)

| Metric | Value | Context |
|---|---:|---|
| Training designs (Track A) | 206,508 | after enrichment/filtering |
| Random designs labelled | 150,000 in 19 s | Track A |
| Held-out test designs | 2,000 | random only |
| High-performance designs | 17,241 | mean \(\alpha_{400-800} > 0.7\) |
| Model parameters | 1.54 M | DDPM |
| Training | 60 epochs, 166 s CUDA | loss 0.5028 → 0.2402 |
| Best-of-8 RMSE | 0.0146 | 60 targets, guidance 1.0 |
| Retrieval best-of-8 | 0.0212 | baseline |
| Regression RMSE | 0.1807 | baseline |
| Novelty | 1.265 vs 1.246 | generated vs unseen |
| Track B designs | 60,005 | 10-D, 131 freq |
| Track B labelling | 60,000 in 57.1 s | 200–1500 Hz |
| Track B validation | 2.1 % mean, 4.0 % max | held-out MNCC |
| Track B splits | 48,000 / 6,000 / 6,000 / 5 | train/val/test/reference |
| Dataset size | 30 MB | compressed `.npz` |

---

## 14. Agent handbook (read this before editing)

### 14.1 First 10 minutes

1. Confirm the repo root and that `project_content.md` is present.
2. Read §0.1, §1.3, §3, §6.
3. Decide which track the task belongs to. If ambiguous, ask; do not guess.
4. Check whether the required artifacts exist:
   - Track A demo: `deper/mnc_artifacts/mnc_ddpm.pt`, `demo_targets.npz`, `results.json` (the pipeline notebook saves to `mnc_artifacts/` in its working directory; copy it to `deper/` or set `MNC_ARTIFACT_DIR`).
   - Track B: `paper_dataset/mncc_dataset.npz`.
5. Run a read-only sanity check (§6.4) before changing anything.
6. Read §8.3 so you do not repeat known doc/code mismatches.

### 14.2 Invariants

- **Two schemas, never mixed:** Track A is 13-D / 81 freq; Track B is 10-D / 131 freq.
- **Units:** millimetres everywhere in data/API; convert to metres only inside physics.
- **Alpha:** absorptance in \([0,1]\), not dB or percent.
- **Width budgets:** Track A sum = 37.5 mm; Track B `w1+…+w4+w5` = 38 mm.
- **`w5` is derived in Track B.**
- **Track A frequency grid:** 200–1000 Hz, 10 Hz step, 81 points.
- **Track B frequency grid:** 200–1500 Hz, 10 Hz step, 131 points.
- **Feasibility:** every returned design must pass `valid()` / `feasible()` and `repair()`.
- **Checkpoint compatibility:** architecture `{D:13,C:81,h:256,nb:5}`, `tsteps=200`, physics constants. Changing any of these invalidates old checkpoints.
- **Generated files:** `paper_dataset/*` and `mnc_artifacts/*` are outputs; regenerate, don't hand-edit.

### 14.3 Pitfalls

- **Do not run `mnc_demo.ipynb` expecting it to work** — the artifacts are missing. Restore or retrain first.
- **Do not pass Track A designs to `alpha_batch_mncc`** or Track B designs to `alpha_batch`; shapes may coincidentally fit (e.g., a 10-D slice), producing nonsense.
- **Do not edit the wrong notebook variant.** Canonical Track A: root `MNCC_diffusion_pipeline.ipynb`; canonical Track B: `paper_dataset_reproduction.ipynb`.
- **Do not trust prose over outputs.** See §8.3.
- **Do not claim 1e−16** for Track A batch-vs-loop; it is 2.41e−05.
- **Do not claim NUCC-3 is excluded** from the Track B fit; the code includes it.
- **Do not `torch.load` untrusted checkpoints** with `weights_only=False`.
- **Do not commit large artifacts** without checking `.gitignore` and repo size.
- **Do not use `strict=False` casually**; it hides physics drift.
- **Do not treat Track B's dataset as measured data.**

### 14.4 Safe commands

```bash
cd /Users/parthdabhi/sandboxed_dir/GAI

# Environment
.venv/bin/python -c "import numpy, scipy, matplotlib, torch; print('ok')"

# Track A physics smoke test (no artifacts needed)
.venv/bin/python -c "
import sys; sys.path.insert(0, 'deper/src')
import mnc_inference as m
print(m.D, m.NF, m.FREQ[0], m.FREQ[-1], m.AVAIL)
"

# Track B dataset smoke test
.venv/bin/python -c "
import numpy as np, json
d = np.load('paper_dataset/mncc_dataset.npz', allow_pickle=True)
print({k: d[k].shape for k in d.files})
print(json.loads(str(d['meta']))['calibration'])
"

# Notebooks
.venv/bin/jupyter lab
```

### 14.5 Definition of done for a change

- [ ] The affected notebook runs top-to-bottom without errors.
- [ ] Physics changes: batch-vs-loop check still passes; \(\alpha \in [0,1]\); published-unit error table reported.
- [ ] ML changes: evaluation on the same 60 targets / 8 candidates; baselines unchanged; novelty reported.
- [ ] Data changes: schema documented; splits preserved; no leakage between train/val/test.
- [ ] Checkpoint changes: `load()` still validates; reload test reproduces samples.
- [ ] Docs updated, including `project_content.md` §8.3 if a discrepancy is fixed.
- [ ] No generated artifacts accidentally committed.

### 14.6 If asked to extend to Track B (most likely task)

Suggested plan:

1. Load `X`, `A` from `paper_dataset/mncc_dataset.npz`; use `split == 'train'` for training, `val` for early stopping, `test` for evaluation; keep `reference` out.
2. Reuse `Denoiser` with `D=10`, `C=131` (or condition on 400–900 Hz only, `C=51`).
3. Implement `repair_mncc(x)`:
   - enforce width budget and minima;
   - clip `d2`, `l0`, panel lengths;
   - enforce `feasible()` constraints.
4. Standardise designs with train-set `mu/sd`; condition spectra with `(a-0.5)/0.3`.
5. Train with the same schedule/training recipe; evaluate with `alpha_batch_mncc`.
6. Report RMSE, diversity, novelty, guidance sweep, robustness, and design metrics in the paper's space.
7. Save artifacts with a versioned checkpoint and a model card; include the calibration constants in the checkpoint metadata.

---

## Appendix A — Evidence map

| Claim | Evidence |
|---|---|
| 150,000 random designs in 19 s; best mean α 0.73 | `MNCC_diffusion_pipeline.ipynb`, cell 12 output |
| 206,508 training designs; 17,241 high-performance; 2,000 test | same cell |
| 1.54 M parameters; 60 epochs; loss 0.5028 → 0.2402; 166 s | cell 18 output |
| Batch-vs-loop max difference 2.41e−05 | cell 10 output |
| UCC peak comparison (350/272/1162/228/786 Hz) | cell 15 output |
| Main comparison table | cell 27 output |
| Novelty 1.265 vs 1.246 | cell 28 output |
| Non-uniqueness 0.025 / 8.0 vs 4.8 | cell 30 output |
| Guidance sweep table | cell 31 output |
| Robustness table | cell 32 output |
| Hand-made targets table | cell 33 output |
| Design metrics table | cell 37 output |
| Reload difference 0.00e+00 | cell 39 output |
| Calibration ktube=0.459, scale=0.983, mse=0.0029 | `paper_dataset_reproduction.ipynb`, cell 12 output |
| Calibration/validation error table | cell 13 output |
| Batch-vs-loop ~1e−9; tables 9 s | cell 16 output |
| Design-space ranges; acceptance 0.808; distributions | cell 18 output |
| 60,000 designs in 57.1 s; dataset stats; splits | cell 20 output |
| Dataset schema and calibration metadata | cell 26 output; `paper_dataset/mncc_dataset.npz` |
| Physics constants, design constraints, DDPM, metrics | `deper/src/mnc_inference.py` lines 41–753 |
| Paper citation and reproduced tables | `paper_dataset/dataset_card.md`; `paper_dataset/reference_units.csv`; PDFs |

---

## Appendix B — Citation and attribution

**Source paper (physics and design family):**

> K. Zeng, Z. Li, Z. Guo, Y. Chen, G. Yang, C. Hu, B. Assouar, Z. Wang. *3D printed broadband ultraslim sound-absorbing metamaterial via high dissipation.* **Virtual and Physical Prototyping** 21(1), e2669702 (2026). doi: [10.1080/17452759.2026.2669702](https://doi.org/10.1080/17452759.2026.2669702).

**This project's code/docs:**

- Public repo: `https://github.com/parthdabhi1618/acoustic-metamaterial-diffusion`
- Track A repo snapshot: branch `main`, commit `37058bc` (2026-11-20); `docs/interview_prep.md` is untracked.
- Track A code: `deper/src/mnc_inference.py`; pipeline: `MNCC_diffusion_pipeline.ipynb`.
- Track B code/data: `paper_dataset_reproduction.ipynb`, `paper_dataset/`.
- Documentation: `deper/docs/how_to_use_this_model.md`, `deper/docs/interview_prep.md`, this file.

**Author/owner:** the GitHub remote is `parthdabhi1618`; the local user is `parthdabhi`. Add the preferred name/affiliation when reusing this document.

**License:** no license file is present in the repo. Before publishing or sharing, add one (e.g., MIT for code, CC BY 4.0 for docs/data) and check the paper's terms for any reproduced figures/tables.

---

## Appendix C — Changelog

| Date | Change |
|---|---|
| 2026-11-26 | Created this standalone dossier. Consolidated Track A and Track B, audited executed notebook outputs, documented schemas, commands, discrepancies, resume kit, and agent handbook. |

---

*End of file.*
