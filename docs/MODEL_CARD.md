# Model card — MNCC conditional DDPM

## Overview

| Item | Value |
|---|---|
| Task | Inverse design: target absorption spectrum → MNCC cell geometry |
| Method | Conditional denoising diffusion probabilistic model (DDPM), epsilon-prediction |
| Design space | 10-D, `[w1 w2 w3 w4 l1 l2 l3 l4 d2 l0]` mm; `w5 = 38 - (w1+w2+w3+w4)` |
| Spectrum | 131 points, 200–1500 Hz, 10 Hz step; absorptance in `[0, 1]` |
| Conditioning | 51-point slice, 400–900 Hz |
| Architecture | residual MLP, width 256, 5 blocks, ~1.53 M parameters |
| Diffusion | cosine schedule, `T = 200`, classifier-free guidance |
| Data | 48,000 train / 6,000 val / 6,000 test designs; 5 published reference units held out |
| Labeller | calibrated thermoviscous transmission-line model (Zeng et al. 2026) |
| Inference | generate-and-filter: sample N, re-simulate, rank by spectral RMSE |

## Intended use

Research prototype for generative inverse design of single-cell ultraslim acoustic absorbers in the paper's MNCC family. Useful for generating diverse candidate geometries from a target spectrum, for comparing generative models with retrieval/regression baselines, and as a starting point for FEM-in-the-loop or experimental validation.

**Not** a production design tool. Do not fabricate a generated geometry without independent simulation and measurement.

## Training data

`data/mncc_dataset.npz` is the Track B reproduction:

- 60,000 Latin-hypercube designs over the paper's sampling box, labelled with the calibrated model; 5 published MNCC units appended with their own `eps`/`delta` where available.
- Splits are by design: 48,000 train, 6,000 val, 6,000 test, 5 reference.
- The model trains only on `split == "train"`. Validation is used for the best-checkpoint selection; test is used only for evaluation; `reference` is never used.
- Labels are analytical model predictions, not FEM or measurements. The model's own end-correction constants (`eps`, `delta`) were fitted by the paper to COMSOL, and `ktube`/`scale` were fitted on UCC/NUCC and validated on held-out MNCC (2.1 % mean resonance-frequency error).

## Training recipe

- Standardise each design dimension with the training mean/std; spectra conditioned as `(alpha - 0.5) / 0.3` on the 400–900 Hz band.
- AdamW, lr `1e-3`, weight decay `1e-4`, OneCycleLR.
- 150 epochs, batch 512, gradient clipping 1.0, 10 % condition dropout.
- Validation loss evaluated every 10 epochs with a fixed noise draw; best-validation weights restored.
- Seeds fixed (`SEED = 0`). GPU nondeterminism can still change the exact loss curve.

## Evaluation protocol

- 60 best-absorbing held-out test spectra (by mean absorptance 400–800 Hz).
- 8 candidates per target at guidance `1.0`, all re-simulated with the same labeller.
- Baselines: regression MLP (one design), nearest-neighbour retrieval (8 training designs), random training designs.
- Metrics: spectral RMSE on 400–900 Hz (mean and best-of-8), a separate full-band 200–1500 Hz RMSE for transparency, and diversity (mean pairwise distance in standardised design space).
- Additional analyses: novelty (median nearest-training distance), non-uniqueness (near-identical spectra with different geometries), guidance sweep `0–4`, frequency-shift robustness `0–15 %`, hand-made feasible/infeasible targets, design metrics over 60 targets.

The numbers from the recorded run are in `mncc_artifacts/results.json` and
`mncc_artifacts/run_summary.md`. Headline (60 targets, 8 candidates, 400–900 Hz
band): diffusion **0.0116** mean / **0.0056** best-of-8 RMSE, versus **0.0484**
for the regression baseline and **0.0344** / **0.0240** for nearest-neighbour
retrieval. Full-band (200–1500 Hz) diffusion RMSE is **0.0091** / **0.0043**.

## Inputs and outputs

**Input:** a 131-point target absorptance spectrum on `FREQ` (200–1500 Hz). The model uses the 400–900 Hz slice; values outside `[0, 1]` are not meaningful.

**Output:** `(K, n, 10)` feasible designs after `repair()`, plus their re-simulated 131-point spectra and RMSE ranking. Every returned design passes `feasible()`.

## Limitations

- **Analytical labels.** Absolute absorptance levels inherit the labeller's bias; resonance frequencies are more reliable.
- **Parametric family only.** No new connectivity/topology; dimensions of a fixed MNCC layout.
- **Single cell.** The paper's broadband 0.91 result uses five coupled cells; a single cell cannot reach a flat 0.9 plateau.
- **Wide compliance channels.** `w2` and `w5` can exceed the paper's calibrated 0.5–5 mm width range; labels there are approximate.
- **Conditioning band.** The model is trained on 400–900 Hz; targets shifted beyond ~6–10 % degrade.
- **No uncertainty quantification.** RMSE is a ranking score, not a calibrated confidence interval.
- **Checkpoint is a pickle.** `mncc_ddpm.pt` must be loaded only from a trusted source (`torch.load(..., weights_only=False)`).
- **Schema isolation.** This model is Track B only (10-D / 131). It is incompatible with Track A (13-D / 81).

## Ethical / professional framing

This is a research prototype on a synthetic, physics-labelled dataset. Do not present generated geometries as manufacturable, do not claim FEM or experimental validation, and do not present the source paper's measured five-cell results as this model's results.

## Provenance

- Physics and design family: Zeng et al., *Virtual and Physical Prototyping* 21(1), e2669702 (2026), doi:10.1080/17452759.2026.2669702.
- Dataset reproduction: `paper_dataset_reproduction.ipynb` (Track B), described in `project_content.md` §5–§6.
- Pipeline and module: this bundle (`MNCC_DDPM_pipeline.ipynb`, `src/mncc_inference.py`).
