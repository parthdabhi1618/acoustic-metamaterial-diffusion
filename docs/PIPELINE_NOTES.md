# Pipeline notes — adapting the Track A DDPM to Track B (MNCC)

This bundle is a **Track B** pipeline. It reuses the *structure* and *training recipe* of the Track A prototype in `deper/`, but every data contract, physics routine and constraint is the paper-faithful MNCC one. Nothing is shared at runtime with Track A.

## 1. Why a separate bundle

| | Track A (`deper/`) | Track B (this bundle) |
|---|---|---|
| Design vector | 13-D, six-channel serpentine | **10-D** `[w1 w2 w3 w4 l1 l2 l3 l4 d2 l0]` mm |
| Derived quantity | width sum preserved by `repair()` | `w5 = 38 - (w1+w2+w3+w4)` |
| Spectrum | 81 points, 200–1000 Hz | **131 points, 200–1500 Hz** |
| Conditioning | full 81-point spectrum | **400–900 Hz slice, 51 points** |
| Labeller | geometric path rule + global `LSCALE` | seven-equivalent-channel MNCC model + calibrated `ktube` / `scale` |
| Dataset | 206,508 designs, not present in the repo | **60,005 designs, present and read-only** |
| Model | `D=13, C=81`, ~1.54 M parameters | `D=10, C=51`, ~1.53 M parameters |

Passing a 13-D vector to `mncc_inference.alpha_batch_mncc` (or a 10-D vector to the Track A module) fails or, worse, silently produces nonsense. The two modules are deliberately not interchangeable.

## 2. Data contract

`data/mncc_dataset.npz` is copied unchanged from `paper_dataset/mncc_dataset.npz` and is never rewritten.

| Key | Shape | Notes |
|---|---|---|
| `X` | (60005, 10) float32 | mm; column order is `DESIGN_NAMES` |
| `A` | (60005, 131) float32 | absorptance in `[0, 1]` |
| `FREQ` | (131,) float32 | 200 … 1500 Hz, step 10 Hz |
| `w5` | (60005,) float32 | derived width, kept for audit |
| `quality` | (60005,) float32 | mean absorptance 400–800 Hz |
| `bandwidth` | (60005,) float32 | longest `alpha >= 0.7` run [Hz] |
| `split` | (60005,) `<U9` | `train` 48,000 / `val` 6,000 / `test` 6,000 / `reference` 5 |
| `source` | (60005,) `<U9` | `sampled` / `published` |
| `meta` | JSON string | calibration constants, seed, provenance |

Training uses only `split == "train"`. Validation selects the best checkpoint. Test is touched only in evaluation. `reference` (the five published units) is never used for fitting or scoring.

## 3. Conditioning band

The dataset spans 200–1500 Hz, but the calibrated labeller is most trustworthy in the mid band: the paper's own parametric studies and the Track B reproduction use 400–900 Hz as the reliable region, and the wide compliance channels (`w2`, `w5`) fall outside the 0.5–5 mm width range where the duct model is calibrated. Conditioning on all 131 points would ask the model to match regions where the label is least reliable and would also triple the conditioner input for no benefit.

The implementation therefore conditions on the **51 points from 400 to 900 Hz** (`COND_IDX`), and `rmse(..., band=True)` measures error on the same slice. Design metrics are still computed on the full 131-point spectrum. The notebook also prints a separate full-band 200–1500 Hz RMSE for transparency. The notebook states this explicitly so its RMSE is never compared with Track A's 81-point RMSE.

Changing the band means retraining: the checkpoint records `{lo, hi, n}` and `load()` refuses a mismatch.

## 4. Physics port

The module ports the Track B reproduction routines rather than re-deriving them:

- `psi_rect`, `psi_circ` — viscous/thermal loss functions (paper S2–S10), 30 odd modes per direction.
- `props` — complex wavenumber and characteristic impedance.
- `chain` — cascade of rectangular channels with a rigid termination (S14–S17).
- `mncc_channels` — the seven equivalent channels of Table S2, verbatim.
- `alpha_one` — loop reference implementation for one design.
- `alpha_batch_mncc` — vectorised version used for dataset labelling and evaluation.

Numerical details that matter:

- The loss functions are **tabulated** once on a width grid (0.5–45 mm, 0.05 mm) and a diameter grid (0.8–3.6 mm, 0.01 mm), on a 2 Hz grid from 100 to 2500 Hz, then linearly interpolated. This is the same 2 Hz tabulation the reproduction used; the 10 Hz dataset grid is obtained by subsampling (`FI`), which reproduces the stored labels to **4 × 10⁻⁷**.
- `KTUBE = 0.45878906249999996` and `SCALE = 0.9828125000000001` are the Track B calibration, fitted on UCC/NUCC and validated on held-out MNCC. End-correction defaults are `EPS = 3.0`, `DEL = 0.3`.
- The published units keep their own `eps`/`delta` from Table S3 where available. The batch and loop implementations agree to **~10⁻⁹** on all five MNCC units.
- Table build is lazy (first physics call) and takes ~8–9 s. `build_tables()` is idempotent per process.

## 5. Design space and `repair`

The box is the paper's sampling box:

| | min | max |
|---|---:|---:|
| `w1` | 2.5 | 5.0 |
| `w2` | 17.5 | 26.5 |
| `w3` | 1.0 | 2.0 |
| `w4` | 1.0 | 2.0 |
| `l1` | 15 | 45 |
| `l2` | 0.5 | 3.0 |
| `l3` | 15 | 45 |
| `l4` | 0.5 | 15 |
| `d2` | 1.0 | 3.0 |
| `l0` | 1.5 | 15 |

`feasible()` keeps the paper's acceptance rules: `w5 >= 1`, `w1,w3,w4 >= 1`, `L1 >= 0.5`, `L4 >= 2`, `L6 >= 2`, `L2,L3,L5 > 0`. The box acceptance rate is **0.808**.

`repair()` exploits two facts:

1. The box already satisfies the 38 mm width budget: `max(w1+w2+w3+w4) = 35.5`, so `w5 >= 2.5` always. No width projection is needed.
2. Only two coupled length constraints can fail:
   - `L1 = 49 - l0 - l1 >= 0.5` ⇔ `l0 + l1 <= 49` (using `T1 = 0.5`),
   - `L6 = 49 - l3 - l4/2 + w4/2 >= 2` ⇔ `l3 + l4/2 <= 47 + w4/2`.

The projection clips to the box, reduces `l1` (then `l0`) for the first constraint, and reduces `l4` (then `l3`) for the second, with a `10⁻⁶` mm margin against floating-point round-off. The other constraints hold automatically for any box point after this projection. Verified on 100,000 uniform box samples and on perturbed training designs: **100 % feasible, 100 % inside the box**.

## 6. Model and training recipe

Unchanged from Track A except for the input/output sizes:

- Epsilon-prediction residual MLP: `10 → 256`, sinusoidal step embedding, spectrum conditioner `51 → 256`, learned null embedding, five pre-norm residual blocks, `256 → 10`. **1.53 M parameters.**
- Cosine noise schedule, `T = 200`.
- Classifier-free guidance with 10 % condition dropout; `scale=1.0` is plain conditional sampling.
- AdamW, lr `1e-3`, weight decay `1e-4`, OneCycleLR, batch 512, 150 epochs, gradient clipping 1.0.
- Validation loss every 10 epochs with a fixed noise draw; best-validation weights restored.
- Design standardisation (`mu`, `sd`) and spectrum scaling `(alpha - 0.5) / 0.3` are stored in the checkpoint.

## 7. Generate-and-filter

`generate_designs(target, n, scale, n_candidates)`:

1. sample `n_candidates` designs from the DDPM,
2. `repair()` them into the feasible set,
3. re-simulate with `alpha_batch_mncc`,
4. rank by RMSE on 400–900 Hz and return the best `n`.

The physics model is both labeller and verifier. This is the same generate-and-filter pattern as Track A, but the ranking band and the labeller are Track B's.

## 8. Verification performed locally

The bundle was checked without running the full pipeline:

| Check | Result |
|---|---|
| Dataset schema / splits / NaNs | 60,005 designs; 48,000 / 6,000 / 6,000 / 5; no NaNs |
| Re-simulation vs stored labels (8 train designs) | max abs error **4.1 × 10⁻⁷** |
| Batch vs loop physics on published MNCC units | max abs error **1.2 × 10⁻⁹ … 7.2 × 10⁻⁹** |
| `repair()` on 100,000 uniform samples | 100 % feasible, 100 % in box |
| `repair()` on perturbed training designs | 100 % feasible, 100 % in box |
| Tiny 2-epoch smoke training + sampling | runs, all sampled designs feasible |
| Checkpoint save → load → resample with same seed | **bit-identical** samples |
| Notebook JSON + every code cell parses | valid, unexecuted |

**Full run:** the 150-epoch training, the 60-target evaluation and every figure
in this repository come from a single Colab T4 run recorded in
`notebooks/MNCC_DDPM_pipeline_executed.ipynb` (24 code cells, executed in order,
no errors). Its numbers are in `mncc_artifacts/results.json`.

## 9. File map

| File | Role |
|---|---|
| `notebooks/MNCC_DDPM_pipeline.ipynb` | full pipeline, Parts 0–8 |
| `notebooks/MNCC_DDPM_pipeline_executed.ipynb` | the same notebook with a real run's outputs |
| `notebooks/mncc_demo.ipynb` | inference-only demo, needs `mncc_artifacts/` |
| `src/mncc_inference.py` | physics, design space, DDPM, sampling, metrics, plots, checkpoint I/O |
| `data/mncc_dataset.npz` | reproduced dataset, read-only |
| `data/reference_units.csv` | nine published units and model predictions |
| `data/dataset_card.md` | dataset provenance and caveats |
| `docs/COLAB_GUIDE.md` | upload, runtime, troubleshooting |
| `docs/MODEL_CARD.md` | intended use, recipe, evaluation protocol, limitations |

## 10. Safe modifications

- **More/fewer epochs:** edit `EPOCHS` in Part 0. 100–200 is the useful range for 48k designs; the checkpoint records the value.
- **Different guidance at evaluation:** edit `GUIDANCE`. The sweep in Part 5 already covers 0–4.
- **Different conditioning band:** edit `COND_LO` / `COND_HI` in `src/mncc_inference.py`, then retrain. Existing checkpoints will be rejected by `load()` on purpose.
- **Different architecture:** edit `Denoiser` defaults and the `arch` dict in `save_artifacts` / `load` together. A checkpoint whose `arch` does not match is rejected.
- **Do not** change `KTUBE`, `SCALE`, `EPS`, `DEL`, `H`, `WCELL`, `T`, `T0`, `T1` or `WSUM` after training: the checkpoint stores them and `load()` raises unless `strict=False`. Re-simulating with different constants would make the reported RMSE meaningless.
- **Do not** edit the dataset in place. Regenerate it with `paper_dataset_reproduction.ipynb` if you need a different sampling box, then update `data/`.
