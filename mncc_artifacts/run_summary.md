# MNCC conditional DDPM - run summary

- dataset: `mncc_dataset.npz` (Track B reproduction)
- training designs: 48000 | validation: 6000 | test: 6000
- conditioning band: 400-900 Hz (51 points)
- epochs: 150 | final train loss: 0.2693 | best val loss: 0.2471 (epoch 149)
- parameters: 1.53 M
- guidance used for the main comparison: 1.0
- full-band diffusion RMSE (200-1500 Hz): mean 0.0091 | best-of-8 0.0043

## Main comparison (60 held-out targets, 8 candidates)

| method | RMSE mean | RMSE best-of-8 | diversity |
|---|---:|---:|---:|
| Diffusion (DDPM) | 0.0116 | 0.0056 | 2.85 |
| Regression MLP (1 design) | 0.0484 | 0.0484 | 0.00 |
| Nearest-neighbour retrieval | 0.0344 | 0.0240 | 3.40 |
| Random training designs | 0.4002 | 0.2426 | 4.41 |

## Novelty

- median nearest-training distance, generated: 1.138
- median nearest-training distance, unseen test: 1.132

## Guidance sweep

| scale | RMSE mean | RMSE best-of-8 | diversity |
|---:|---:|---:|---:|
| 0.0 | 0.3927 | 0.2331 | 4.37 |
| 1.0 | 0.0129 | 0.0051 | 2.85 |
| 2.0 | 0.0821 | 0.0100 | 3.58 |
| 3.0 | 0.2631 | 0.0432 | 5.07 |
| 4.0 | 0.3785 | 0.1656 | 5.78 |

## Design metrics (mean of 60 targets)

| metric | generated | original |
|---|---:|---:|
| mean_alpha_400_800 | 0.74 | 0.74 |
| band_width_Hz | 144.50 | 144.00 |
| band90_width_Hz | 33.67 | 33.33 |
| lambda_over_thickness | 12.20 | 12.35 |
| FOM_paper_eq8 | 6.27 | 6.37 |
| folding_factor | 3.17 | 3.19 |

Artifacts: `mncc_ddpm.pt`, `demo_targets.npz`, `results.json`, `figures/`.
