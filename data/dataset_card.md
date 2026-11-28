# MNCC acoustic-metamaterial dataset

Reproduced from K. Zeng et al., *3D printed broadband ultraslim sound-absorbing metamaterial via
high dissipation*, Virtual and Physical Prototyping 21(1), e2669702 (2026),
doi:10.1080/17452759.2026.2669702, and its Supplementary Information (S2-S3, Tables S1-S7).

## Content
- `X` (n, 10): MNCC design vector [w1 w2 w3 w4 l1 l2 l3 l4 d2 l0] in mm.
  `w5 = 38.0 - (w1+w2+w3+w4)` is derived and stored separately.
- `A` (n, 131): normal-incidence absorptance on `FREQ` = 200-1500 Hz, 10 Hz step.
- `quality`: mean absorptance over 400-800 Hz. `bandwidth`: longest run with alpha >= 0.7.
- `split`: train / val / test (by design) plus `reference` (the paper's published units).
- `source`: `sampled` (Latin hypercube over the paper's design space) or `published`.

## Physics
Thermoviscous duct model of the paper: complex density and wavenumber from psi_v, psi_h
(S2-S10), cascade of lossy ducts with a rigid termination (S14-S17), empirical tube end correction
with eps, delta from Table S3, alpha = 1 - |(Zs-1)/(Zs+1)|^2. The MNCC uses the seven equivalent
channels of Table S2 verbatim.

## Calibration
One family is used for calibration (UCC + NUCC, 6 units / 12 published peaks) and a different
family for validation (MNCC, 3 units / 6 peaks):
- ktube = 0.459 (effective tube length / l0)
- scale = 0.983 (effective channel-length multiplier)
Mean |frequency error|: 4.0 % on calibration, 2.1 % on validation.

## Caveats
- Labels are **analytical model predictions**, not COMSOL or measurements. The paper's own model is
  semi-empirical (eps, delta were fitted to simulation), so absolute absorptance levels carry that
  uncertainty even where resonance frequencies match.
- Validity of the underlying model per the paper: channel width 0.5-5 mm, channel length 10-50 mm,
  200-1500 Hz. Wide compliance channels (w2, w5 ~ 9-27 mm) are outside the calibrated width range and
  act as lumped compliances; treat their labels as approximate.
- The design space is a box around the published MNCC family, not the full set of printable
  topologies.
