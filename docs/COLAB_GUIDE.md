# Colab guide — MNCC DDPM pipeline

This guide assumes the repository is uploaded unchanged. The notebook needs only
`data/mncc_dataset.npz` and `src/mncc_inference.py`, both of which are in the
repo.

## 1. Upload the repo to Drive

Upload the entire `mncc-ddpm` folder to:

```text
MyDrive/mncc-ddpm/
├── notebooks/
│   ├── MNCC_DDPM_pipeline.ipynb
│   └── mncc_demo.ipynb
├── src/mncc_inference.py
└── data/mncc_dataset.npz
```

Keep the relative paths. The dataset is about 30 MB; the whole repo is about
32 MB. The notebooks find the repo root automatically from their own working
directory, so no path editing is needed.

## 2. Open the notebook

In Colab: **File → Open notebook → Google Drive → mncc-ddpm → notebooks →
MNCC_DDPM_pipeline.ipynb**.

If you upload the folder somewhere else or open a copy from `/content`, set the
project directory in the setup cell:

```python
PROJECT_DIR_OVERRIDE = "/content/drive/MyDrive/mncc-ddpm"
```

or set the environment variable `MNCC_PROJECT_DIR`. The override must point at
the folder that contains `src/`, not at `notebooks/`.

## 3. Choose a runtime

**Runtime → Change runtime type → T4 GPU** is recommended. CPU works but is
slower. Check the printed `device` line in Part 0.

## 4. Run all

**Runtime → Run all.** Approve the Drive mount prompt.

Expected flow:

| Part | What you see | Typical time |
|---|---|---|
| 0 | project, dataset and artifact paths; device | seconds |
| 1 | dataset checks, split shapes, dataset overview figure | seconds |
| 2 | design ranges, repair check, loss tables, labeller check | ~10 s (table build) |
| 3 | training log with train/val loss every 10 epochs | 3–8 min on T4 |
| 4 | gallery and design card for one target | seconds |
| 5 | regression baseline, main comparison, novelty, non-uniqueness, guidance sweep, robustness, hand-made targets | 1–3 min |
| 6 | generated and original design cards, metrics table | seconds |
| 7 | artifact save, exact reload test, `run_summary.md`, Drive backup | seconds |

## 5. Where results land

During the run:

```text
/content/mncc_artifacts/
├── mncc_ddpm.pt
├── demo_targets.npz
├── results.json
├── run_summary.md
└── figures/
```

At the end (and immediately after training), the folder is copied to:

```text
MyDrive/mncc-ddpm/mncc_artifacts/
```

The checkpoint is saved twice on purpose: once right after training, so a
late-session disconnect does not lose the model, and once at the end with
`results.json` and `demo_targets.npz`.

## 6. Run the inference demo

Open `notebooks/mncc_demo.ipynb` and run all. It loads the trained artifacts,
generates designs for a stored held-out target, a +5 % shifted target, and a
custom two-peak target.

The demo looks for `mncc_artifacts/` at the repo root, so the committed
artifacts work out of the box.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Could not find the bundle` | Set `PROJECT_DIR_OVERRIDE` to the absolute repo path (the folder containing `src/`); make sure `src/mncc_inference.py` is inside it |
| `dataset not found: .../data/mncc_dataset.npz` | Re-upload `data/mncc_dataset.npz`; do not rename the `data` folder |
| Drive mount prompt does not appear | Re-run Part 0; in Colab use **Runtime → Run all**, or mount manually with `drive.mount('/content/drive')` |
| `ModuleNotFoundError: mncc_inference` | The `src` path was not added; re-run Part 0 and confirm the project path |
| Training is slow | Confirm **Runtime → Change runtime type → T4 GPU**; `torch.cuda.is_available()` should be `True` |
| Session disconnected | Re-open the notebook and run Part 0; the checkpoint from the training cell is in `MyDrive/mncc-ddpm/mncc_artifacts`. To evaluate without retraining, restore it and skip Part 3 |
| `ValueError: physics constants ... differ` | `src/mncc_inference.py` was edited after training; restore the original file or retrain |
| `mncc_ddpm.pt not found` in the demo | Run the full pipeline first, or copy `mncc_artifacts/` to the repo root |
| Out of memory | The model is small; reduce `BATCH_SIZE` (e.g. 256) or the number of candidates. The loss tables are the largest item (~45 MB, plus transient buffers) |
| RMSE stays high | Check the target is realistic and inside 400–900 Hz; use more candidates and guidance 1.0. A flat 0.9 plateau is not reachable by a single cell |

## Local (non-Colab) run

```bash
git clone <your-repo-url> mncc-ddpm
cd mncc-ddpm
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Open `notebooks/MNCC_DDPM_pipeline.ipynb`, set `BACKUP_TO_DRIVE = False` if
desired (it is already `False` outside Colab), and run all. Artifacts go to
`mncc_artifacts/` at the repo root.
