# Kaggle Execution & Team Split Runbook (Level B)

This guide covers how to run all **36 Level B training jobs** (6 methods × 2 datasets × 3 seeds) across **4 Kaggle accounts**, what to verify before and after each run, how to resume interrupted sessions, and what files to save and merge.

---

## 1. Is It Split Across 4 Accounts Yet?

Currently, `experiments/level_b.py` runs one `(dataset, method, seed)` job per command. Nothing in the code restricts which account runs which job, so **yes—you can split the 36 runs evenly across your 4 team Kaggle accounts (9 runs per account)** as planned in Section 7 of the execution plan.

### Recommended 4-Account Work Split (36 Runs Total)

* **Phase 1 (Start immediately on Day 0–1):** `simclr`, `random_k`, `topk`, `dcl`, `hcl` (30 runs total).
* **Phase 2 (Start on Day 2 after Natnael & Welela push `cnpm/engine/bpso_cnpm.py`):** `bpso_cnpm` (6 runs total).

| Account | Priority Day 0–1 (Phase 1) | Phase 2 (`bpso_cnpm`) | Total |
| :--- | :--- | :--- | :---: |
| **Account 1** | `cifar100`: `simclr` (`0, 1, 2`), `random_k` (`0`)<br>`stl10`: `simclr` (`0, 1, 2`), `random_k` (`0`) | `cifar100`: `bpso_cnpm` (`0`) | **9** |
| **Account 2** | `cifar100`: `random_k` (`1, 2`), `topk` (`0, 1`)<br>`stl10`: `random_k` (`1, 2`), `topk` (`0`) | `cifar100`: `bpso_cnpm` (`1`)<br>`stl10`: `bpso_cnpm` (`0`) | **9** |
| **Account 3** | `cifar100`: `topk` (`2`), `dcl` (`0, 1, 2`)<br>`stl10`: `topk` (`1, 2`), `dcl` (`0`) | `cifar100`: `bpso_cnpm` (`2`)<br>`stl10`: `bpso_cnpm` (`1`) | **9** |
| **Account 4** | `cifar100`: `hcl` (`0, 1, 2`)<br>`stl10`: `dcl` (`1, 2`), `hcl` (`0, 1, 2`) | `stl10`: `bpso_cnpm` (`2`) | **9** |

### Execution Priority Order (Per Risk Management Plan)
Run jobs in this order on every account so that if weekly Kaggle GPU hours run short, you naturally follow the fallback rule (keep all 3 seeds of CIFAR-100, reduce STL-10 to 1 seed first):
1. **First:** Account 1 runs `cifar100 simclr seed 0` and `stl10 simclr seed 0` (exports snapshots for Welela's Level A).
2. **Second:** All `cifar100` jobs (`seed 0`, then `seeds 1, 2`).
3. **Third:** `stl10` `seed 0` for all methods.
4. **Fourth:** `stl10` `seeds 1, 2` for all methods.

---

## 2. Kaggle Notebook Setup

On each Kaggle account, create a notebook and configure the **right sidebar -> Session options**:
* **Accelerator:** Select **`GPU P100`** or **`GPU T4 x2`** (not `None`). If this is `None`, `nvidia-smi: command not found` and `torch.cuda.is_available() == False` will happen.
* **Internet:** Toggle **ON** (required for `git clone` and downloading CIFAR-100 / STL-10; if Internet is OFF you will get `Could not resolve host: github.com`).
  * *Note:* Kaggle requires **Account Settings -> Phone verification** before allowing Internet ON. If an account cannot enable Internet, zip the repo + pre-downloaded `data/` locally, upload as a private Kaggle Dataset, add via **Add Input**, and run `!cp -r /kaggle/input/<dataset-name>/* .` instead of `git clone`.
* **Run mode:** Prefer **Save & Run All (Save Version)** for unattended background runs (up to **12 hours** per session, **~30 GPU hours/week** per account).

### Cell 1A — Verify GPU (Python cell)
```python
import torch
assert torch.cuda.is_available(), (
    "NO GPU DETECTED! In Kaggle right sidebar -> Session options -> Accelerator, "
    "select GPU P100 or GPU T4 x2."
)
print("GPU:", torch.cuda.get_device_name(0), "| torch:", torch.__version__, "| cuda:", torch.version.cuda)
```

### Cell 1B — Clone Repo Into `/kaggle/working` (Bash cell, no `cd` needed)
*(Kaggle's `/kaggle/working/` always has a hidden `.virtual_documents/` folder, which makes `git clone ... .` fail. Cloning into `/tmp` and moving `.git` avoids that error and never deletes untracked `checkpoints/`, `logs/`, or `snapshots/`.)*
```bash
%%bash
set -e
rm -rf /tmp/BPSO-CNPM .git
git clone https://github.com/semegn19/BPSO-CNPM.git /tmp/BPSO-CNPM
mv /tmp/BPSO-CNPM/.git .
git reset --hard HEAD
rm -rf /tmp/BPSO-CNPM
git rev-parse --short HEAD
pip install -q pyyaml
```
*(Note: `torch`, `torchvision`, `numpy`, `tqdm`, and `pytest` are already pre-installed on Kaggle.)*

### Cell 2 — Sanity Test Before Training (~20s)
```bash
%%bash
set -e
python -m pytest -v tests/test_ssl_pipeline.py
```
**Check:** Confirm **`6 passed`** (including `cnpm.data` imports). Do not start training if any test fails or errors.

### Cell 3 — Run Your Assigned Training Job(s)
Put `%%bash` and `set -e` at the top of the cell so you can paste commands directly without `!`:
```bash
%%bash
set -e
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method simclr --seed 0 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method simclr --seed 0 --auto-resume
```
* **First-epoch timing check:** Run just 1–2 jobs first and watch the first epoch printout:
  `[cifar100_simclr_seed0] ep 001/100 | loss=... | XX.Xs | ...`
  Multiply `XX.Xs` by `100` (CIFAR-100) or `50` (STL-10) plus ~30s for periodic probing to see how many runs fit in one 12-hour Kaggle session and your 30-hour weekly quota.
* **Do not queue more runs in one notebook than fit inside 11 hours**, so the notebook finishes cleanly and saves its outputs.
* **Do NOT run Phase 2 (`--method bpso_cnpm`) yet** until Natnael & Welela merge `cnpm/engine/bpso_cnpm.py` (otherwise it raises `NotImplementedError`).

---

## 3. Resuming Interrupted Kaggle Sessions

If a notebook hits Kaggle's 12-hour limit or crashes mid-run:
1. Click **Save Version -> Output -> New Dataset** (or download `/kaggle/working` outputs) from the stopped notebook version.
2. In a new notebook session, add that output dataset via **Add Input**, copy `checkpoints/`, `logs/`, and `snapshots/` back into `/kaggle/working/`:
   ```bash
   !cp -r /kaggle/input/<your-prev-output>/checkpoints ./
   !cp -r /kaggle/input/<your-prev-output>/logs ./
   !cp -r /kaggle/input/<your-prev-output>/snapshots ./
   ```
3. Re-run the **exact same command with `--auto-resume`**.
   * `checkpoints/<dataset>_<method>_seed<seed>/last.pt` is saved every 5 epochs (with model, optimizer, scheduler, scaler, and all RNG states).
   * `train.py` automatically prunes any duplicate `.jsonl` epoch lines on resume and continues cleanly from `last_epoch + 1`.

---

## 4. What to Check After Every Run

Run this verification cell before finishing a Kaggle session:

```bash
!ls -lh logs/level_b/
!wc -l logs/level_b/*.jsonl
!tail -n 1 logs/level_b/*.jsonl
```

Verify every item below:
1. **Complete epoch count:**
   * CIFAR-100 `.jsonl` has **100 lines** (`"epoch": 100`).
   * STL-10 `.jsonl` has **50 lines** (`"epoch": 50`).
2. **Valid final metrics on the last line:**
   * `"train_loss"` is finite (not `null` or `NaN`, and lower than epoch 1).
   * `"linear_probe_top1"`, `"linear_probe_top5"`, `"knn_top1"`, `"knn_top5"` are present and non-zero.
   * `"fnr_selected"` and `"mean_hardness"` are present (every 10 epochs on STL-10, every epoch on CIFAR-100).
   * `"sec_per_epoch"` and `"peak_vram_mb"` are positive numbers.
   * `"hardware"` shows the exact `"gpu_name"` (e.g., `Tesla T4` or `Tesla P100-PCIE-16GB`).
   * `"git_commit"` is a real short hash (not `"unknown"`).
3. **Snapshots (Account 1 / `simclr` seed 0 only):**
   ```bash
   !ls -lh snapshots/
   ```
   Confirm these 5 files exist:
   * `cifar100_simclr_seed0_ep010.pt`
   * `cifar100_simclr_seed0_ep050.pt`
   * `cifar100_simclr_seed0_ep100.pt`
   * `stl10_simclr_seed0_ep010.pt`
   * `stl10_simclr_seed0_ep050.pt`

---

## 5. What to Save & Share With the Team

| Artifact | Size | Where to Put It | Who Needs It |
| :--- | :--- | :--- | :--- |
| `logs/level_b/*.jsonl` | Tiny (KB) | **Commit to GitHub** (each member commits their own run logs; zero filename collisions) | **Samrawit** (`stats.py`, `plots.py`) & **Semegn** (Section 4 Level B results) |
| `snapshots/*.pt` | Medium (~5–10 MB each) | Upload to **shared Google Drive / Kaggle Dataset** (`.gitignore` excludes `.pt` from GitHub) | **Welela** (`level_a.py`, `ablation.py`) |
| `checkpoints/*/ckpt_ep*.pt` | Large (~90 MB each) | Keep in **Kaggle Output Dataset** until final paper submission | Backup only (if re-evaluating linear probe/kNN later) |

---

## 6. Copy-Paste Commands for All 4 Accounts

> **Important:**
> * Each block below includes `%%bash` and `set -e` so you can paste it directly into a Kaggle code cell.
> * **Split into multiple notebook sessions if needed** so no single session exceeds ~11 hours.
> * **Run Phase 1 first.** Do **not** run Phase 2 (`--method bpso_cnpm`) until Natnael & Welela push `cnpm/engine/bpso_cnpm.py` and you re-run Cell 1B to pull it.

### Account 1 — Phase 1 (Run Now; start with Priority 1 first)
```bash
%%bash
set -e
# Priority 1: Snapshots + baseline SimCLR (run these two first and share snapshots!)
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method simclr --seed 0 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method simclr --seed 0 --auto-resume

# Remaining Phase 1
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method simclr --seed 1 --auto-resume
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method simclr --seed 2 --auto-resume
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method random_k --seed 0 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method random_k --seed 0 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method simclr --seed 1 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method simclr --seed 2 --auto-resume
```

### Account 1 — Phase 2 (Day 2+ after engine merge)
```bash
%%bash
set -e
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method bpso_cnpm --seed 0 --auto-resume
```

### Account 2 — Phase 1 (Run Now)
```bash
%%bash
set -e
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method random_k --seed 1 --auto-resume
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method random_k --seed 2 --auto-resume
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method topk --seed 0 --auto-resume
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method topk --seed 1 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method topk --seed 0 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method random_k --seed 1 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method random_k --seed 2 --auto-resume
```

### Account 2 — Phase 2 (Day 2+ after engine merge)
```bash
%%bash
set -e
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method bpso_cnpm --seed 1 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method bpso_cnpm --seed 0 --auto-resume
```

### Account 3 — Phase 1 (Run Now)
```bash
%%bash
set -e
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method topk --seed 2 --auto-resume
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method dcl --seed 0 --auto-resume
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method dcl --seed 1 --auto-resume
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method dcl --seed 2 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method dcl --seed 0 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method topk --seed 1 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method topk --seed 2 --auto-resume
```

### Account 3 — Phase 2 (Day 2+ after engine merge)
```bash
%%bash
set -e
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method bpso_cnpm --seed 2 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method bpso_cnpm --seed 1 --auto-resume
```

### Account 4 — Phase 1 (Run Now)
```bash
%%bash
set -e
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method hcl --seed 0 --auto-resume
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method hcl --seed 1 --auto-resume
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method hcl --seed 2 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method hcl --seed 0 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method dcl --seed 1 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method dcl --seed 2 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method hcl --seed 1 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method hcl --seed 2 --auto-resume
```

### Account 4 — Phase 2 (Day 2+ after engine merge)
```bash
%%bash
set -e
python -m experiments.level_b --config configs/level_b_stl10.yaml --method bpso_cnpm --seed 2 --auto-resume
```
