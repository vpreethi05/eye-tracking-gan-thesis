import os
import re
import csv
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

from gan_package.datamodule.dataloader import load_and_preprocess_data, sample_random_sequences
from gan_package.models.tcn_lsgan import TCNGenerator


# =========================================================
# CONFIG
# =========================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_DIR = PROJECT_ROOT / "data" / "extracted_randomPixel"
WORK_DIR = PROJECT_ROOT / "data" / "participant_splits"
RESULTS_DIR = PROJECT_ROOT / "results" / "participant_count_check"

PARTICIPANT_COUNTS = [3, 5, 8, 12]
HOLDOUT_COUNT = 2
SEED = 0

# Final setup consistency
EPOCHS = 200
SEQ_LEN = 1000
NUM_SAMPLES_EVAL = 200
DOWNSAMPLE_FACTOR = 4
MODEL = "tcn_lsgan"
FEATURES = "vel"


# =========================================================
# HELPERS
# =========================================================
def extract_pid(filename: str) -> str:
    m = re.search(r"_P(\d+)_", filename)
    if not m:
        raise ValueError(f"Could not extract participant ID from {filename}")
    return f"P{m.group(1)}"


def list_participant_files(source_dir: Path):
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    files = sorted([p for p in source_dir.iterdir() if p.is_file() and p.suffix == ".txt"])
    by_pid = {}

    for f in files:
        pid = extract_pid(f.name)
        by_pid.setdefault(pid, []).append(f)

    return by_pid


def ensure_clean_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def make_split_folders(train_pids, test_pids, by_pid, split_name):
    split_root = WORK_DIR / split_name
    train_dir = split_root / "train"
    test_dir = split_root / "test"

    ensure_clean_dir(train_dir)
    ensure_clean_dir(test_dir)

    for pid in train_pids:
        for f in by_pid[pid]:
            shutil.copy2(f, train_dir / f.name)

    for pid in test_pids:
        for f in by_pid[pid]:
            shutil.copy2(f, test_dir / f.name)

    return train_dir, test_dir


def js_divergence_from_hist(a, b, bins=100, eps=1e-8):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()

    lo = min(a.min(), b.min())
    hi = max(a.max(), b.max())

    pa, _ = np.histogram(a, bins=bins, range=(lo, hi), density=True)
    pb, _ = np.histogram(b, bins=bins, range=(lo, hi), density=True)

    pa = pa + eps
    pb = pb + eps
    pa = pa / pa.sum()
    pb = pb / pb.sum()

    m = 0.5 * (pa + pb)
    kl_pm = np.sum(pa * np.log(pa / m))
    kl_qm = np.sum(pb * np.log(pb / m))

    return 0.5 * (kl_pm + kl_qm)


def compute_acf(x, max_lag=200):
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)

    result = np.correlate(x, x, mode="full")
    acf = result[result.size // 2:]

    if acf[0] == 0:
        return np.zeros(max_lag, dtype=np.float64)

    acf = acf / acf[0]
    return acf[:max_lag]


def acf_mae(real_seq_batch, fake_seq_batch, max_lag=200):
    real_acfs = np.stack([compute_acf(x, max_lag=max_lag) for x in real_seq_batch], axis=0)
    fake_acfs = np.stack([compute_acf(x, max_lag=max_lag) for x in fake_seq_batch], axis=0)

    mean_real = real_acfs.mean(axis=0)
    mean_fake = fake_acfs.mean(axis=0)

    return np.mean(np.abs(mean_real - mean_fake))


def load_generator(ckpt_path: Path, device):
    gen = TCNGenerator(
        latent_dim=256,
        out_channels=1,
        out_activation="none",
    ).to(device)

    gen.load_state_dict(torch.load(ckpt_path, map_location=device))
    gen.eval()
    return gen


def generate_fake_sequences(gen, device, n=200, seq_len=1000):
    with torch.no_grad():
        z = torch.randn((n, seq_len, 256), device=device)
        fake = gen(z).cpu().numpy()

    # TCN generator output is expected as (N, C, T)
    fake = fake[:, 0, :]
    return fake


def load_real_sequences(folder: Path, seq_len=1000, n=200):
    signal = load_and_preprocess_data(
        str(folder),
        features="vel",
        downsample_factor=DOWNSAMPLE_FACTOR,
    )

    vel = signal[0]

    seq = sample_random_sequences(
        np.expand_dims(vel, axis=0),
        seq_length=seq_len,
        num_sequences=n,
        seed=SEED,
    )

    return seq[:, 0, :]


def run_training(train_dir: Path, save_dir: Path):
    save_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python",
        "-m",
        "gan_package.main",
        "--data_path", str(train_dir),
        "--save_path", str(save_dir),
        "--model", MODEL,
        "--features", FEATURES,
        "--epochs", str(EPOCHS),
        "--batch_size", "128",
        "--latent_dim", "256",
        "--sequence_length", str(SEQ_LEN),
        "--num_sequences", "8800",
        "--seed", str(SEED),
        "--downsample_factor", str(DOWNSAMPLE_FACTOR),
        "--fs_hz", "1000",
    ]

    print("\nRunning command:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))


# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    by_pid = list_participant_files(SOURCE_DIR)
    all_pids = sorted(by_pid.keys())

    if len(all_pids) < max(PARTICIPANT_COUNTS) + HOLDOUT_COUNT:
        raise ValueError(
            f"Not enough participants. Found {len(all_pids)}, "
            f"but need at least {max(PARTICIPANT_COUNTS) + HOLDOUT_COUNT}."
        )

    # Hold out last 2 participants as unseen test subjects
    holdout_pids = all_pids[-HOLDOUT_COUNT:]
    candidate_train_pids = all_pids[:-HOLDOUT_COUNT]

    print("All participants:", all_pids)
    print("Holdout participants:", holdout_pids)
    print("Candidate training participants:", candidate_train_pids)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "participant_count_summary.csv"

    rows = []

    for n_participants in PARTICIPANT_COUNTS:
        train_pids = candidate_train_pids[:n_participants]
        split_name = f"train{n_participants}_holdout_{'_'.join(holdout_pids)}"

        print("\n" + "=" * 80)
        print(f"Training with {n_participants} participants")
        print("Train PIDs:", train_pids)
        print("Test PIDs:", holdout_pids)

        train_dir, test_dir = make_split_folders(
            train_pids=train_pids,
            test_pids=holdout_pids,
            by_pid=by_pid,
            split_name=split_name,
        )

        save_dir = RESULTS_DIR / f"{FEATURES}_{MODEL}_n{n_participants}_seed{SEED}_ds4_T1000"

        # Train model
        run_training(train_dir, save_dir)

        # Load best generator
        ckpt = save_dir / "generator_best.pt"
        if not ckpt.exists():
            ckpt = save_dir / "generator.pt"

        if not ckpt.exists():
            raise FileNotFoundError(f"No generator checkpoint found in {save_dir}")

        gen = load_generator(ckpt, device)

        # Load held-out real sequences
        real_test = load_real_sequences(test_dir, seq_len=SEQ_LEN, n=NUM_SAMPLES_EVAL)

        # Generate fake sequences
        fake = generate_fake_sequences(gen, device, n=NUM_SAMPLES_EVAL, seq_len=SEQ_LEN)

        # Metrics on held-out participants
        hist_js = js_divergence_from_hist(real_test, fake, bins=100)
        acf_err = acf_mae(real_test, fake, max_lag=200)
        score = hist_js + acf_err

        row = {
            "train_participants": n_participants,
            "holdout_participants": ",".join(holdout_pids),
            "train_pids": ",".join(train_pids),
            "epochs": EPOCHS,
            "hist_js_test_vs_fake": hist_js,
            "acf_mae_test_vs_fake": acf_err,
            "score": score,
            "save_dir": str(save_dir),
        }
        rows.append(row)

        print("Result:")
        print(row)

    # Save CSV summary
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "train_participants",
                "holdout_participants",
                "train_pids",
                "epochs",
                "hist_js_test_vs_fake",
                "acf_mae_test_vs_fake",
                "score",
                "save_dir",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved summary to:")
    print(csv_path)
    print("\nDone.")