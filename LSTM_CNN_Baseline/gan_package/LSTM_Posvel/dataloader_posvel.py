import os
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


class PosVelDataset(Dataset):
    """Returns samples with shape (C, T), where C=3: dx, dy, vel."""
    def __init__(self, sequences):
        self.sequences = sequences.astype(np.float32)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        # stored as (T, 3), return (3, T)
        sample = torch.from_numpy(self.sequences[idx]).float()
        return sample.permute(1, 0)


def load_and_preprocess_posvel_data(
    folder_path,
    remove_first_n_points=60,
    remove_nanbefore=60,
    downsample_factor=4,
):
    """
    Loads all .txt files from a task folder and returns a single array of
    features with shape (N, 3): [dx, dy, vel].

    This follows the velocity baseline style: downsampling first, removing
    initial samples, computing dx/dy/dt, NaN margin removal, positive dt, and
    positive velocity filtering.
    """
    files = sorted([f for f in os.listdir(folder_path) if f.endswith('.txt')])
    all_features = []

    for file in files:
        file_path = os.path.join(folder_path, file)
        data = np.loadtxt(file_path)

        if data.shape[0] > data.shape[1]:
            data = data.T

        T_i = data[0]
        X_i = data[1]
        Y_i = data[2]

        if downsample_factor is not None and int(downsample_factor) > 1:
            factor = int(downsample_factor)
            T_i = T_i[::factor]
            X_i = X_i[::factor]
            Y_i = Y_i[::factor]

        T_i = T_i[remove_first_n_points:]
        X_i = X_i[remove_first_n_points:]
        Y_i = Y_i[remove_first_n_points:]

        dx = np.diff(X_i)
        dy = np.diff(Y_i)
        dt = np.diff(T_i)

        valid_triplet = (~np.isnan(dx)) & (~np.isnan(dy)) & (~np.isnan(dt))
        nan_indices = np.where(~valid_triplet)[0]
        nan_mask = np.zeros_like(valid_triplet, dtype=bool)
        for nan_idx in nan_indices:
            start = max(0, nan_idx - remove_nanbefore)
            end = min(len(valid_triplet), nan_idx + remove_nanbefore + 1)
            nan_mask[start:end] = True

        valid = ~nan_mask
        dx = dx[valid]
        dy = dy[valid]
        dt = dt[valid] / 1000.0

        valid_time = dt > 0
        dx = dx[valid_time]
        dy = dy[valid_time]
        dt = dt[valid_time]

        vel = np.sqrt(dx ** 2 + dy ** 2) / dt
        valid_vel = np.isfinite(vel) & (vel > 0)
        dx = dx[valid_vel]
        dy = dy[valid_vel]
        vel = vel[valid_vel]

        features = np.stack([dx, dy, vel], axis=1)
        all_features.append(features)

    if not all_features:
        raise ValueError(f"No valid .txt files found in {folder_path}")

    return np.concatenate(all_features, axis=0)


def prepare_posvel_datasets(features, sequence_length=1000, num_sequences=8800, batch_size=128):
    """
    Standardizes dx, dy, and vel channel-wise globally, then samples random
    fixed-length sequences. Returns train/test datasets and normalization stats.
    """
    if len(features) < sequence_length:
        raise ValueError(f"Not enough samples: {len(features)} < {sequence_length}")

    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True) + 1e-8
    features_norm = (features - mean) / std

    sequences = sample_random_sequences(features_norm, sequence_length, num_sequences)

    train_sequences, test_sequences = train_test_split(
        sequences,
        test_size=0.2,
        shuffle=True,
        random_state=42,
    )

    train_set = PosVelDataset(train_sequences)
    test_set = PosVelDataset(test_sequences)
    stats = {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}
    return train_set, test_set, stats


def sample_random_sequences(data, seq_length, num_sequences):
    sequences = []
    max_start = len(data) - seq_length
    for _ in range(num_sequences):
        start_idx = np.random.randint(0, max_start)
        seq = data[start_idx:start_idx + seq_length]
        sequences.append(seq)
    return np.asarray(sequences, dtype=np.float32)
