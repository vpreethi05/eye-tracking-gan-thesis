import os
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import Dataset, TensorDataset


class VelocityDataset(Dataset):
    """
    Returns samples as (C, T)
    """
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sample = self.sequences[idx]  # (C, T)
        sample = torch.from_numpy(sample).float()
        return sample


def load_and_preprocess_data(
    folder_path,
    remove_first_n_points=250,
    remove_nanbefore=250,
    fs_hz=1000,
    max_seconds=20,
    max_files=None,
    sort_files=True,
    features="vel",   # vel | pos | posvel
    downsample_factor=1,
):
    """
    Load raw gaze files and return concatenated signal of shape (C, N).

    Notes:
    - No log transform is applied here.
    - Downsampling is applied after feature construction.
    - This function preserves signed dx, dy for pos/posvel.
    """
    files = [file for file in os.listdir(folder_path) if file.endswith(".txt")]

    if sort_files:
        files = sorted(files)

    if max_files is not None:
        files = files[:int(max_files)]

    all_signals = []

    for file in files:
        file_path = os.path.join(folder_path, file)

        try:
            data = np.loadtxt(file_path)
        except Exception as e:
            print(f"Error loading {file}: {e}")
            continue

        # Skip empty or malformed files
        if data.size == 0:
            print(f"Skipping empty file: {file_path}")
            continue

        if data.ndim == 1:
            print(f"Skipping malformed file (1D shape): {file_path}")
            continue

        if data.shape[0] > data.shape[1]:
            data = data.T

        T_i = data[0]
        X_i = data[1]
        Y_i = data[2]

        # remove first transient samples
        T_i = T_i[remove_first_n_points:]
        X_i = X_i[remove_first_n_points:]
        Y_i = Y_i[remove_first_n_points:]

        # crop duration
        if max_seconds is not None:
            max_samples = int(max_seconds * fs_hz)
            keep = min(len(T_i), max_samples + 1)

            T_i = T_i[:keep]
            X_i = X_i[:keep]
            Y_i = Y_i[:keep]

        # compute derivatives
        dX = np.diff(X_i)
        dY = np.diff(Y_i)
        dT = np.diff(T_i)

        dS = np.sqrt(dX**2 + dY**2)

        # remove regions around NaNs
        valid_triplet = (~np.isnan(dX)) & (~np.isnan(dY)) & (~np.isnan(dT))
        nan_indices = np.where(~valid_triplet)[0]

        nan_mask = np.zeros_like(valid_triplet, dtype=bool)
        for nan_idx in nan_indices:
            start = max(0, nan_idx - remove_nanbefore)
            end = min(len(valid_triplet), nan_idx + remove_nanbefore + 1)
            nan_mask[start:end] = True

        valid_indices = ~nan_mask

        dX = dX[valid_indices]
        dY = dY[valid_indices]
        dT = dT[valid_indices]
        dS = dS[valid_indices]

        # convert ms to seconds
        dT = dT / 1000.0

        valid_time = dT > 0
        dX = dX[valid_time]
        dY = dY[valid_time]
        dT = dT[valid_time]
        dS = dS[valid_time]

        velocity = dS / dT
        valid_velocity = velocity > 0

        velocity = velocity[valid_velocity]
        dX = dX[valid_velocity]
        dY = dY[valid_velocity]

        # feature selection
        if features == "vel":
            signal = velocity.reshape(1, -1)

        elif features == "pos":
            signal = np.stack([dX, dY], axis=0)

        elif features == "posvel":
            signal = np.stack([dX, dY, velocity], axis=0)

        else:
            raise ValueError("features must be vel | pos | posvel")

        # downsample after feature construction
        if downsample_factor is not None and int(downsample_factor) > 1:
            signal = signal[:, ::int(downsample_factor)]

        all_signals.append(signal)

    if len(all_signals) == 0:
        raise ValueError("No valid signals found.")

    return np.concatenate(all_signals, axis=1)


def get_scaler(normalization="standard"):
    """
    Return scaler based on requested normalization.
    """
    if normalization == "minmax":
        return MinMaxScaler()
    elif normalization == "standard":
        return StandardScaler()
    else:
        raise ValueError("normalization must be 'minmax' or 'standard'")


def sample_random_sequences(data, seq_length, num_sequences, seed=42):
    """
    Random subsequence sampling from data of shape (C, N).
    Returns (num_sequences, C, T)
    """
    C, N = data.shape

    if N <= seq_length:
        raise ValueError(
            f"Data too short for sequence length: N={N}, seq_length={seq_length}"
        )

    rng = np.random.default_rng(seed)

    max_start = N - seq_length
    num_sequences = int(min(num_sequences, max_start))

    sequences = []
    for _ in range(num_sequences):
        start = int(rng.integers(0, max_start + 1))
        seq = data[:, start:start + seq_length]  # (C, T)
        sequences.append(seq)

    return np.asarray(sequences, dtype=np.float32)


def prepare_datasets(
    signal_all,
    sequence_length=1000,
    num_sequences=8800,
    seed=42,
    normalization="standard",
):
    """
    Standard dataset preparation for non-paper models.

    Input:
        signal_all: array of shape (C, N)

    Processing:
        - log transform on velocity channel only
        - channel-wise normalization
        - random subsequence sampling
        - train/test split

    Returns:
        train_set, test_set, scaler
    """
    if signal_all.ndim != 2:
        raise ValueError(f"prepare_datasets expects shape (C, N), got {tuple(signal_all.shape)}")

    C, N = signal_all.shape

    signal_df = pd.DataFrame(signal_all.T).copy()

    eps = 1e-8

    # apply log transform only to velocity channel
    if C == 1:
        signal_df[0] = np.log(signal_df[0] + eps)
    elif C == 3:
        signal_df[2] = np.log(signal_df[2] + eps)

    scaler = get_scaler(normalization=normalization)
    normalized = scaler.fit_transform(signal_df.values).T  # (C, N)

    sequences = sample_random_sequences(
        normalized,
        seq_length=sequence_length,
        num_sequences=num_sequences,
        seed=seed,
    )

    train_sequences, test_sequences = train_test_split(
        sequences,
        test_size=0.2,
        shuffle=True,
        random_state=seed,
    )

    train_set = VelocityDataset(train_sequences)
    test_set = VelocityDataset(test_sequences)

    return train_set, test_set, scaler


def prepare_datasets_lstmcnn_paper(
    signal_all,
    sequence_length=1000,
    test_size=0.2,
    seed=42,
):
    """
    Paper baseline dataset preparation.

    Expects:
        signal_all shape (1, N), raw velocity only

    Processing:
        - NO log transform
        - MinMax scaling on raw velocity
        - contiguous sliding windows
        - shuffled train/test split

    Returns:
        train_set, test_set, scaler
    """
    if signal_all.ndim != 2 or signal_all.shape[0] != 1:
        raise ValueError(
            f"prepare_datasets_lstmcnn_paper expects shape (1, N), got {tuple(signal_all.shape)}"
        )

    vel_raw = signal_all[0].astype(np.float32).reshape(-1, 1)  # (N, 1)

    scaler = MinMaxScaler()
    vel_scaled = scaler.fit_transform(vel_raw).astype(np.float32).reshape(-1)  # (N,)

    # contiguous sliding windows
    num_windows = len(vel_scaled) - sequence_length
    if num_windows <= 0:
        raise ValueError(
            f"Signal too short for sliding windows: len={len(vel_scaled)}, seq_length={sequence_length}"
        )

    windows = []
    for i in range(num_windows):
        seq = vel_scaled[i:i + sequence_length]
        windows.append(seq)

    X = np.asarray(windows, dtype=np.float32)  # (num_windows, T)
    X = X[:, None, :]  # (num_windows, 1, T)

    X_train, X_test = train_test_split(
        X,
        test_size=test_size,
        random_state=seed,
        shuffle=True,
    )

    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)

    train_set = TensorDataset(X_train)
    test_set = TensorDataset(X_test)

    return train_set, test_set, scaler