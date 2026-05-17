import os
import argparse
import numpy as np
import torch

from dataloader_posvel import load_and_preprocess_posvel_data, prepare_posvel_datasets
from train_posvel import train_posvel_lstm_gan
from testing_posvel import evaluate_posvel_gan


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate LSTM-GAN for posvel eye-gaze generation")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--sequence_length", type=int, default=1000)
    parser.add_argument("--num_sequences", type=int, default=8800)
    args = parser.parse_args()

    os.makedirs(args.save_path, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    features = load_and_preprocess_posvel_data(args.data_path)
    train_set, test_set, stats = prepare_posvel_datasets(
        features,
        sequence_length=args.sequence_length,
        num_sequences=args.num_sequences,
        batch_size=args.batch_size,
    )
    np.save(os.path.join(args.save_path, "posvel_mean.npy"), stats["mean"])
    np.save(os.path.join(args.save_path, "posvel_std.npy"), stats["std"])

    generator, discriminator = train_posvel_lstm_gan(
        train_set=train_set,
        device=device,
        save_path=args.save_path,
        nb_epoch=args.epochs,
        batch_size=args.batch_size,
        latent_dim=args.latent_dim,
    )

    all_real_data = []
    for data in train_set:
        all_real_data.append(data)
    all_real_data = torch.stack(all_real_data)

    evaluate_posvel_gan(generator, all_real_data, device, args.save_path, args.latent_dim)
    print("PosVel training and evaluation completed.")


if __name__ == "__main__":
    main()
