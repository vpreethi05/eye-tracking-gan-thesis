import argparse
import os
import random

import numpy as np
import torch

from gan_package.datamodule.dataloader import (
    load_and_preprocess_data,
    prepare_datasets,
    prepare_datasets_lstmcnn_paper,
)

from gan_package.train.trainer_lstmcnn_bce import train_lstmcnn_bce
from gan_package.train.trainer_wgangp import train_wgangp
from gan_package.train.trainer_tcn_wgangp import train_tcn_wgangp
from gan_package.testing.evaluate import evaluate_gan
from gan_package.train.trainer_tcn_lsgan import train_tcn_lsgan
from gan_package.models.tcn_lsgan import TCNGenerator
from gan_package.train.trainer_tcn_bce import train_tcn_bce
from gan_package.train.trainer_lstmcnn_paper import (
    train_lstmcnn_paper,
    PaperLSTMGenerator,
)
from gan_package.models.lstm_generator import LSTMGenerator
from gan_package.train.trainer_lstmcnn_paper_posvel import (
    train_lstmcnn_paper_posvel,
    PaperLSTMGeneratorMulti,
)
from gan_package.models.timegan import TimeGAN, TimeGANGeneratorWrapper


def _load_best_or_final_generator(
    model_name: str,
    save_path: str,
    device,
    latent_dim: int,
    out_channels: int,
):
    best_ckpt = os.path.join(save_path, "generator_best.pt")
    final_ckpt = os.path.join(save_path, "generator.pt")

    ckpt_path = best_ckpt if os.path.exists(best_ckpt) else final_ckpt

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"No checkpoint found. Expected {best_ckpt} or {final_ckpt}"
        )

    print(f"✅ Loading checkpoint for evaluation: {ckpt_path}")

    if model_name in ["lstmcnn_bce", "wgan_gp"]:
        gen = LSTMGenerator(
            input_channels=latent_dim,
            output_channels=out_channels,
            hidden_size=32,
            output_range="none",
        ).to(device)

        gen.load_state_dict(torch.load(ckpt_path, map_location=device))
        gen.eval()
        return gen

    if model_name == "lstmcnn_paper":
        gen = PaperLSTMGenerator(hidden_size=16).to(device)
        gen.load_state_dict(torch.load(ckpt_path, map_location=device))
        gen.eval()
        return gen

    if model_name == "lstmcnn_paper_posvel":
        gen = PaperLSTMGeneratorMulti(
            latent_dim=latent_dim,
            hidden_size=16,
            out_channels=out_channels,
        ).to(device)
        gen.load_state_dict(torch.load(ckpt_path, map_location=device))
        gen.eval()
        return gen

    if model_name in ["tcn_lsgan", "tcn_wgan_gp", "tcn_bce"]:
        gen = TCNGenerator(
            latent_dim=latent_dim,
            out_channels=out_channels,
            out_activation="none",
        ).to(device)

        gen.load_state_dict(torch.load(ckpt_path, map_location=device))
        gen.eval()
        return gen

    if model_name == "timegan":
        model = TimeGAN(x_dim=out_channels, z_dim=latent_dim).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

        gen = TimeGANGeneratorWrapper(model).to(device)
        gen.eval()
        return gen

    raise ValueError(f"Unknown model for loading: {model_name}")


def main():
    parser = argparse.ArgumentParser(
        description="Train and Evaluate GANs for Time Series Generation"
    )

    parser.add_argument(
        "--data_path",
        type=str,
        default="./data/extracted_randomPixel_5Participants",
    )
    parser.add_argument("--save_path", type=str, default="./results")

    parser.add_argument(
        "--model",
        type=str,
        default="lstmcnn_bce",
        choices=[
            "lstmcnn_bce",
            "lstmcnn_paper",
            "wgan_gp",
            "lstmcnn_paper_posvel",
            "timegan",
            "tcn_lsgan",
            "tcn_wgan_gp",
            "tcn_bce",
        ],
    )

    # Updated defaults for the new experiment setup
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--latent_dim", type=int, default=256)

    parser.add_argument("--sequence_length", type=int, default=1000)
    parser.add_argument("--num_sequences", type=int, default=8800)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--max_seconds", type=int, default=20)
    parser.add_argument("--max_files", type=int, default=None)
    parser.add_argument("--fs_hz", type=int, default=1000)

    # New: downsample 1000 Hz -> 250 Hz by keeping every 4th sample
    parser.add_argument(
        "--downsample_factor",
        type=int,
        default=4,
        help="Downsample factor applied after feature construction. "
             "For 1000 Hz -> 250 Hz, use 4.",
    )

    parser.add_argument(
        "--features",
        type=str,
        default="vel",
        choices=["vel", "pos", "posvel"],
        help="vel (1 channel), pos (2 channels dx,dy), posvel (3 channels dx,dy,velocity)",
    )

    args = parser.parse_args()

    # Automatically organize result folders
    if args.save_path == "./results":
        run_name = (
            f"{args.features}_{args.model}_seed{args.seed}"
            f"_ds{args.downsample_factor}_T{args.sequence_length}"
        )
        args.save_path = os.path.join("results", run_name)

    # Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Determine number of output channels
    if args.features == "vel":
        out_channels = 1
    elif args.features == "pos":
        out_channels = 2
    elif args.features == "posvel":
        out_channels = 3
    else:
        raise ValueError("Invalid features option")

    # -----------------------
    # Load data
    # -----------------------
    signal_all = load_and_preprocess_data(
        args.data_path,
        fs_hz=args.fs_hz,
        max_seconds=None if args.max_seconds == 0 else args.max_seconds,
        max_files=args.max_files,
        features=args.features,
        downsample_factor=args.downsample_factor,
    )

    print("Save path:", args.save_path)
    print("Loaded signal shape:", signal_all.shape)
    print(
        f"Effective sampling rate after downsampling: "
        f"{args.fs_hz / args.downsample_factor:.1f} Hz"
    )

    # -----------------------
    # Dataset preparation
    # -----------------------
    if args.model == "lstmcnn_paper":
        if args.features != "vel":
            raise ValueError("lstmcnn_paper must be run with --features vel")

        print("Using paper-specific dataset prep: raw velocity + minmax + sliding windows")

        train_set, test_set, scaler = prepare_datasets_lstmcnn_paper(
            signal_all,
            sequence_length=args.sequence_length,
            test_size=0.2,
            seed=args.seed,
        )

    else:
        norm_type = "standard"
        print(f"Using normalization = {norm_type}")

        train_set, test_set, scaler = prepare_datasets(
            signal_all,
            sequence_length=args.sequence_length,
            num_sequences=args.num_sequences,
            seed=args.seed,
            normalization=norm_type,
        )

    # -----------------------
    # Train
    # -----------------------
    if args.epochs > 0:

        if args.model == "lstmcnn_bce":
            _gen, _disc, _summary = train_lstmcnn_bce(
                train_set,
                device,
                args.save_path,
                nb_epoch=args.epochs,
                batch_size=args.batch_size,
                latent_dim=args.latent_dim,
            )

        elif args.model == "lstmcnn_paper":
            if args.features != "vel":
                raise ValueError("lstmcnn_paper baseline is velocity-only. Use --features vel")

            _gen, _disc, _summary = train_lstmcnn_paper(
                train_set,
                device,
                args.save_path,
                nb_epoch=args.epochs,
                batch_size=args.batch_size,
                sequence_length=args.sequence_length,
                lr=2e-4,
                betas=(0.5, 0.999),
                lambda_spectral=0.1,
                latent_dim=1,
            )

        elif args.model == "lstmcnn_paper_posvel":
            if args.features != "posvel":
                raise ValueError("lstmcnn_paper_posvel must be run with --features posvel")

            _gen, _disc, _summary = train_lstmcnn_paper_posvel(
                train_set,
                device,
                args.save_path,
                nb_epoch=args.epochs,
                batch_size=args.batch_size,
                latent_dim=args.latent_dim,
                lr=2e-4,
                betas=(0.5, 0.999),
                lambda_spectral=0.1,
                lambda_hist=1.0,
                vel_channel_idx=2,
            )

        elif args.model == "wgan_gp":
            _gen, _critic = train_wgangp(
                train_set,
                device,
                args.save_path,
                nb_epoch=args.epochs,
                batch_size=args.batch_size,
                latent_dim=args.latent_dim,
            )

        elif args.model == "tcn_lsgan":
            vel_channel_idx = 0 if args.features == "vel" else (2 if args.features == "posvel" else 0)

            _gen, _disc = train_tcn_lsgan(
                train_set,
                device,
                args.save_path,
                nb_epoch=args.epochs,
                batch_size=args.batch_size,
                latent_dim=args.latent_dim,
                lambda_spec=0.1,
                lambda_hist=1.0,
                hist_bins=60,
                hist_sigma=0.08,
                n_critic=1,
                lr_g=1e-4,
                lr_d=1e-4,
                betas=(0.5, 0.9),
                vel_channel_idx=vel_channel_idx,
                alpha_hist_for_best=1.0,
            )

        elif args.model == "tcn_wgan_gp":
            vel_channel_idx = 0 if args.features == "vel" else (2 if args.features == "posvel" else 0)

            _gen, _critic = train_tcn_wgangp(
                train_set,
                device,
                args.save_path,
                nb_epoch=args.epochs,
                batch_size=args.batch_size,
                latent_dim=args.latent_dim,
                lambda_gp=10.0,
                lambda_spec=0.05,
                lambda_hist=1.0,
                hist_bins=60,
                hist_sigma=0.08,
                n_critic=3,
                lr_g=1e-4,
                lr_c=5e-5,
                betas=(0.0, 0.9),
                vel_channel_idx=vel_channel_idx,
                alpha_hist_for_best=1.0,
            )

        elif args.model == "tcn_bce":
            vel_channel_idx = 0 if args.features == "vel" else (2 if args.features == "posvel" else 0)

            _gen, _disc = train_tcn_bce(
                train_set,
                device,
                args.save_path,
                nb_epoch=args.epochs,
                batch_size=args.batch_size,
                latent_dim=args.latent_dim,
                lambda_spec=0.05,
                lambda_hist=1.0,
                hist_bins=60,
                hist_sigma=0.08,
                lr_g=1e-4,
                lr_d=1e-4,
                betas=(0.5, 0.999),
                vel_channel_idx=vel_channel_idx,
                alpha_hist_for_best=1.0,
            )

        elif args.model == "timegan":
            raise NotImplementedError("timegan training is not wired in this updated script")

        else:
            raise ValueError(f"Unknown model: {args.model}")

    else:
        print("ℹ️ epochs=0 -> skipping training")

    # -----------------------
    # Load best model
    # -----------------------
    generator = _load_best_or_final_generator(
        args.model,
        args.save_path,
        device,
        args.latent_dim,
        out_channels,
    )

    # -----------------------
    # Evaluation
    # -----------------------
    all_real_data = torch.stack(
        [x[0] if isinstance(x, (tuple, list)) else x for x in test_set]
    )
    np.save(os.path.join(args.save_path, "real_data.npy"), all_real_data.numpy())
    eval_latent_dim = 1 if args.model == "lstmcnn_paper" else args.latent_dim

    evaluate_gan(
        generator,
        all_real_data,
        device,
        args.save_path,
        latent_dim=eval_latent_dim,
        features=args.features,
        max_eval_samples=1000,
        eval_batch=args.batch_size,
        num_bins=60,
        acf_max_lag=200,
    )

    print("Training and evaluation completed.")


if __name__ == "__main__":
    main()