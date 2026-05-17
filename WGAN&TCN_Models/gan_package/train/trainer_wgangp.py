# gan_package/train/trainer_wgangp.py

import os
import json
import time
from datetime import datetime

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from progressbar import ProgressBar

from gan_package.models.lstm_generator import LSTMGenerator
from gan_package.models.lstmcnn_wgangp import CNNCritic, weights_init
from gan_package.utils.utils import periodogram, js_divergence, soft_histogram_loss


def _to_bct(x: torch.Tensor, T_expected: int = None) -> torch.Tensor:
    """
    Force tensor to (B, C, T).
    Accepts (B, C, T) or (B, T, C).
    """
    if x.ndim != 3:
        raise ValueError(f"Expected 3D tensor, got {tuple(x.shape)}")

    if T_expected is not None and x.shape[1] == T_expected:
        return x.permute(0, 2, 1).contiguous()

    if x.shape[2] <= 8 and x.shape[1] > x.shape[2]:
        return x.permute(0, 2, 1).contiguous()

    return x


def gradient_penalty(critic, real, fake, device):
    B = real.size(0)

    epsilon = torch.rand(B, 1, 1, device=device)
    interpolated = epsilon * real + (1.0 - epsilon) * fake
    interpolated.requires_grad_(True)

    mixed_scores = critic(interpolated)
    mixed_scores = mixed_scores.view(B, -1).mean(dim=1)

    gradients = torch.autograd.grad(
        inputs=interpolated,
        outputs=mixed_scores,
        grad_outputs=torch.ones_like(mixed_scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradients = gradients.view(B, -1)
    gp = ((gradients.norm(2, dim=1) - 1.0) ** 2).mean()
    return gp


def train_wgangp(
    train_set,
    device,
    save_path,
    nb_epoch=120,
    batch_size=128,
    latent_dim=256,
    lambda_gp=10.0,
    lambda_spec=0.05,
    lambda_hist=1.0,
    hist_bins=60,
    hist_sigma=0.08,
    n_critic=3,
    lr_g=1e-4,
    lr_c=5e-5,
    betas=(0.0, 0.9),
    channel_weights=None,
    vel_channel_idx=None,
    hidden_size=32,
    noise_std=0.01,
    alpha_hist_for_best=1.0,
):
    os.makedirs(save_path, exist_ok=True)

    print("WGAN-GP trainer started")
    print("Generator output_range = none")
    print("lambda_hist =", lambda_hist)
    print("lambda_spec =", lambda_spec)
    print("lambda_gp =", lambda_gp)
    print("save_path =", save_path)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)

    x0 = next(iter(train_loader))
    if isinstance(x0, (tuple, list)):
        x0 = x0[0]
    x0 = x0.to(device)

    if x0.ndim != 3:
        raise ValueError(f"Expected batch shape (B,C,T), got {tuple(x0.shape)}")

    C = int(x0.shape[1])
    T0 = int(x0.shape[2])

    if vel_channel_idx is None:
        if C == 1:
            vel_channel_idx = 0
        elif C == 3:
            vel_channel_idx = 2
        else:
            vel_channel_idx = 0

    if channel_weights is None:
        channel_weights = [1.0] * C

    w = torch.tensor(channel_weights, dtype=torch.float32, device=device).view(C, 1)
    w = w / (w.sum() + 1e-12)

    generator = LSTMGenerator(
        input_channels=latent_dim,
        output_channels=C,
        hidden_size=hidden_size,
        output_range="none"
    ).to(device)

    critic = CNNCritic(in_channels=C).to(device)
    critic.apply(weights_init)

    opt_g = optim.Adam(generator.parameters(), lr=lr_g, betas=betas)
    opt_c = optim.Adam(critic.parameters(), lr=lr_c, betas=betas)

    spec_mse_scores = []
    js_scores = []
    js_by_epoch = []
    hist_loss_scores = []

    best_score = float("inf")
    best_js = float("inf")
    best_hist = float("inf")
    best_epoch = None
    best_g_state = None
    best_c_state = None

    time_start = time.perf_counter()

    for epoch in ProgressBar()(range(nb_epoch)):
        generator.train()
        critic.train()

        epoch_js_list = []
        epoch_hist_list = []

        for x in train_loader:
            real = x[0] if isinstance(x, (tuple, list)) else x
            real = real.to(device)  # (B,C,T)

            if noise_std > 0:
                real = real + noise_std * torch.randn_like(real)

            B, Cb, T = real.shape

            # ---------------------
            # Train Critic
            # ---------------------
            for _ in range(n_critic):
                z = torch.randn((B, T, latent_dim), device=device)

                with torch.no_grad():
                    fake = generator(z)
                    fake = _to_bct(fake, T_expected=T)
                    if noise_std > 0:
                        fake = fake + noise_std * torch.randn_like(fake)

                critic_real = critic(real).view(B, -1).mean(dim=1)
                critic_fake = critic(fake).view(B, -1).mean(dim=1)

                gp = gradient_penalty(critic, real, fake, device)
                loss_c = critic_fake.mean() - critic_real.mean() + lambda_gp * gp

                opt_c.zero_grad(set_to_none=True)
                loss_c.backward()
                opt_c.step()

            # ---------------------
            # Train Generator
            # ---------------------
            z = torch.randn((B, T, latent_dim), device=device)

            fake = generator(z)
            fake = _to_bct(fake, T_expected=T)

            gen_fake = critic(fake).view(B, -1).mean(dim=1)
            loss_g_adv = -gen_fake.mean()

            # ---------------------
            # Spectral loss
            # ---------------------
            p_real = periodogram(real, reduce_channels="none", return_batch_mean=True)
            p_fake = periodogram(fake, reduce_channels="none", return_batch_mean=True)

            per_ch_mse = ((p_fake - p_real) ** 2).mean(dim=1, keepdim=True)
            spec_loss = (w * per_ch_mse).sum()

            # ---------------------
            # Histogram loss on velocity channel
            # ---------------------
            if lambda_hist > 0:
                real_v = real[:, vel_channel_idx:vel_channel_idx + 1, :]
                fake_v = fake[:, vel_channel_idx:vel_channel_idx + 1, :]

                hist_loss = soft_histogram_loss(
                    real_v,
                    fake_v,
                    num_bins=hist_bins,
                    sigma=hist_sigma
                )
            else:
                hist_loss = torch.tensor(0.0, device=device)

            loss_g = loss_g_adv + lambda_spec * spec_loss + lambda_hist * hist_loss

            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()

            spec_mse_scores.append(float(spec_loss.detach().cpu().item()))
            hist_loss_scores.append(float(hist_loss.detach().cpu().item()))
            epoch_hist_list.append(float(hist_loss.detach().cpu().item()))

            pR = p_real.detach().cpu().numpy()
            pF = p_fake.detach().cpu().numpy()

            js_per_ch = []
            for c in range(C):
                js_c = js_divergence(pR[c].flatten(), pF[c].flatten())
                js_per_ch.append(float(js_c))

            js_mean = float(np.mean(js_per_ch))
            js_scores.append(js_mean)
            epoch_js_list.append(js_mean)

        epoch_js = float(np.mean(epoch_js_list)) if len(epoch_js_list) else float("inf")
        epoch_hist = float(np.mean(epoch_hist_list)) if len(epoch_hist_list) else float("inf")
        js_by_epoch.append(epoch_js)

        epoch_score = epoch_js + alpha_hist_for_best * epoch_hist

        print(
            f"\n[WGAN-GP] Epoch [{epoch + 1}/{nb_epoch}] | "
            f"Critic Loss: {float(loss_c.detach().cpu()):.4f} | "
            f"G_adv+aux: {float(loss_g.detach().cpu()):.4f} | "
            f"SpecJS(epoch): {epoch_js:.4f} | "
            f"HistLoss(epoch): {epoch_hist:.4f}"
        )

        if epoch_score < best_score:
            best_score = epoch_score
            best_js = epoch_js
            best_hist = epoch_hist
            best_epoch = epoch + 1

            best_g_state = {k: v.detach().cpu() for k, v in generator.state_dict().items()}
            best_c_state = {k: v.detach().cpu() for k, v in critic.state_dict().items()}

    # save final
    torch.save(generator.state_dict(), os.path.join(save_path, "generator.pt"))
    torch.save(critic.state_dict(), os.path.join(save_path, "critic.pt"))

    # save best
    if best_g_state is not None:
        generator.load_state_dict(best_g_state)
        critic.load_state_dict(best_c_state)
        torch.save(generator.state_dict(), os.path.join(save_path, "generator_best.pt"))
        torch.save(critic.state_dict(), os.path.join(save_path, "critic_best.pt"))

    elapsed_sec = time.perf_counter() - time_start

    metrics = {
        "model": "wgan_gp",
        "timestamp": datetime.now().isoformat(),
        "epochs": int(nb_epoch),
        "batch_size": int(batch_size),
        "latent_dim": int(latent_dim),
        "hidden_size": int(hidden_size),
        "lambda_gp": float(lambda_gp),
        "lambda_spec": float(lambda_spec),
        "lambda_hist": float(lambda_hist),
        "hist_bins": int(hist_bins),
        "hist_sigma": float(hist_sigma),
        "n_critic": int(n_critic),
        "lr_g": float(lr_g),
        "lr_c": float(lr_c),
        "noise_std": float(noise_std),
        "best_epoch": best_epoch,
        "best_spec_js": float(best_js),
        "best_hist_loss": float(best_hist),
        "best_score": float(best_score),
        "elapsed_sec": float(elapsed_sec),
    }

    with open(os.path.join(save_path, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    np.save(os.path.join(save_path, "spec_mse_scores.npy"), np.asarray(spec_mse_scores, dtype=np.float32))
    np.save(os.path.join(save_path, "js_scores.npy"), np.asarray(js_scores, dtype=np.float32))
    np.save(os.path.join(save_path, "js_by_epoch.npy"), np.asarray(js_by_epoch, dtype=np.float32))
    np.save(os.path.join(save_path, "hist_loss_scores.npy"), np.asarray(hist_loss_scores, dtype=np.float32))

    print(f"\n✅ WGAN-GP training completed in {elapsed_sec / 60.0:.2f} min")
    print(f"✅ Best epoch: {best_epoch} | Best SpecJS: {best_js:.4f} | Best HistLoss: {best_hist:.4f}")

    return generator, critic