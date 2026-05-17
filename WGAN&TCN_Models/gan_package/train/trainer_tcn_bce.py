# gan_package/train/trainer_tcn_bce.py

import os
import json
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from progressbar import ProgressBar

from gan_package.models.tcn_lsgan import TCNGenerator
from gan_package.utils.utils import periodogram, js_divergence, soft_histogram_loss


class TCNBceDiscriminator(nn.Module):
    """
    Simple 1D CNN discriminator for BCE GAN training.
    Input:  (B, C, T)
    Output: (B, 1) logits
    """
    def __init__(self, in_channels=1, base_channels=32):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(base_channels, base_channels * 2, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(base_channels * 2, base_channels * 4, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.AdaptiveAvgPool1d(1),
        )

        self.fc = nn.Linear(base_channels * 4, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.net(x).squeeze(-1)   # (B, F)
        return self.fc(h)             # (B, 1)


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


def train_tcn_bce(
    train_set,
    device,
    save_path,
    nb_epoch=120,
    batch_size=128,
    latent_dim=256,
    lambda_spec=0.05,
    lambda_hist=1.0,
    hist_bins=60,
    hist_sigma=0.08,
    lr_g=1e-4,
    lr_d=1e-4,
    betas=(0.5, 0.999),
    channel_weights=None,
    vel_channel_idx=None,
    noise_std=0.01,
    alpha_hist_for_best=1.0,
    label_smoothing=0.9,
):
    os.makedirs(save_path, exist_ok=True)

    print("TCN-BCE trainer started")
    print("Generator out_activation = none")
    print("lambda_hist =", lambda_hist)
    print("lambda_spec =", lambda_spec)
    print("save_path =", save_path)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)

    x0 = next(iter(train_loader))
    if isinstance(x0, (tuple, list)):
        x0 = x0[0]
    x0 = x0.to(device)

    if x0.ndim != 3:
        raise ValueError(f"Expected batch shape (B,C,T), got {tuple(x0.shape)}")

    C = int(x0.shape[1])

    if vel_channel_idx is None:
        vel_channel_idx = 0 if C == 1 else (2 if C == 3 else 0)

    if channel_weights is None:
        channel_weights = [1.0] * C

    w = torch.tensor(channel_weights, dtype=torch.float32, device=device).view(C, 1)
    w = w / (w.sum() + 1e-12)

    generator = TCNGenerator(
        latent_dim=latent_dim,
        out_channels=C,
        out_activation="none",
    ).to(device)

    discriminator = TCNBceDiscriminator(in_channels=C).to(device)

    opt_g = optim.Adam(generator.parameters(), lr=lr_g, betas=betas)
    opt_d = optim.Adam(discriminator.parameters(), lr=lr_d, betas=betas)

    bce = nn.BCEWithLogitsLoss()

    spec_mse_scores = []
    js_scores = []
    js_by_epoch = []
    hist_loss_scores = []

    best_score = float("inf")
    best_js = float("inf")
    best_hist = float("inf")
    best_epoch = None
    best_g_state = None
    best_d_state = None

    time_start = time.perf_counter()

    for epoch in ProgressBar()(range(nb_epoch)):
        generator.train()
        discriminator.train()

        epoch_js_list = []
        epoch_hist_list = []

        for batch in train_loader:
            real = batch[0] if isinstance(batch, (tuple, list)) else batch
            real = real.to(device)

            if noise_std > 0:
                real = real + noise_std * torch.randn_like(real)

            B, _, T = real.shape

            real_targets = torch.full((B, 1), label_smoothing, device=device)
            fake_targets = torch.zeros((B, 1), device=device)

            # ---------------------
            # Train Discriminator
            # ---------------------
            z = torch.randn((B, T, latent_dim), device=device)
            fake = generator(z)
            fake = _to_bct(fake, T_expected=T).detach()

            if noise_std > 0:
                fake = fake + noise_std * torch.randn_like(fake)

            d_real = discriminator(real)
            d_fake = discriminator(fake)

            loss_d_real = bce(d_real, real_targets)
            loss_d_fake = bce(d_fake, fake_targets)
            loss_d = 0.5 * (loss_d_real + loss_d_fake)

            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

            # ---------------------
            # Train Generator
            # ---------------------
            z = torch.randn((B, T, latent_dim), device=device)
            fake = generator(z)
            fake = _to_bct(fake, T_expected=T)

            d_fake_for_g = discriminator(fake)
            loss_g_adv = bce(d_fake_for_g, real_targets)

            # Spectral loss
            p_real = periodogram(real, reduce_channels="none", return_batch_mean=True)
            p_fake = periodogram(fake, reduce_channels="none", return_batch_mean=True)

            per_ch_mse = ((p_fake - p_real) ** 2).mean(dim=1, keepdim=True)
            spec_loss = (w * per_ch_mse).sum()

            # Histogram loss on velocity channel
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
            f"\n[TCN-BCE] Epoch [{epoch + 1}/{nb_epoch}] | "
            f"D Loss: {float(loss_d.detach().cpu()):.4f} | "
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
            best_d_state = {k: v.detach().cpu() for k, v in discriminator.state_dict().items()}

    # save final
    torch.save(generator.state_dict(), os.path.join(save_path, "generator.pt"))
    torch.save(discriminator.state_dict(), os.path.join(save_path, "discriminator.pt"))

    # save best
    if best_g_state is not None:
        generator.load_state_dict(best_g_state)
        discriminator.load_state_dict(best_d_state)
        torch.save(generator.state_dict(), os.path.join(save_path, "generator_best.pt"))
        torch.save(discriminator.state_dict(), os.path.join(save_path, "discriminator_best.pt"))

    elapsed_sec = time.perf_counter() - time_start

    metrics = {
        "model": "tcn_bce",
        "timestamp": datetime.now().isoformat(),
        "epochs": int(nb_epoch),
        "batch_size": int(batch_size),
        "latent_dim": int(latent_dim),
        "lambda_spec": float(lambda_spec),
        "lambda_hist": float(lambda_hist),
        "hist_bins": int(hist_bins),
        "hist_sigma": float(hist_sigma),
        "lr_g": float(lr_g),
        "lr_d": float(lr_d),
        "noise_std": float(noise_std),
        "label_smoothing": float(label_smoothing),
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

    print(f"\n✅ TCN-BCE training completed in {elapsed_sec / 60.0:.2f} min")
    print(f"✅ Best epoch: {best_epoch} | Best SpecJS: {best_js:.4f} | Best HistLoss: {best_hist:.4f}")

    return generator, discriminator