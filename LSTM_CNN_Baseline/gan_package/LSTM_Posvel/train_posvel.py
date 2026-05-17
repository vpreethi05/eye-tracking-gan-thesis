import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from progressbar import ProgressBar

from models import LSTMGenerator, LSTMDiscriminator, weights_init
from utils import periodogram, js_divergence


def train_posvel_lstm_gan(
    train_set,
    device,
    save_path,
    nb_epoch=200,
    batch_size=128,
    latent_dim=256,
    lr=2e-4,
    lambda_spec=0.1,
):
    """
    LSTM-GAN for posvel features. Real data shape from dataset: (B, 3, T).
    LSTM generator output: (B, T, 3). LSTM discriminator input: (B, T, 3).
    """
    os.makedirs(save_path, exist_ok=True)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)

    generator = LSTMGenerator(input_channels=latent_dim, output_channels=3, hidden_size=16).to(device)
    discriminator = LSTMDiscriminator(input_size=3, hidden_size=16).to(device)

    generator.apply(weights_init)
    discriminator.apply(weights_init)

    criterion = nn.BCELoss()
    optim_d = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    optim_g = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))

    mse_scores = []
    js_scores = []

    time_start = time.perf_counter()
    for epoch in ProgressBar()(range(nb_epoch)):
        loss_g_running = 0.0
        loss_d_real_running = 0.0
        loss_d_fake_running = 0.0
        n_batches = 0

        for batch_idx, x in enumerate(train_loader):
            n_batches += 1
            x = x.to(device)                  # (B, 3, T)
            batch_size_cur, channels, seq_length = x.shape
            x_lstm = x.permute(0, 2, 1)       # (B, T, 3)

            # ------------------ discriminator ------------------
            discriminator.zero_grad()

            pred_real = discriminator(x_lstm)
            target_real = torch.ones((batch_size_cur, 1), device=device)
            loss_real = criterion(pred_real, target_real)

            z = torch.randn((batch_size_cur, seq_length, latent_dim), device=device)
            with torch.no_grad():
                generated_lstm = generator(z)     # (B, T, 3)

            pred_fake = discriminator(generated_lstm)
            target_fake = torch.zeros((batch_size_cur, 1), device=device)
            loss_fake = criterion(pred_fake, target_fake)

            loss_d = (loss_real + loss_fake) / 2.0
            loss_d.backward()
            optim_d.step()

            loss_d_real_running += loss_real.item()
            loss_d_fake_running += loss_fake.item()

            # ------------------ generator ------------------
            generator.zero_grad()

            z = torch.randn((batch_size_cur, seq_length, latent_dim), device=device)
            generated_lstm = generator(z)         # (B, T, 3)
            pred_gen = discriminator(generated_lstm)
            target_gen = torch.ones((batch_size_cur, 1), device=device)
            loss_g = criterion(pred_gen, target_gen)

            generated_nct = generated_lstm.permute(0, 2, 1)  # (B, 3, T)
            periodogram_generated = periodogram(generated_nct)
            periodogram_real = periodogram(x)
            spec_loss = torch.mean((periodogram_generated - periodogram_real) ** 2)
            loss_g = loss_g + lambda_spec * spec_loss

            loss_g.backward()
            optim_g.step()

            loss_g_running += loss_g.item()
            mse_scores.append(spec_loss.item())

            real_periodogram = periodogram_real.detach().cpu().numpy().flatten()
            generated_periodogram = periodogram_generated.detach().cpu().numpy().flatten()
            js_scores.append(js_divergence(real_periodogram, generated_periodogram))

            if epoch == 0 and batch_idx == 0:
                print("Real shape NCT:", x.shape)
                print("Real shape LSTM:", x_lstm.shape)
                print("Generated shape LSTM:", generated_lstm.shape)

        avg_mse_score = float(np.mean(mse_scores))
        avg_js_score = float(np.mean(js_scores))

        print(f"\nEpoch [{epoch + 1}/{nb_epoch}]")
        print(
            "G Loss: {:.4f}, D Real Loss: {:.4f}, D Fake Loss: {:.4f}, Spec MSE: {:.6f}, Spec JS: {:.6f}".format(
                loss_g_running / max(n_batches, 1),
                loss_d_real_running / max(n_batches, 1),
                loss_d_fake_running / max(n_batches, 1),
                avg_mse_score,
                avg_js_score,
            )
        )

    np.save(os.path.join(save_path, "mse_scores.npy"), np.asarray(mse_scores))
    np.save(os.path.join(save_path, "js_scores.npy"), np.asarray(js_scores))
    torch.save(generator.state_dict(), os.path.join(save_path, "generator.pt"))
    torch.save(discriminator.state_dict(), os.path.join(save_path, "discriminator.pt"))

    print("Training time seconds:", time.perf_counter() - time_start)
    return generator, discriminator
