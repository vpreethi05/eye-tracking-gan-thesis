import numpy as np
import matplotlib.pyplot as plt

models = ["TCN-LSGAN", "TCN-BCE", "TCN-WGAN-GP", "WGAN-GP", "LSTM-CNN"]
tasks = ["Random Pixel", "Vanishing Saccade", "Flickering Cross", "Waldo"]

# -----------------------------
# Velocity-only benchmark
# -----------------------------
vel_hist = np.array([
    [0.0327, 0.0156, 0.0214, 0.0404],
    [0.0370, 0.0238, 0.0378, 0.0357],
    [0.0374, 0.0230, 0.0252, 0.0236],
    [0.0361, 0.0355, 0.0347, 0.0438],
    [0.0414, 0.0092, 0.0640, 0.0215],
])

vel_spec = np.array([
    [0.0046, 0.0646, 0.0129, 0.0063],
    [0.0222, 0.0608, 0.0188, 0.0511],
    [0.0333, 0.0774, 0.0255, 0.0551],
    [0.0187, 0.0640, 0.0185, 0.0211],
    [0.0195, 0.0684, 0.0181, 0.0067],
])

vel_acf = np.array([
    [0.0121, 0.0381, 0.0168, 0.0297],
    [0.0272, 0.0353, 0.0212, 0.0429],
    [0.0402, 0.0402, 0.0259, 0.0491],
    [0.0415, 0.0415, 0.0270, 0.0871],
    [0.0236, 0.0369, 0.0282, 0.0171],
])

# -----------------------------
# Position-velocity benchmark
# -----------------------------
pos_hist = np.array([
    [0.0206, 0.0248, 0.0292, 0.0449],
    [0.0242, 0.0396, 0.0188, 0.0137],
    [0.0371, 0.0712, 0.0983, 0.0220],
    [0.0647, 0.0714, 0.0490, 0.0457],
    [0.5989, 0.5791, 0.6258, 0.1613],
])

pos_spec = np.array([
    [0.0766, 0.0848, 0.0229, 0.0066],
    [0.0701, 0.0766, 0.0769, 0.0257],
    [0.1313, 0.1219, 0.0625, 0.0598],
    [0.0284, 0.0860, 0.0394, 0.0212],
    [0.0339, 0.1598, 0.1416, 0.0660],
])

pos_acf = np.array([
    [0.0401, 0.0529, 0.0267, 0.0316],
    [0.0478, 0.0413, 0.0467, 0.0582],
    [0.0992, 0.0471, 0.0618, 0.0458],
    [0.0497, 0.0400, 0.0376, 0.0871],
    [0.0260, 0.0486, 0.0493, 0.0255],
])

def draw_heatmap(ax, data, title):
    im = ax.imshow(data, aspect="auto", cmap="viridis")

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels(tasks, rotation=25, ha="right", fontsize=11)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=11)

    threshold = data.min() + 0.55 * (data.max() - data.min())

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            text_color = "black" if val > threshold else "white"
            ax.text(
                j, i, f"{val:.4f}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=text_color
            )

    return im

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

ims = []
ims.append(draw_heatmap(axes[0, 0], vel_hist, "Velocity-only: Histogram JS"))
ims.append(draw_heatmap(axes[0, 1], vel_spec, "Velocity-only: Spectral JS"))
ims.append(draw_heatmap(axes[0, 2], vel_acf,  "Velocity-only: ACF MAE"))

ims.append(draw_heatmap(axes[1, 0], pos_hist, "PosVel: Histogram JS"))
ims.append(draw_heatmap(axes[1, 1], pos_spec, "PosVel: Spectral JS"))
ims.append(draw_heatmap(axes[1, 2], pos_acf,  "PosVel: ACF MAE"))

for ax, im in zip(axes.ravel(), ims):
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=10)

plt.tight_layout()
plt.savefig("benchmark_heatmaps_updated.png", dpi=300, bbox_inches="tight")
plt.savefig("benchmark_heatmaps_updated.pdf", bbox_inches="tight")
plt.show()