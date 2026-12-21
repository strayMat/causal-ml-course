"""Generate an illustration of good R^2 & unbiased mean with poor calibration."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from mleco.constants import DIR2FIG

rng = np.random.default_rng(42)

# Synthetic dataset: strong true signal X -> Y, plus small irreducible noise
n = 3000
X = rng.uniform(0, 30, size=(n, 1))
y = X[:, 0] + rng.normal(0, 2.0, size=n)
y = np.clip(y, 0, 30)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42
)

# Strongly regularized Ridge model: unbiased mean, good R^2 (~0.77),
# but severe shrinkage toward the mean (poor calibration in the tails)
model = Ridge(alpha=90_000.0)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mu_obs = y_test.mean()
mu_pred = y_pred.mean()
print(f"R2 = {r2:.2f} | mean obs = {mu_obs:.2f} | mean pred = {mu_pred:.2f}")

# Split observed range into 4 quarters
edges = np.linspace(0, 30, 5)
labels = ["Q1\n(low)", "Q2", "Q3", "Q4\n(high)"]

fig, ax = plt.subplots(figsize=(5.8, 5.2), dpi=200)

for i in range(4):
    ax.axvspan(
        edges[i],
        edges[i + 1],
        color="#f3f4f6" if i % 2 == 0 else "#ffffff",
        zorder=0,
    )
    ax.axvline(edges[i], color="#d1d5db", linestyle=":", linewidth=0.9, zorder=1)
ax.axvline(edges[4], color="#d1d5db", linestyle=":", linewidth=0.9, zorder=1)

# Scatter cloud
ax.scatter(
    y_test, y_pred, s=12, alpha=0.22, color="#6b7280", edgecolors="none", zorder=2
)

# Perfect calibration diagonal
ax.plot(
    [0, 30],
    [0, 30],
    color="#1b7f5a",
    linestyle="--",
    linewidth=2.0,
    label=r"Perfect calibration ($\hat{Y} = Y$)",
    zorder=3,
)

# Quarter means & vertical bias arrows
for i in range(4):
    mask = (y_test >= edges[i]) & (
        y_test < edges[i + 1] + (1e-9 if i == 3 else 0.0)
    )
    mx = y_test[mask].mean()
    my = y_pred[mask].mean()
    ax.annotate(
        "",
        xy=(mx, my),
        xytext=(mx, mx),
        arrowprops=dict(arrowstyle="->", color="#2678d1", lw=1.8),
        zorder=5,
    )
    ax.scatter(
        [mx],
        [my],
        s=75,
        color="#e8642c",
        edgecolor="white",
        linewidth=1.2,
        zorder=6,
        label=r"Quarter mean ($\mathbb{E}[\hat{Y} \mid Q_k]$)" if i == 0 else None,
    )
    ax.text(
        (edges[i] + edges[i + 1]) / 2,
        29.3,
        labels[i],
        ha="center",
        va="top",
        fontsize=9,
        color="#374151",
        fontweight="bold",
    )
    diff = my - mx
    va = "bottom" if diff > 0 else "top"
    dy = 0.9 if diff > 0 else -1.0
    ax.text(
        mx,
        my + dy,
        f"{diff:+.1f}",
        ha="center",
        va=va,
        fontsize=9.5,
        fontweight="bold",
        color="#2678d1",
    )

# Global mean point (unbiased)
ax.scatter(
    [mu_obs],
    [mu_pred],
    s=110,
    marker="D",
    color="#1b7f5a",
    edgecolor="white",
    linewidth=1.3,
    zorder=7,
    label=f"Global mean OK ({mu_obs:.1f} vs {mu_pred:.1f})",
)

# Range bars placed cleanly inside the axes borders (no tick overlap)
ax.plot(
    [y_test.min(), y_test.max()],
    [0.45, 0.45],
    color="#1b7f5a",
    lw=4.5,
    solid_capstyle="butt",
    zorder=4,
)
ax.plot(
    [0.45, 0.45],
    [y_pred.min(), y_pred.max()],
    color="#e8642c",
    lw=4.5,
    solid_capstyle="butt",
    zorder=4,
)

ax.set_xlim(0, 30)
ax.set_ylim(0, 30)
ax.set_xlabel(
    f"Observed $Y$ (range: {y_test.min():.0f}–{y_test.max():.0f})",
    fontsize=11,
    labelpad=6,
)
ax.set_ylabel(
    f"Predicted $\\hat{{Y}}$ (compressed: {y_pred.min():.0f}–{y_pred.max():.0f})",
    fontsize=11,
    labelpad=6,
)
ax.set_title(
    f"Good $R^2 = {r2:.2f}$ & unbiased mean, yet poor calibration",
    fontsize=11.5,
    fontweight="bold",
    pad=10,
)
ax.legend(
    loc="lower right",
    fontsize=8.5,
    frameon=True,
    facecolor="white",
    framealpha=0.95,
)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

DIR2FIG.mkdir(parents=True, exist_ok=True)
out = DIR2FIG / "calibration_illustration.svg"
fig.tight_layout()
fig.savefig(out, bbox_inches="tight")
print("Saved:", out)
