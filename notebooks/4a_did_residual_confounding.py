# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.6
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Residual confounding in Difference-in-Differences
#
# Simulate panel data with **staggered treatment adoption** where the **parallel trends assumption is violated** (pretrends).

# %%
import polars as pl
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

np.random.seed(42)
plt.switch_backend("Agg")  # Non-interactive backend: save and terminate

# Paths
FIG_DIR = Path("../slides/img/pyfigures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# doubleml DR-DiD section (annex figure) is slow: set to True to rerun it
RUN_DOUBLEML = False

# Colors: blue for treated, orange for control
COLOR_TREATED = "#1f77b4"  # matplotlib blue
COLOR_CONTROL = "#ff7f0e"  # matplotlib orange

# %% [markdown]
# ## Simulate panel data with staggered treatment and pretrends
#
# - 3 treated groups adopt at different times: t=3, t=5, t=7, plus never-treated units
# - Dynamic treatment effect: 2 at treatment, decays exponentially (half-life = 1 period)
# - Unit trend slope is a NON-LINEAR function of the covariates only:
#   GAMMA * (X1^2 + X1 * X2) (X1 is the column `X`), the same function for every unit.
#   Earlier adopters have higher X, hence steeper trends: confounding goes through X,
#   so parallel trends hold *conditionally on (X, X2)*.
#
# Two designs for how X relates to the adoption cohort:
#
# - `overlap=True` (main analysis): everyone draws X from the same distribution;
#   higher X only makes early adoption *more likely* (multinomial logit).
#   Every cohort spans the whole range of X: there are untreated units at every
#   (X, t), so outcome models can be learned where they are needed.
# - `overlap=False` (overlap failure, last section): each cohort has its own
#   narrow X distribution. High-X units are all early adopters, so there are no
#   untreated observations at (high X, late t).

# %%
N_PERIODS = 10
TRUE_EFFECT = 2.0  # Effect at treatment time
HALF_LIFE = 1  # Half-life in periods
GAMMA = 0.5  # Strength of the covariate-driven trend
ADOPTION_TIMES = [3, 5, 7, None]  # None = never treated

# overlap=True: P(cohort | X) ∝ exp(PROPENSITY_STRENGTH * [3, 2, 1, 0] * (X - 0.5) + [0, 0, 0, CONTROL_BIAS])
PROPENSITY_STRENGTH = 2.0
CONTROL_BIAS = 0.5  # > 0: more never-treated units
# overlap=False: cohort-specific X means (key -1 = never treated)
X_MEAN_MAP = {3: 1.0, 5: 0.75, 7: 0.5, -1: 0.25}


def simulate(overlap: bool, n_units: int, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    common_trend = np.linspace(0, 2, N_PERIODS)
    data = []
    for i in range(n_units):
        if overlap:
            X_i = rng.normal(0.5, 0.4)
            logits = PROPENSITY_STRENGTH * np.array([3, 2, 1, 0]) * (X_i - 0.5)
            logits[-1] += CONTROL_BIAS
            p = np.exp(logits - logits.max())
            adoption_time = ADOPTION_TIMES[rng.choice(4, p=p / p.sum())]
        else:
            adoption_time = ADOPTION_TIMES[i * len(ADOPTION_TIMES) // n_units]
            X_i = rng.normal(X_MEAN_MAP[adoption_time or -1], 0.3)
        is_treated_ever = adoption_time is not None
        cohort = adoption_time if is_treated_ever else -1

        X2_i = rng.normal(0, 0.5)  # Second covariate for non-linear trend
        baseline = rng.normal(0, 1)
        slope = GAMMA * (X_i**2 + X_i * X2_i)  # non-linear in the covariates

        for t in range(N_PERIODS):
            D = int(is_treated_ever and t >= adoption_time)
            # Dynamic treatment effect: starts at TRUE_EFFECT, decays with half-life
            treatment_effect = (
                TRUE_EFFECT * 0.5 ** ((t - adoption_time) / HALF_LIFE) if D else 0.0
            )
            y = (
                baseline
                + common_trend[t]
                + slope * t
                + treatment_effect
                + rng.normal(0, 0.5)
            )
            data.append(
                {
                    "id": i,
                    "t": t,
                    "Y": y,
                    "X": X_i,
                    "X2": X2_i,
                    "D": D,
                    "adoption_time": cohort,
                    "treated_ever": int(is_treated_ever),
                }
            )
    return pl.DataFrame(data)


df = simulate(overlap=True, n_units=400)
print(df.shape)
print(
    df.filter(pl.col("t") == 0)
    .group_by("adoption_time")
    .agg(n_units=pl.len(), X_mean=pl.col("X").mean())
    .sort("adoption_time")
)


# %% [markdown]
# ## True treatment effect path

# %%
# Plot the true dynamic treatment effect
fig, ax = plt.subplots(figsize=(6, 4))

event_times_true = list(range(-5, 11))
true_effects = [
    TRUE_EFFECT * (0.5 ** (k / HALF_LIFE)) if k >= 0 else 0.0
    for k in event_times_true
]

ax.plot(
    event_times_true,
    true_effects,
    color="#2ca02c",
    linewidth=2,
    marker="D",
    markersize=8,
)
ax.axvline(0, color="black", linestyle="--", alpha=0.5)
ax.axhline(0, color="black", linestyle="--", alpha=0.5)
ax.set_xlabel("Time to treatment")
ax.set_ylabel("True treatment effect")
ax.set_title(
    "True dynamic treatment effect\n(starts at 2.0, half-life = 1 period)"
)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(FIG_DIR / "did_true_effect_path.png", dpi=100, bbox_inches="tight")
plt.savefig(FIG_DIR / "did_true_effect_path.svg", bbox_inches="tight")
plt.close(fig)

# %% [markdown]
# ## Visualize: staggered adoption + pretrends

# %%
# Single plot: individual units colored by cohort + mean lines
fig, ax = plt.subplots(figsize=(8, 5))

cohort_colors = {3: "#1f77b4", 5: "#2ca02c", 7: "#d62728", -1: COLOR_CONTROL}
cohort_labels = {3: "Adopt t=3", 5: "Adopt t=5", 7: "Adopt t=7", -1: "Control"}

# Sample units from EACH cohort (15 per cohort)
units_per_cohort = 15
for at in [3, 5, 7, -1]:
    cohort_ids = df.filter(pl.col("adoption_time") == at)["id"].unique()[
        :units_per_cohort
    ]
    for unit_id in cohort_ids:
        unit_data = df.filter(pl.col("id") == unit_id)
        color = cohort_colors[at]
        alpha = 0.3 if at > 0 else 0.15
        ax.plot(
            unit_data["t"].to_numpy(),
            unit_data["Y"].to_numpy(),
            color=color,
            alpha=alpha,
            linewidth=1,
        )

# Mean lines per cohort (thick, full opacity)
means = (
    df.group_by(["t", "adoption_time"])
    .agg(pl.col("Y").mean())
    .sort(["adoption_time", "t"])
)
for at in [3, 5, 7, -1]:
    subset = means.filter(pl.col("adoption_time") == at)
    ax.plot(
        subset["t"].to_numpy(),
        subset["Y"].to_numpy(),
        color=cohort_colors[at],
        linewidth=3,
        marker="o",
        markersize=6,
        label=cohort_labels[at],
    )

# Adoption time markers
for at in [3, 5, 7]:
    ax.axvline(at, color=cohort_colors[at], linestyle="--", alpha=0.3)

ax.set_xlabel("Time period")
ax.set_ylabel("Outcome Y")
ax.set_title("Individual units + cohort means")
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(
    FIG_DIR / "did_staggered_pretrends.png", dpi=100, bbox_inches="tight"
)
plt.savefig(FIG_DIR / "did_staggered_pretrends.svg", bbox_inches="tight")
plt.close(fig)

# %% [markdown]
# ## Cohort means aligned at treatment (event time)

# %%
# Compute event time for treated cohorts
df_means = df.with_columns(
    (pl.col("t") - pl.col("adoption_time")).alias("event_time")
)

# For controls: align at average adoption time (t=5) as pseudo-treatment
Pseudo_adoption = 5
df_means = df_means.with_columns(
    pl.when(pl.col("adoption_time") == -1)
    .then(pl.col("t") - Pseudo_adoption)
    .otherwise(pl.col("event_time"))
    .alias("event_time")
)

# Mean per cohort per event time
fig, ax = plt.subplots(figsize=(8, 5))

cohort_colors = {3: "#1f77b4", 5: "#2ca02c", 7: "#d62728", -1: COLOR_CONTROL}
cohort_labels = {3: "Adopt t=3", 5: "Adopt t=5", 7: "Adopt t=7", -1: "Control"}

for at in [3, 5, 7, -1]:
    cohort_data = df_means.filter(pl.col("adoption_time") == at)
    means = (
        cohort_data.group_by("event_time")
        .agg(pl.col("Y").mean())
        .sort("event_time")
    )
    ax.plot(
        means["event_time"].to_numpy(),
        means["Y"].to_numpy(),
        color=cohort_colors[at],
        linewidth=3,
        marker="o",
        markersize=6,
        label=cohort_labels[at],
    )

# Treatment time marker
ax.axvline(0, color="black", linestyle="--", linewidth=2, alpha=0.7)

ax.set_xlabel("Time to treatment (event time)")
ax.set_ylabel("Mean outcome")
ax.set_title("Cohort means aligned at treatment")
ax.legend(fontsize=9, loc="upper left")

plt.tight_layout()
plt.savefig(
    FIG_DIR / "did_staggered_pretrends_aligned.png",
    dpi=100,
    bbox_inches="tight",
)
plt.savefig(
    FIG_DIR / "did_staggered_pretrends_aligned.svg", bbox_inches="tight"
)
plt.close(fig)

# %%
# Two-way fixed effects: $Y_{it} = \alpha_i + \lambda_t + \tau D_{it} + \epsilon_{it}$

# %%
from pyfixest.estimation import feols

# Prepare data for pyfixest
df_twfe = df.select(["Y", "D", "id", "t"]).to_pandas()

# TWFE regression with unit and time fixed effects
fit = feols("Y ~ D | id + t", data=df_twfe)

coefs = fit.coef()
se = fit.se()
tau_twfe = coefs["D"]
se_twfe = se["D"]

print(f"Naive TWFE estimate: {tau_twfe:.3f} (SE: {se_twfe:.3f})")
print(f"True treatment effect: {TRUE_EFFECT}")
print(f"Bias: {tau_twfe - TRUE_EFFECT:.3f}")

# %% [markdown]
# ## Event-study TWFE (interaction with time-to-treatment)
#
# $Y_{it} = \alpha_i + \lambda_t + \sum_{k \\neq -1} \\tau_k \\cdot D_{it} \\times 1(t - t_i^{adopt} = k) + \\epsilon_{it}$

# %%
# Compute event time for each observation
df_es = df.with_columns(
    (pl.col("t") - pl.col("adoption_time")).alias("event_time")
)

# Keep only observations with valid event time (adoption_time > 0) or control group
df_es = df_es.filter(
    (pl.col("adoption_time") > 0) | (pl.col("adoption_time") == -1)
)

# Create event time dummies ( omit k=-1 as reference )
event_times = sorted(
    df_es.filter(pl.col("event_time") >= -4)["event_time"].unique().to_list()
)
event_times = [et for et in event_times if et != -1]  # Omit -1

df_es_pd = df_es.to_pandas()

# Build formula with event time interactions
# Y ~ D:event_time dummies | id + t
formula_terms = " + ".join([f"I(event_time == {et})" for et in event_times])
formula = f"Y ~ {formula_terms} | id + t"

fit_es = feols(formula, data=df_es_pd)

# Extract coefficients
coefs_es = fit_es.coef()
se_es = fit_es.se()

print("Event-study TWFE coefficients:")
et_values = [coefs_es[f"I(event_time == {et})"] for et in event_times]
for et, val in zip(event_times, et_values):
    print(f"  k={et}: {val:.3f}")

# %% [markdown]
# ## Event-study TWFE — same style as `did_multiplegt_dyn`

# %%
# Replicate did_multiplegt_dyn plot style (limit to -4 to +5)
# NOTE: Shift x-axis by +1 to match did convention (k=1 is first effect, k=0 is reference)
fig, ax = plt.subplots(figsize=(6.5, 4.5))

# Filter to show only up to +5 (like did package default)
MAX_EVENT_TIME = 5
plot_ets = [
    et for et in event_times if et <= MAX_EVENT_TIME - 1
]  # Shift by -1 to account for +1 shift

# Separate placebos and effects
placebo_ets = [et for et in plot_ets if et < 0]
effect_ets = [et for et in plot_ets if et >= 0]

# Plot placebos (vertical lines for CI + scatter for estimate)
# Shift x by +1 to match did convention
for et in placebo_ets:
    val = coefs_es[f"I(event_time == {et})"]
    se = se_es[f"I(event_time == {et})"]
    x = et + 1  # Shift to did convention
    ax.vlines(
        x,
        val - 1.96 * se,
        val + 1.96 * se,
        color="black",
        linewidth=1,
        alpha=0.5,
    )
    ax.scatter(x, val, color="black", s=35, zorder=3, alpha=0.7)

# Plot effects
for et in effect_ets:
    val = coefs_es[f"I(event_time == {et})"]
    se = se_es[f"I(event_time == {et})"]
    x = et + 1  # Shift to did convention
    ax.vlines(
        x,
        val - 1.96 * se,
        val + 1.96 * se,
        color="black",
        linewidth=1,
        alpha=0.5,
    )
    ax.scatter(x, val, color="black", s=35, zorder=3, alpha=0.7)

# Reference point at (0, 0) — did convention: k=0 is reference
ax.vlines(0, 0, 0, color="black", linewidth=2)
ax.scatter(0, 0, color="black", s=35, zorder=4)

# Axis lines
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)

# True effect reference: green diamonds at each event time
# did convention: k < 1 → 0, k >= 1 → TRUE_EFFECT * 0.5^(k-1)
for et in plot_ets:
    x = et + 1  # Shift to did convention
    if x >= 1:
        true_val = TRUE_EFFECT * (0.5 ** ((x - 1) / HALF_LIFE))
    else:
        true_val = 0.0
    ax.scatter(x, true_val, marker="D", color="#2ca02c", s=80, zorder=1)

# Legend for true effect
from matplotlib.lines import Line2D

legend_handle = Line2D(
    [0],
    [0],
    marker="D",
    color="w",
    markerfacecolor="#2ca02c",
    markersize=10,
    label="True effect",
)
ax.legend(handles=[legend_handle], loc="upper left", fontsize=9)

# Grid and spines
ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color="0.8")
ax.xaxis.grid(False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(axis="both", direction="out", length=4)

ax.set_xlabel("Time from Treatment", labelpad=10)
ax.set_ylabel("Estimate")
ax.set_title("Event-study TWFE", loc="center", pad=15)
ax.set_ylim(-2, 3.5)

plt.tight_layout()
plt.savefig(
    FIG_DIR / "did_event_study_twfe_style.png", dpi=100, bbox_inches="tight"
)
plt.savefig(FIG_DIR / "did_event_study_twfe_style.svg", bbox_inches="tight")
plt.close(fig)

# %%
from did_multiplegt_dyn import DidMultiplegtDyn

df_est = df.select(["Y", "id", "t", "D"]).rename(
    {
        "Y": "outcome",
        "id": "group",
        "t": "time",
        "D": "treatment",
    }
)

est = DidMultiplegtDyn(
    df=df_est,
    outcome="outcome",
    group="group",
    time="time",
    treatment="treatment",
    effects=5,
    placebo=5,
)
est.fit()

# Print per-period estimates from did_multiplegt_dyn
results = est.result["did_multiplegt_dyn"]
print("\n=== did_multiplegt_dyn per-period estimates ===")
print("\nPlacebos (pre-treatment):")
print(results["Placebos"][["Estimate", "SE"]])
print("\nEffects (post-treatment):")
print(results["Effects"][["Estimate", "SE"]])

# %% [markdown]
# ### Raw event-study (pretrends visible)

# %%
est.plot(n_placebos=None, n_effects=None)
fig = plt.gcf()
ax = fig.axes[0]
# Add true effect: green diamonds at each event time
# NOTE: did_multiplegt_dyn uses k=1 as first effect period (k=0 is reference)
# True effect: 0 for k < 1, TRUE_EFFECT * 0.5^(k-1) for k >= 1
xlim = ax.get_xlim()
for et in range(int(xlim[0]), int(xlim[1]) + 1):
    if et >= 1:
        true_val = TRUE_EFFECT * (0.5 ** ((et - 1) / HALF_LIFE))
    else:
        true_val = 0.0
    ax.scatter(et, true_val, marker="D", color="#2ca02c", s=80, zorder=1)
from matplotlib.lines import Line2D

legend_handle = Line2D(
    [0],
    [0],
    marker="D",
    color="w",
    markerfacecolor="#2ca02c",
    markersize=10,
    label="True effect",
)
ax.legend(handles=[legend_handle], loc="upper left", fontsize=9)
ax.set_ylim(-2, 3.5)
fig.savefig(
    FIG_DIR / "did_event_study_wo_controls.png", dpi=100, bbox_inches="tight"
)
fig.savefig(FIG_DIR / "did_event_study_wo_controls.svg", bbox_inches="tight")
plt.close(fig)

# %% [markdown]
# ## Residualization: helpers
#
# Idea: learn $m(X_1, X_2, t) = E[Y_{it} \mid X_{1i}, X_{2i}, t, D_{it}=0]$ on untreated
# (D = 0: never- and not-yet-treated) observations, then run DiD on
# $Y_{it} - \hat m(X_{1i}, X_{2i}, t)$. Notation: $X_1$ is the column `X`.
#
# **Cross-fitting**: units are split into K folds (by `id`). For the units of
# fold k, $\hat m$ is trained on the untreated observations of the *other*
# folds only. Without it, a flexible model memorizes the pre-treatment rows of
# a unit (residuals shrunk towards 0) but not its post-treatment rows: this
# in-sample / out-of-sample gap creates a spurious jump at treatment.

# %%
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

FEATURES = ["X", "X2", "t"]


def crossfit_residualize(df, model, features=FEATURES, n_folds=5):
    """Cross-fitted residuals Y - m_hat(features), m_hat trained on D == 0 rows."""
    X_all = df.select(features).to_numpy()
    y_all = df["Y"].to_numpy()
    untreated = df["D"].to_numpy() == 0
    groups = df["id"].to_numpy()
    pred = np.empty(len(df))
    for train_idx, test_idx in GroupKFold(n_splits=n_folds).split(X_all, y_all, groups):
        train_idx = train_idx[untreated[train_idx]]
        fitted = clone(model).fit(X_all[train_idx], y_all[train_idx])
        pred[test_idx] = fitted.predict(X_all[test_idx])
    return y_all - pred


def did_on(df, outcome_col):
    est = DidMultiplegtDyn(
        df=df.select([outcome_col, "id", "t", "D"]).rename(
            {outcome_col: "outcome", "id": "group", "t": "time", "D": "treatment"}
        ),
        outcome="outcome",
        group="group",
        time="time",
        treatment="treatment",
        effects=5,
        placebo=5,
    )
    est.fit()
    return est


def plot_did(est, title, fname):
    est.plot()
    fig = plt.gcf()
    ax = fig.axes[0]
    xlim = ax.get_xlim()
    for et in range(int(xlim[0]), int(xlim[1]) + 1):
        true_val = TRUE_EFFECT * (0.5 ** ((et - 1) / HALF_LIFE)) if et >= 1 else 0.0
        ax.scatter(et, true_val, marker="D", color="#2ca02c", s=80, zorder=1)
    ax.legend(handles=[legend_handle], loc="upper left", fontsize=9)
    ax.set_title(title)
    ax.set_ylim(-2, 3.5)
    fig.savefig(FIG_DIR / f"{fname}.png", dpi=100, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{fname}.svg", bbox_inches="tight")
    plt.close(fig)


def print_estimates(named_estimates):
    for name, e in named_estimates:
        res = e.result["did_multiplegt_dyn"]
        print(f"\n=== {name} ===")
        print("Placebos:", res["Placebos"]["Estimate"].round(2).tolist())
        print("Effects: ", res["Effects"]["Estimate"].round(2).tolist())


def make_boosting():
    return HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.05, min_samples_leaf=10, random_state=42
    )


# %% [markdown]
# ## Residualization with an additive linear model (does NOTHING)
#
# $\hat m = a + bX + cX_2 + dt$: the $bX + cX_2$ part is constant within unit
# (absorbed by unit FE / first differences) and $dt$ is common to all units
# (absorbed by time FE). The DiD estimates are therefore identical to the raw
# ones: the confounding is in the *trend*, which needs covariate × time terms.

# %%
df = df.with_columns(pl.Series("Y_resid_lin", crossfit_residualize(df, LinearRegression())))
est_lin = did_on(df, "Y_resid_lin")
plot_did(est_lin, "DiD on residuals (additive linear model)", "did_resid_linear")

# %% [markdown]
# ## Residualization with a linear model with interactions (WORKS if well specified)
#
# Degree-3 polynomial in $(X, X_2, t)$ contains the true terms $X^2 t$ and $X X_2 t$,
# but one has to know which terms to include.

# %%
model_poly = make_pipeline(PolynomialFeatures(degree=3, include_bias=False), LinearRegression())
df = df.with_columns(pl.Series("Y_resid_poly", crossfit_residualize(df, model_poly)))
est_poly = did_on(df, "Y_resid_poly")  # no figure: estimates printed in the summary below

# %% [markdown]
# ## Residualization with cross-fitted gradient boosting (WORKS under overlap)
#
# No functional form to specify: boosting learns the non-linear trend itself.

# %%
df = df.with_columns(pl.Series("Y_resid_boosting", crossfit_residualize(df, make_boosting())))
est_boosting = did_on(df, "Y_resid_boosting")
plot_did(est_boosting, "DiD on residuals (cross-fitted gradient boosting)", "did_resid_boosting")

# %%
print_estimates(
    [("raw", est), ("linear", est_lin), ("poly", est_poly), ("boosting", est_boosting)]
)

# %% [markdown]
# # Failure of overlap
#
# Same outcome model, but each cohort has its own narrow X distribution
# (`overlap=False`). Untreated observations then cover only a triangle of the
# (X, t) plane: low X at every t, high X only at early t (before the early
# adopters get treated). The post-treatment rows of the treated units, where
# $\hat m$ must predict the untreated outcome, fall in the empty corner
# (high X, late t). Tree ensembles cannot extrapolate: their prediction there
# is an average of training rows with either smaller t or smaller X, which
# underestimates the trend. The pretrend leaks into the post-treatment
# residuals, and the bias grows with time since treatment.

# %%
df_no_overlap = simulate(overlap=False, n_units=200)
df_no_overlap = df_no_overlap.with_columns(
    pl.Series("Y_resid_boosting", crossfit_residualize(df_no_overlap, make_boosting()))
)
est_boosting_no_overlap = did_on(df_no_overlap, "Y_resid_boosting")
plot_did(
    est_boosting_no_overlap,
    "DiD on residuals (gradient boosting), no overlap",
    "did_resid_boosting_no_overlap",
)
print_estimates([("boosting, no overlap", est_boosting_no_overlap)])

# %% [markdown]
# ## Overlap diagnostic
#
# Plot the support of the training data of $\hat m$ (untreated observations)
# against the points where $\hat m$ is used to impute the untreated outcome
# (treated observations). Treated points outside the cloud of untreated points
# require extrapolation.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
rng_jitter = np.random.default_rng(0)
for ax, (data_, title) in zip(
    axes,
    [(df, "With overlap (main simulation)"), (df_no_overlap, "Without overlap")],
):
    # Untreated on the left of each period tick, treated on the right
    for d, color, label, alpha, offset in [
        (0, "0.4", "Untreated: training data of $\\hat m$", 0.4, -0.22),
        (1, COLOR_TREATED, "Treated: $\\hat m$ must predict here", 0.5, 0.22),
    ]:
        sub = data_.filter(pl.col("D") == d)
        jitter = offset + rng_jitter.uniform(-0.17, 0.17, len(sub))
        ax.scatter(sub["t"].to_numpy() + jitter, sub["X"].to_numpy(), s=6, color=color, alpha=alpha, label=label)
    ax.set_title(title)
    ax.set_xlabel("Time period t")
    ax.set_xticks(range(N_PERIODS))
axes[0].set_ylabel("Covariate $X_1$")
axes[0].legend(loc="lower left", fontsize=8, markerscale=3)
plt.tight_layout()
fig.savefig(FIG_DIR / "did_overlap_diagnostic.png", dpi=100, bbox_inches="tight")
fig.savefig(FIG_DIR / "did_overlap_diagnostic.svg", bbox_inches="tight")
plt.close(fig)

# %% [markdown]
# # Doubly-robust DiD with `doubleml`
#
# `DoubleMLDIDMulti` (Callaway & Sant'Anna ATT(g, t), doubly-robust score of
# Sant'Anna & Zhao, 2020) learns the conditional trend *in first differences*,
# $g(X) = E[Y_t - Y_{pre} \mid X, \text{control}]$, plus a propensity score
# $m(X)$, both cross-fitted with any scikit-learn learner. Group-time effects
# are then aggregated into an event study. Event time convention: $e = 0$ is
# the first treated period.

# %%
def fit_doubleml_event_study(df):
    import pandas as pd
    import doubleml as dml
    from sklearn.ensemble import HistGradientBoostingClassifier

    df_dml = df.with_columns(
        g=pl.when(pl.col("adoption_time") == -1)
        .then(np.inf)
        .otherwise(pl.col("adoption_time"))
        .cast(pl.Float64)
    ).select(["id", "t", "Y", "g", "X", "X2"])
    dml_data = dml.data.DoubleMLPanelData(
        pd.DataFrame(df_dml.to_dict(as_series=False)),
        y_col="Y",
        d_cols="g",
        id_col="id",
        t_col="t",
        x_cols=["X", "X2"],
        datetime_unit="M",
    )
    dml_did = dml.did.DoubleMLDIDMulti(
        dml_data,
        ml_g=make_boosting(),
        ml_m=HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, min_samples_leaf=10, random_state=42
        ),
        control_group="not_yet_treated",
        gt_combinations="standard",
        n_folds=5,
    )
    np.random.seed(42)  # doubleml draws its cross-fitting folds with np.random
    dml_did.fit()
    return dml_did.aggregate("eventstudy").aggregated_frameworks.summary


def plot_doubleml_event_study(dml_es, fname="did_doubleml_boosting"):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    dml_es = dml_es.set_axis(dml_es.index.astype(float))  # index is stored as strings
    es = dml_es[(dml_es.index >= -4) & (dml_es.index <= 5)]
    e = es.index.to_numpy(dtype=float)
    ax.vlines(e, es["2.5 %"], es["97.5 %"], color="black", linewidth=1.5)
    ax.scatter(e, es["coef"], color="black", s=35, zorder=3)
    true_vals = [TRUE_EFFECT * 0.5 ** (k / HALF_LIFE) if k >= 0 else 0.0 for k in e]
    ax.scatter(e, true_vals, marker="D", color="#2ca02c", s=80, zorder=1)
    ax.axhline(0, color="black", linewidth=1)
    ax.axvline(-0.5, color="black", linewidth=1, linestyle="--")
    ax.legend(handles=[legend_handle], loc="upper left", fontsize=9)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color="0.8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xticks(e)
    ax.set_xlabel("Event time e (0 = first treated period)")
    ax.set_ylabel("Estimate")
    ax.set_title("doubleml DR-DiD (cross-fitted gradient boosting)")
    ax.set_ylim(-2, 3.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / f"{fname}.png", dpi=100, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{fname}.svg", bbox_inches="tight")
    plt.close(fig)


# Slow (~270 boosting fits: 2 learners x 5 folds x each (g, t)): off by default.
# The slide figure did_doubleml_boosting.png was produced with RUN_DOUBLEML = True.
if RUN_DOUBLEML:
    dml_es = fit_doubleml_event_study(df)
    print(dml_es.round(2))
    plot_doubleml_event_study(dml_es)

print("Done. Figures saved to:", FIG_DIR)
