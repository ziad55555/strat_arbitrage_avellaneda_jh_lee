import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import make_pca_config
from data_loader import load_price_panel
from returns import compute_simple_returns, get_rolling_window, filter_complete_assets
from pca_factors import run_pca_factor_model
from regressions import fit_residual_models

# ── 1. Charger les données ──

file_map_5 = {
    "AD1": "data/AD1_COMB_Curncy.xlsx",
    "CD1": "data/CD1_COMB_Curncy.xlsx",
    "EC1": "data/EC1_COMB_Curncy.xlsx",
    "SF1": "data/SF1_COMB_Curncy.xlsx",
}
file_map_6 = {
    "C1":  "data/C1_COMB_Comdty.xlsx",
    "C01": "data/CO1_Comdty.xlsx",
    "GC1": "data/GC1_COMB_Comdty.xlsx",
    "GX1": "data/GX1_Index.xlsx",
    "HG1": "data/HG1_COMB_Comdty.xlsx",
    "HI1": "data/HI1_COMB_Index.xlsx",
    "NQ1": "data/_NQ1_Index.xlsx",
    "VG1": "data/VG1_Index.xlsx",
    "W1":  "data/W1_COMB_Comdty.xlsx",
}

prices_5 = load_price_panel(file_map=file_map_5, sheet_name=0, header=5,
                            date_col="Date", price_col="PX_LAST")
prices_6 = load_price_panel(file_map=file_map_6, sheet_name=0, header=6,
                            date_col="Date", price_col="PX_LAST")
prices = pd.concat([prices_5, prices_6], axis=1)
prices = prices.interpolate(method="linear", limit_direction="both")

returns = compute_simple_returns(prices)


# ── 2. Variance Ratio test (Lo & MacKinlay 1988) ──

def variance_ratio(series: np.ndarray, q: int = 5) -> dict:
    """
    Variance ratio VR(q) with Lo-MacKinlay z-statistic.
    q = holding period in days (default 5 = weekly).

    VR < 1 → mean-reversion
    VR = 1 → random walk
    VR > 1 → momentum/trend
    """
    series = series[~np.isnan(series)]
    T = len(series)
    if T < 2 * q + 5:
        return {"VR": np.nan, "z_stat": np.nan}

    # Variance of 1-period returns
    mu = np.mean(series)
    var_1 = np.sum((series - mu) ** 2) / (T - 1)

    if var_1 < 1e-20:
        return {"VR": np.nan, "z_stat": np.nan}

    # Variance of q-period returns
    series_q = np.array([np.sum(series[i:i+q]) for i in range(T - q + 1)])
    mu_q = np.mean(series_q)
    var_q = np.sum((series_q - mu_q) ** 2) / (T - q)

    VR = var_q / (q * var_1)

    # Asymptotic z-stat under heteroskedasticity (Lo-MacKinlay 1988)
    # Simplified: z ~ (VR - 1) / sqrt(2(2q-1)(q-1) / (3q*T))
    se = np.sqrt(2.0 * (2.0 * q - 1.0) * (q - 1.0) / (3.0 * q * T))
    z_stat = (VR - 1.0) / se if se > 0 else np.nan

    return {"VR": VR, "z_stat": z_stat}


# ── 3. Test sur rendements BRUTS ──

q_test = 5  # 5 jours = horizon hebdomadaire

vr_raw = {}
for col in returns.columns:
    vals = returns[col].dropna().values
    vr_raw[col] = variance_ratio(vals, q=q_test)

vr_raw_df = pd.DataFrame(vr_raw).T
vr_raw_df.columns = ["VR_raw", "z_raw"]


# ── 4. Test sur RÉSIDUS post-PCA (le vrai test) ──

config = make_pca_config()
config.pca_mode = "variance"
config.explained_variance_target = 0.55

# On prend les 3 dernières années pour un snapshot représentatif
recent = returns.iloc[-756:]  # ~3 ans
recent = filter_complete_assets(recent)

# PCA
pca_res = run_pca_factor_model(
    returns_window=recent,
    mode=config.pca_mode,
    explained_variance_target=config.explained_variance_target,
)

# Régression pour obtenir les résidus
reg_results = fit_residual_models(
    stock_returns_window=recent,
    factor_returns_window=pca_res.factor_returns,
    dt_years=1/252,
    ou_window=60,
)

vr_resid = {}
for ticker, res in reg_results.items():
    residuals = res.residuals.dropna().values
    vr_resid[ticker] = variance_ratio(residuals, q=q_test)

vr_resid_df = pd.DataFrame(vr_resid).T
vr_resid_df.columns = ["VR_resid", "z_resid"]


# ── 5. Combiner ──

combined = vr_raw_df.join(vr_resid_df, how="outer").sort_values("VR_resid")


# ── 6. Graphe ──

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# --- Gauche : Variance Ratio par actif (brut vs résidus) ---
tickers = combined.index.tolist()
x = np.arange(len(tickers))
width = 0.35

bars1 = axes[0].barh(x + width/2, combined["VR_raw"].values, width,
                       color="#e74c3c", alpha=0.8, label="Rendements bruts", edgecolor="white")
bars2 = axes[0].barh(x - width/2, combined["VR_resid"].values, width,
                       color="#3498db", alpha=0.8, label="Résidus post-PCA", edgecolor="white")

axes[0].axvline(1.0, color="black", linestyle="--", linewidth=2, label="VR = 1 (random walk)")
axes[0].set_yticks(x)
axes[0].set_yticklabels(tickers, fontsize=10)
axes[0].set_xlabel(f"Variance Ratio VR({q_test}j)", fontsize=11)
axes[0].set_title(f"Variance Ratio — VR({q_test}j)\n"
                   f"VR < 1 = mean-reversion | VR > 1 = tendance", fontsize=12)
axes[0].legend(fontsize=9, loc="lower right")
axes[0].set_xlim(0.5, 1.8)

# Annotations
for i, ticker in enumerate(tickers):
    vr_r = combined.loc[ticker, "VR_resid"]
    if np.isfinite(vr_r):
        regime = "MR" if vr_r < 1 else "RW" if abs(vr_r - 1) < 0.05 else "Trend"
        axes[0].text(vr_r + 0.02, i - width/2, f"{vr_r:.2f}", va="center", fontsize=8,
                     color="#2c3e50", fontweight="bold")


# --- Droite : z-stats avec seuil de significativité ---
z_raw = combined["z_raw"].values
z_resid = combined["z_resid"].values

axes[1].barh(x + width/2, z_raw, width,
              color="#e74c3c", alpha=0.8, label="Rendements bruts")
axes[1].barh(x - width/2, z_resid, width,
              color="#3498db", alpha=0.8, label="Résidus post-PCA")

# Seuils de significativité à 5%
axes[1].axvline(-1.96, color="#2ecc71", linestyle=":", linewidth=2, label="z = −1.96 (MR significatif à 5%)")
axes[1].axvline(1.96, color="#e67e22", linestyle=":", linewidth=2, label="z = +1.96 (trend significatif à 5%)")
axes[1].axvline(0, color="black", linestyle="--", linewidth=1)

axes[1].set_yticks(x)
axes[1].set_yticklabels(tickers, fontsize=10)
axes[1].set_xlabel("z-statistic (Lo-MacKinlay)", fontsize=11)
axes[1].set_title("Test statistique de mean-reversion\n"
                   "z < −1.96 → mean-reversion significative", fontsize=12)
axes[1].legend(fontsize=8, loc="lower right")

plt.tight_layout()
plt.savefig("figures/variance_ratio_analysis.png", dpi=150, bbox_inches="tight")
plt.show()


# ── 7. Tableau résumé ──

print("\n" + "=" * 70)
print("VARIANCE RATIO ANALYSIS — VR(5j)")
print("=" * 70)
print(f"\n{'Ticker':<8} {'VR brut':>8} {'z brut':>8} {'VR résid':>10} {'z résid':>9} {'Régime résid':>14}")
print("-" * 60)

for ticker in combined.index:
    vr_b = combined.loc[ticker, "VR_raw"]
    z_b = combined.loc[ticker, "z_raw"]
    vr_r = combined.loc[ticker, "VR_resid"]
    z_r = combined.loc[ticker, "z_resid"]

    if np.isfinite(z_r):
        if z_r < -1.96:
            regime = "MEAN-REVERT ✓"
        elif z_r > 1.96:
            regime = "TREND ✗"
        else:
            regime = "Random walk"
    else:
        regime = "N/A"

    print(f"{ticker:<8} {vr_b:>8.3f} {z_b:>8.2f} {vr_r:>10.3f} {z_r:>9.2f} {regime:>14}")

n_mr = sum(1 for t in combined.index
           if np.isfinite(combined.loc[t, "z_resid"]) and combined.loc[t, "z_resid"] < -1.96)
n_total = sum(1 for t in combined.index if np.isfinite(combined.loc[t, "z_resid"]))

print(f"\n→ {n_mr}/{n_total} actifs ont des résidus mean-reverting significatifs (z < -1.96)")
print(f"→ La stratégie Avellaneda SUPPOSE que tous le sont")
if n_mr < n_total / 2:
    print("→ L'hypothèse de mean-reversion est REJETÉE pour la majorité de l'univers")