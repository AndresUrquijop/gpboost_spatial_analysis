"""
Examen 2 - GPBoost espacial
Universidad Nacional de Colombia
Maestría en Geomática
"""

# ============================================================
# Librerías
# ============================================================

# Instalar una sola vez:
# pip install gpboost shap matplotlib numpy scipy scikit-learn pandas lightgbm

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor
import warnings

warnings.filterwarnings("ignore")

import gpboost as gpb
import shap
import lightgbm as lgb

# ============================================================
# 1. Simulación de datos espaciales
# ============================================================

np.random.seed(42)

# Parámetros del GP
sigma2_1 = 0.35
rho = 0.1
sigma2 = 0.1

# Número de datos
n = 200
nx = 50

print("=" * 60)
print("Simulación de datos")
print("=" * 60)

# ------------------------------------------------------------
# Coordenadas entrenamiento
# ------------------------------------------------------------

coords_list = []

while len(coords_list) < n:
    c = np.random.uniform(size=2)

    # Se excluye esta zona para evaluar extrapolación espacial
    if not (c[0] >= 0.6 and c[1] >= 0.6):
        coords_list.append(c)

coords = np.array(coords_list)

# ------------------------------------------------------------
# Coordenadas prueba
# ------------------------------------------------------------

grid = np.linspace(1 / nx, 1, nx)

s1, s2 = np.meshgrid(grid, grid)

coords_test = np.column_stack([s1.ravel(), s2.ravel()])

n_test = nx * nx

# ------------------------------------------------------------
# Matriz de covarianza
# ------------------------------------------------------------

n_all = n + n_test

coords_all = np.vstack([coords_test, coords])

D = cdist(coords_all, coords_all)

Sigma = sigma2_1 * np.exp(-D / rho) + np.eye(n_all) * 1e-10

# Simulación GP

C = np.linalg.cholesky(Sigma)

b_all = C @ np.random.normal(size=n_all)

b_train = b_all[n_test:]
b_test = b_all[:n_test]

# ------------------------------------------------------------
# Función media verdadera
# ------------------------------------------------------------

def f1d(x):

    x = np.array(x)

    x = np.where(x == 0.5, 0.5000001, x)

    return (
        np.sin(3 * np.pi * x)
        + (1 + 3 * np.maximum(0, x - 0.5) / (x - 0.5))
        - 3
    )

# ------------------------------------------------------------
# Datos entrenamiento
# ------------------------------------------------------------

X = np.random.rand(n, 2)

F_X_train = f1d(X[:, 0])

xi_train = np.sqrt(sigma2) * np.random.normal(size=n)

y = F_X_train + b_train + xi_train

# ------------------------------------------------------------
# Datos prueba
# ------------------------------------------------------------

x_test = np.linspace(0, 1, n_test)

x_test = np.where(x_test == 0.5, 0.5000001, x_test)

X_test = np.column_stack([x_test, np.zeros(n_test)])

F_X_test = f1d(X_test[:, 0])

xi_test = np.sqrt(sigma2) * np.random.normal(size=n_test)

y_test = F_X_test + b_test + xi_test

print(f"Datos entrenamiento: {n}")
print(f"Datos prueba: {n_test}")

# ============================================================
# 2. Figura datos simulados
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

fig.suptitle("Figura 1. Datos simulados", fontsize=13)

# Función verdadera

x_plot = np.linspace(0, 1, 200)

axes[0].plot(x_plot, f1d(x_plot), linewidth=2)

axes[0].set_title("F(X) verdadera")

axes[0].set_xlabel("Covariable 1")

axes[0].grid(True, alpha=0.3)

# GP verdadero

sc1 = axes[1].scatter(
    coords_test[:, 0],
    coords_test[:, 1],
    c=b_test,
    cmap="RdYlBu_r",
    s=8
)

plt.colorbar(sc1, ax=axes[1])

axes[1].set_title("GP verdadero")

# Datos observados

sc2 = axes[2].scatter(
    coords[:, 0],
    coords[:, 1],
    c=y,
    cmap="RdYlBu_r",
    s=20
)

plt.colorbar(sc2, ax=axes[2])

axes[2].set_title("Datos observados")

plt.tight_layout()

plt.savefig("fig1_datos_simulados.png", dpi=300)

plt.close()

print("Figura 1 guardada")

# ============================================================
# 3. Entrenamiento GPBoost
# ============================================================

print("\nEntrenando GPBoost...\n")

gp_model = gpb.GPModel(
    gp_coords=coords,
    cov_function="exponential"
)

data_train = gpb.Dataset(X, y)

params = {
    "objective": "regression_l2",
    "learning_rate": 0.01,
    "max_depth": 3,
    "min_data_in_leaf": 10,
    "num_leaves": 1024,
    "verbose": -1
}

bst = gpb.train(
    params=params,
    train_set=data_train,
    gp_model=gp_model,
    num_boost_round=247
)

# ============================================================
# Predicciones
# ============================================================

pred = bst.predict(
    data=X_test,
    gp_coords_pred=coords_test,
    predict_var=True,
    pred_latent=True
)

pred_resp = bst.predict(
    data=X_test,
    gp_coords_pred=coords_test,
    predict_var=False,
    pred_latent=False
)

y_pred_gpboost = pred_resp["response_mean"]

F_pred = pred["fixed_effect"]

GP_pred_mean = pred["random_effect_mean"]

GP_pred_var = pred["random_effect_cov"]

rmse_gpboost = np.sqrt(
    np.mean((y_pred_gpboost - y_test) ** 2)
)

print(f"RMSE GPBoost: {rmse_gpboost:.6f}")

results = {}

results["GPBoost"] = rmse_gpboost

# ============================================================
# 4. Figura predicciones
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

fig.suptitle("Figura 2. Predicciones GPBoost", fontsize=13)

# GP verdadero

sc = axes[0, 0].scatter(
    coords_test[:, 0],
    coords_test[:, 1],
    c=b_test,
    cmap="RdYlBu_r",
    s=6
)

plt.colorbar(sc, ax=axes[0, 0])

axes[0, 0].set_title("GP verdadero")

# GP predicho

sc = axes[0, 1].scatter(
    coords_test[:, 0],
    coords_test[:, 1],
    c=GP_pred_mean,
    cmap="RdYlBu_r",
    s=6
)

plt.colorbar(sc, ax=axes[0, 1])

axes[0, 1].set_title("GP predicho")

# Incertidumbre

sc = axes[0, 2].scatter(
    coords_test[:, 0],
    coords_test[:, 1],
    c=np.sqrt(GP_pred_var),
    cmap="YlOrRd",
    s=6
)

plt.colorbar(sc, ax=axes[0, 2])

axes[0, 2].set_title("Desviación estándar")

# Función verdadera

sort_idx = np.argsort(X_test[:, 0])

axes[1, 0].plot(
    X_test[sort_idx, 0],
    F_X_test[sort_idx],
    linewidth=2,
    label="Verdadera"
)

axes[1, 0].legend()

axes[1, 0].grid(True, alpha=0.3)

axes[1, 0].set_title("F(X) verdadera")

# Función predicha

axes[1, 1].plot(
    X_test[sort_idx, 0],
    F_pred[sort_idx],
    linewidth=2,
    label="Predicha"
)

axes[1, 1].plot(
    X_test[sort_idx, 0],
    F_X_test[sort_idx],
    "--",
    alpha=0.5,
    label="Verdadera"
)

axes[1, 1].legend()

axes[1, 1].grid(True, alpha=0.3)

axes[1, 1].set_title("F(X) predicha")

# Residuos

residuos = y_pred_gpboost - y_test

sc = axes[1, 2].scatter(
    coords_test[:, 0],
    coords_test[:, 1],
    c=residuos,
    cmap="RdYlGn",
    s=6
)

plt.colorbar(sc, ax=axes[1, 2])

axes[1, 2].set_title("Residuos")

plt.tight_layout()

plt.savefig("fig2_predicciones.png", dpi=300)

plt.close()

print("Figura 2 guardada")

# ============================================================
# 5. Comparación covarianzas
# ============================================================

print("\nComparando funciones de covarianza...\n")

cov_functions = [
    "exponential",
    "gaussian"
]

cov_results = {}

for cov_fn in cov_functions:

    print(f"Covarianza: {cov_fn}")

    gp_m = gpb.GPModel(
        gp_coords=coords,
        cov_function=cov_fn
    )

    d_tr = gpb.Dataset(X, y)

    bst_cov = gpb.train(
        params=params,
        train_set=d_tr,
        gp_model=gp_m,
        num_boost_round=247
    )

    pr = bst_cov.predict(
        data=X_test,
        gp_coords_pred=coords_test,
        predict_var=False,
        pred_latent=False
    )

    rmse_cov = np.sqrt(
        np.mean((pr["response_mean"] - y_test) ** 2)
    )

    cov_results[cov_fn] = rmse_cov

    print(f"RMSE: {rmse_cov:.6f}")

# ============================================================
# 6. GP lineal
# ============================================================

print("\nGP lineal...\n")

X1 = np.column_stack([np.ones(n), X])

gp_linear = gpb.GPModel(
    gp_coords=coords,
    cov_function="exponential"
)

gp_linear.fit(y=y, X=X1)

X1_test = np.column_stack([np.ones(n_test), X_test])

pred_lin = gp_linear.predict(
    gp_coords_pred=coords_test,
    X_pred=X1_test
)

rmse_lin = np.sqrt(
    np.mean((pred_lin["mu"] - y_test) ** 2)
)

results["GP Lineal"] = rmse_lin

print(f"RMSE GP Lineal: {rmse_lin:.6f}")

# ============================================================
# 7. L2Boost
# ============================================================

print("\nL2Boost...\n")

XC = np.hstack([X, coords])

X_testC = np.hstack([X_test, coords_test])

d_lgb = lgb.Dataset(XC, y)

params_l2 = {
    "objective": "regression_l2",
    "learning_rate": 0.05,
    "max_depth": 10,
    "min_data_in_leaf": 20,
    "num_leaves": 1024,
    "verbose": -1
}

bst_l2 = lgb.train(
    params_l2,
    d_lgb,
    num_boost_round=176
)

pred_l2 = bst_l2.predict(X_testC)

rmse_l2 = np.sqrt(
    np.mean((pred_l2 - y_test) ** 2)
)

results["L2Boost"] = rmse_l2

print(f"RMSE L2Boost: {rmse_l2:.6f}")

# ============================================================
# 8. Random Forest
# ============================================================

print("\nRandom Forest...\n")

rf = RandomForestRegressor(
    n_estimators=500,
    max_features=3,
    random_state=1,
    n_jobs=-1
)

rf.fit(XC, y)

pred_rf = rf.predict(X_testC)

rmse_rf = np.sqrt(
    np.mean((pred_rf - y_test) ** 2)
)

results["Random Forest"] = rmse_rf

print(f"RMSE RF: {rmse_rf:.6f}")

# ============================================================
# 9. SHAP
# ============================================================

print("\nCalculando SHAP...\n")

explainer = shap.TreeExplainer(bst)

shap_values = explainer.shap_values(X)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

fig.suptitle("Figura 3. SHAP", fontsize=13)

plt.sca(axes[0])

shap.summary_plot(
    shap_values,
    X,
    feature_names=["Covariable 1", "Covariable 2"],
    show=False
)

axes[0].set_title("SHAP summary")

plt.sca(axes[1])

shap.dependence_plot(
    0,
    shap_values,
    X,
    feature_names=["Covariable 1", "Covariable 2"],
    interaction_index=1,
    ax=axes[1],
    show=False
)

axes[1].set_title("Dependence plot")

axes[1].grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig("fig3_shap.png", dpi=300)

plt.close()

print("Figura 3 guardada")

# ============================================================
# 10. Comparación final
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

fig.suptitle("Figura 4. Comparación final", fontsize=13)

# Modelos

modelos = list(results.keys())

rmses = [results[m] for m in modelos]

bars = axes[0].bar(modelos, rmses)

axes[0].set_ylabel("RMSE")

axes[0].set_title("RMSE por modelo")

axes[0].tick_params(axis="x", rotation=15)

for bar, val in zip(bars, rmses):

    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.005,
        f"{val:.4f}",
        ha="center"
    )

axes[0].grid(True, alpha=0.3)

# Covarianzas

cov_names = list(cov_results.keys())

cov_rmses = [cov_results[k] for k in cov_names]

bars2 = axes[1].bar(cov_names, cov_rmses)

axes[1].set_ylabel("RMSE")

axes[1].set_title("Funciones de covarianza")

for bar, val in zip(bars2, cov_rmses):

    axes[1].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.001,
        f"{val:.4f}",
        ha="center"
    )

axes[1].grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig("fig4_comparativo.png", dpi=300)

plt.close()

print("Figura 4 guardada")

# ============================================================
# Resumen
# ============================================================

print("\n" + "=" * 60)
print("Resultados finales")
print("=" * 60)

for modelo, rmse in sorted(results.items(), key=lambda x: x[1]):

    print(f"{modelo:<20} {rmse:.6f}")

print("\nCovarianzas:")

for fn, rmse in cov_results.items():

    print(f"{fn:<15} {rmse:.6f}")

print("\nProceso terminado")