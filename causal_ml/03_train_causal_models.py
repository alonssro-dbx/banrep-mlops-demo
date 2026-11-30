# ============================================
# causal_ml/03_train_causal_models.py
# Entrenar modelos de efecto heterogéneo (CATE / uplift) con EconML + MLflow
# ============================================
# Pregunta de negocio: ¿a QUÉ clientes conviene enviarles el cupón?
#   CATE(x) = E[ Y(1) - Y(0) | X = x ]  → efecto esperado del cupón por cliente
#
# Modelos comparados:
#   • TLearner         → dos modelos separados (tratados / control)
#   • XLearner         → meta-learner robusto a grupos desbalanceados
#   • LinearDML        → Double Machine Learning, CATE lineal + intervalos
#   • CausalForestDML  → Double ML + bosque causal (no lineal) + intervalos
#
# Métricas:
#   • r_score   → R-Score (EconML) en validación. NO requiere la verdad,
#                 es lo que usarías en la vida real para elegir modelo.
#   • pehe      → RMSE del CATE vs efecto real (solo posible en simulación)
#   • ate_error → |ATE estimado - ATE real|   (solo posible en simulación)
#   • top30_true_uplift → efecto real promedio del 30% de clientes con mayor
#                 CATE estimado (¿el modelo prioriza bien?)
# ============================================
# ⚠️ REQUERIDO: descomentar y ejecutar en la primera celda (Databricks ML Runtime)
# %pip install econml
# dbutils.library.restartPython()

# 👇 CAMBIAR AQUÍ: poner el nombre de tu catálogo
CATALOG = "mlops_demo_catalog"

import mlflow
import mlflow.pyfunc
from mlflow.models import infer_signature
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import econml
from econml.dml import LinearDML, CausalForestDML
from econml.metalearners import TLearner, XLearner
from econml.score import RScorer
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.model_selection import train_test_split

FEATURES = [
    "total_transactions", "total_spend", "avg_transaction_value",
    "max_transaction_value", "total_items_purchased",
    "customer_lifetime_days", "distinct_purchase_days",
    "distinct_products", "distinct_franchises",
    "distinct_payment_methods", "avg_quantity_per_transaction",
    "avg_purchase_hour"
]

# --- Configurar experimento ---
user = spark.sql("SELECT current_user()").collect()[0][0]
mlflow.set_experiment(f"/Users/{user}/demo-bakehouse-causal-ml")

# --- Cargar datos ---
df = spark.table(f"{CATALOG}.silver.causal_campaign_experiment").toPandas()
X = df[FEATURES].astype(float)
T = df["treatment"].astype(int).values
Y = df["outcome_spend_30d"].astype(float).values
tau_true = df["true_effect"].values  # ⚠️ solo para evaluación, nunca para entrenar

(X_tr, X_val, T_tr, T_val, Y_tr, Y_val, tau_tr, tau_val) = train_test_split(
    X, T, Y, tau_true, test_size=0.3, random_state=42, stratify=T
)

# --- Wrapper pyfunc: el endpoint recibe features y devuelve el CATE ---
class CateModel(mlflow.pyfunc.PythonModel):
    def __init__(self, estimator, features):
        self.estimator = estimator
        self.features = features

    def predict(self, context, model_input, params=None):
        X_in = model_input[self.features].astype(float).values
        return pd.DataFrame({"cate": np.asarray(self.estimator.effect(X_in)).ravel()})

# --- Scorer de validación (no usa la verdad) ---
scorer = RScorer(
    model_y=GradientBoostingRegressor(random_state=42),
    model_t=GradientBoostingClassifier(random_state=42),
    discrete_treatment=True, cv=3, random_state=42,
)
scorer.fit(Y_val, T_val, X=X_val.values)

def reg():
    return GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=42)

def clf():
    return GradientBoostingClassifier(n_estimators=200, max_depth=4, random_state=42)

models = {
    "TLearner": TLearner(models=reg()),
    "XLearner": XLearner(models=reg(), propensity_model=clf()),
    "LinearDML": LinearDML(model_y=reg(), model_t=clf(), discrete_treatment=True,
                           cv=3, random_state=42),
    "CausalForestDML": CausalForestDML(model_y=reg(), model_t=clf(), discrete_treatment=True,
                                       n_estimators=300, min_samples_leaf=20,
                                       cv=3, random_state=42),
}

true_ate_val = tau_val.mean()
best_score, best_model_name = -np.inf, ""
results = []

for name, est in models.items():
    with mlflow.start_run(run_name=name):
        mlflow.set_tag("stage", "cate_model")
        est.fit(Y_tr, T_tr, X=X_tr.values)

        cate_val = np.asarray(est.effect(X_val.values)).ravel()
        r_score = scorer.score(est)
        ate_hat = cate_val.mean()
        pehe = np.sqrt(np.mean((cate_val - tau_val) ** 2))
        top30 = cate_val >= np.quantile(cate_val, 0.7)
        top30_true_uplift = tau_val[top30].mean()

        metrics = {
            "r_score": r_score,
            "ate_estimate": ate_hat,
            "true_ate": true_ate_val,
            "ate_error": abs(ate_hat - true_ate_val),
            "pehe": pehe,
            "top30_true_uplift": top30_true_uplift,
        }
        # Intervalo de confianza del ATE (solo estimadores con inferencia: DML)
        try:
            lo, hi = est.ate_interval(X_val.values, alpha=0.05)
            metrics.update({"ate_ci_lower": float(lo), "ate_ci_upper": float(hi)})
        except Exception:
            pass

        mlflow.log_params({"model_type": name, "n_features": len(FEATURES),
                           "n_train": len(X_tr), "econml_version": econml.__version__})
        mlflow.log_metrics(metrics)

        # Gráfico: CATE estimado vs efecto real
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(tau_val, cate_val, s=3, alpha=0.3)
        lims = [min(tau_val.min(), cate_val.min()), max(tau_val.max(), cate_val.max())]
        ax.plot(lims, lims, "r--", lw=1)
        ax.set_xlabel("Efecto real"); ax.set_ylabel("CATE estimado"); ax.set_title(name)
        mlflow.log_figure(fig, "cate_vs_true.png")
        plt.close(fig)

        if hasattr(est, "feature_importances_"):
            imp = pd.DataFrame({"feature": FEATURES, "importance": est.feature_importances_})
            mlflow.log_table(imp.sort_values("importance", ascending=False),
                             "cate_feature_importance.json")

        # Log del modelo como pyfunc (input: features, output: cate)
        sample = X_tr.head(50)
        wrapper = CateModel(est, FEATURES)
        signature = infer_signature(sample, wrapper.predict(None, sample))
        mlflow.pyfunc.log_model(
            "model",
            python_model=wrapper,
            signature=signature,
            input_example=sample.head(2),
            pip_requirements=[
                f"econml=={econml.__version__}",
                f"scikit-learn=={sklearn.__version__}",
                f"numpy=={np.__version__}",
                f"pandas=={pd.__version__}",
                f"mlflow=={mlflow.__version__}",
            ],
        )

        results.append({"model": name, **metrics})
        print(f"{name}: R-Score={r_score:.4f} | ATE={ate_hat:,.2f} (real {true_ate_val:,.2f}) "
              f"| PEHE={pehe:,.2f} | Top30 uplift real={top30_true_uplift:,.2f}")

        if r_score > best_score:
            best_score, best_model_name = r_score, name

print("\n" + pd.DataFrame(results).round(4).to_string(index=False))
print(f"\n🏆 Mejor modelo por R-Score: {best_model_name} (R-Score={best_score:.4f})")
