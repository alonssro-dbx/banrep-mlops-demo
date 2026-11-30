# ============================================
# causal_ml/02_causal_analysis_dowhy.py
# Identificar y estimar el efecto promedio (ATE) con DoWhy + refutaciones
# ============================================
# Las 4 etapas de DoWhy:
#   1. MODELAR    → declarar supuestos causales (qué variables confunden)
#   2. IDENTIFICAR → ¿se puede estimar el efecto con estos supuestos? (backdoor)
#   3. ESTIMAR    → calcular el ATE con varios estimadores
#   4. REFUTAR    → pruebas de robustez que intentan "romper" la estimación
# ============================================
# ⚠️ REQUERIDO: descomentar y ejecutar en la primera celda (Databricks ML Runtime)
# %pip install dowhy econml
# dbutils.library.restartPython()

# 👇 CAMBIAR AQUÍ: poner el nombre de tu catálogo
CATALOG = "mlops_demo_catalog"

import mlflow
import pandas as pd
from dowhy import CausalModel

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

# --- Cargar experimento simulado ---
df = spark.table(f"{CATALOG}.silver.causal_campaign_experiment").toPandas()
df["treatment"] = df["treatment"].astype(bool)
true_ate = df["true_effect"].mean()  # solo conocido porque es simulación

# --- 1. MODELAR: supuesto = todas las métricas históricas son causas comunes ---
model = CausalModel(
    data=df[FEATURES + ["treatment", "outcome_spend_30d"]],
    treatment="treatment",
    outcome="outcome_spend_30d",
    common_causes=FEATURES,
)

# --- 2. IDENTIFICAR ---
identified = model.identify_effect(proceed_when_unidentifiable=True)
print(identified)

# --- 3. ESTIMAR con varios métodos ---
naive_ate = (df.loc[df.treatment, "outcome_spend_30d"].mean()
             - df.loc[~df.treatment, "outcome_spend_30d"].mean())

estimators = {
    "Regresión lineal (backdoor)": ("linear_regression", "backdoor.linear_regression", {}),
    "Propensity Score Weighting (IPW)": (
        "ipw", "backdoor.propensity_score_weighting", {"weighting_scheme": "ips_weight"}),
    "Propensity Score Stratification": (
        "ps_stratification", "backdoor.propensity_score_stratification", {}),
}

results = [{"method": "Diferencia ingenua (sin ajuste)", "ate_estimate": naive_ate}]
estimates = {}
for label, (key, method, params) in estimators.items():
    est = model.estimate_effect(identified, method_name=method, method_params=params)
    estimates[label] = (key, est)
    results.append({"method": label, "ate_estimate": float(est.value)})

summary = pd.DataFrame(results)
summary["true_ate"] = true_ate
summary["abs_error"] = (summary["ate_estimate"] - true_ate).abs()
summary["relative_error_pct"] = (100 * summary["abs_error"] / abs(true_ate)).round(2)
print(summary.to_string(index=False))

# --- 4. REFUTAR la estimación de regresión lineal ---
base_est = estimates["Regresión lineal (backdoor)"][1]
refuters = {
    # Agregar una causa común aleatoria NO debería cambiar el efecto
    "random_common_cause": {"num_simulations": 20},
    # Reemplazar el tratamiento por uno aleatorio → el efecto debería ser ~0
    "placebo_treatment_refuter": {"placebo_type": "permute", "num_simulations": 20},
    # Estimar con un subconjunto de datos → el efecto debería ser estable
    "data_subset_refuter": {"subset_fraction": 0.8, "num_simulations": 20},
}

refutations = []
for name, params in refuters.items():
    ref = model.refute_estimate(identified, base_est, method_name=name, **params)
    print(ref)
    res = getattr(ref, "refutation_result", None)
    p_value = res.get("p_value") if isinstance(res, dict) else None
    refutations.append({"refuter": name, "original": float(ref.estimated_effect),
                        "new_effect": float(ref.new_effect), "p_value": p_value})

refutations_df = pd.DataFrame(refutations)
print(refutations_df.to_string(index=False))

# --- Registrar en MLflow ---
with mlflow.start_run(run_name="DoWhy_ATE_analysis"):
    mlflow.set_tag("stage", "ate_analysis")
    mlflow.log_metric("true_ate", true_ate)
    mlflow.log_metric("naive_ate", naive_ate)
    for key, est in estimates.values():
        mlflow.log_metric(f"ate_{key}", float(est.value))
    for r in refutations:
        mlflow.log_metric(f"refute_{r['refuter']}_new_effect", r["new_effect"])
    mlflow.log_table(summary, "ate_summary.json")
    mlflow.log_table(refutations_df.astype({"p_value": "float"}), "refutations.json")

# --- Guardar resumen en Gold (para BI / Genie) ---
(spark.createDataFrame(summary).write
  .mode("overwrite")
  .option("overwriteSchema", True)
  .saveAsTable(f"{CATALOG}.gold.causal_ate_summary"))

spark.sql(f"""
  COMMENT ON TABLE {CATALOG}.gold.causal_ate_summary
  IS 'Comparación de estimadores del efecto promedio (ATE) de la campaña de cupones vs. el efecto real simulado. Muestra el sesgo de la comparación ingenua.'
""")

print(f"\n✅ Resumen guardado: {CATALOG}.gold.causal_ate_summary")
