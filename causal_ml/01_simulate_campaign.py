# ============================================
# causal_ml/01_simulate_campaign.py
# Simular una campaña de marketing (tratamiento) con CONFUSIÓN conocida
# ============================================
# ¿Por qué simular?
#   samples.bakehouse no tiene un tratamiento/intervención real. Para enseñar
#   inferencia causal necesitamos:
#     1. Un tratamiento T   → "recibió cupón de descuento por email" (0/1)
#     2. Un resultado Y     → gasto del cliente en los 30 días siguientes
#     3. Covariables X      → métricas históricas del cliente (tabla Gold)
#   Y, lo más importante, conocer el EFECTO REAL (ground truth) para poder
#   validar qué tan bien lo recuperan los métodos causales.
#
# Sesgo de selección intencional:
#   Marketing envió el cupón preferentemente a clientes frecuentes y de alto
#   gasto, que de todas formas iban a gastar más → la comparación ingenua
#   "tratados vs no tratados" SOBREESTIMA el efecto de la campaña.
#
# Efecto heterogéneo:
#   Clientes ocasionales y con variedad de productos responden mucho al cupón;
#   los clientes muy frecuentes casi no responden o incluso reaccionan mal
#   ("sleeping dogs": se molestan con el spam).
# ============================================

# 👇 CAMBIAR AQUÍ: poner el nombre de tu catálogo
CATALOG = "mlops_demo_catalog"

import numpy as np
import pandas as pd

N_SYNTHETIC = 20_000   # samples.bakehouse tiene ~300 clientes: muy pocos para CATE
SEED = 42
rng = np.random.default_rng(SEED)

FEATURES = [
    "total_transactions", "total_spend", "avg_transaction_value",
    "max_transaction_value", "total_items_purchased",
    "customer_lifetime_days", "distinct_purchase_days",
    "distinct_products", "distinct_franchises",
    "distinct_payment_methods", "avg_quantity_per_transaction",
    "avg_purchase_hour"
]
COUNT_FEATURES = [
    "total_transactions", "total_items_purchased", "customer_lifetime_days",
    "distinct_purchase_days", "distinct_products", "distinct_franchises",
    "distinct_payment_methods"
]

# --- 1. Cargar clientes reales desde Gold ---
base = spark.table(f"{CATALOG}.gold.mv_customer_metrics").toPandas()
base[FEATURES] = base[FEATURES].astype(float).fillna(0)
print(f"Clientes reales en Gold: {len(base)}")

# --- 2. Expandir a una población sintética (bootstrap + ruido) ---
# Remuestreamos clientes reales y les aplicamos un ruido multiplicativo pequeño
# para tener un tamaño de muestra realista conservando las distribuciones.
idx = rng.integers(0, len(base), N_SYNTHETIC)
pop = base.iloc[idx][["customerID"] + FEATURES].reset_index(drop=True)
pop = pop.rename(columns={"customerID": "source_customerID"})
for col in FEATURES:
    pop[col] = pop[col] * rng.lognormal(0, 0.15, N_SYNTHETIC)
for col in COUNT_FEATURES:
    pop[col] = np.maximum(1, np.round(pop[col]))
pop["avg_purchase_hour"] = pop["avg_purchase_hour"].clip(0, 23)
pop.insert(0, "synthetic_id", np.arange(N_SYNTHETIC))

def z(col):
    return (pop[col] - pop[col].mean()) / pop[col].std()

z_freq, z_spend = z("total_transactions"), z("total_spend")
z_prod, z_life = z("distinct_products"), z("customer_lifetime_days")
z_hour = z("avg_purchase_hour")

# --- 3. Asignación del tratamiento (NO aleatoria → confusión) ---
logit = -0.3 + 1.0 * z_freq + 0.6 * z_spend - 0.4 * z_life
propensity = np.clip(1 / (1 + np.exp(-logit)), 0.05, 0.95)
treatment = rng.binomial(1, propensity)

# --- 4. Efecto causal real (heterogéneo) ---
# Visitas adicionales inducidas por el cupón × ticket promedio del cliente
extra_visits = 1.0 - 0.7 * z_freq + 0.4 * z_prod - 0.2 * z_hour
true_effect = extra_visits * pop["avg_transaction_value"]

# --- 5. Resultado potencial y observado ---
y0 = 0.9 * pop["total_spend"] * rng.lognormal(0, 0.2, N_SYNTHETIC)  # gasto sin campaña
outcome = y0 + treatment * true_effect

pop["treatment"] = treatment.astype(int)
pop["outcome_spend_30d"] = outcome.round(2)
pop["true_propensity"] = propensity.round(4)
pop["true_effect"] = true_effect.round(4)

# --- 6. Resumen: ingenuo vs verdad ---
true_ate = pop["true_effect"].mean()
naive = (pop.loc[pop.treatment == 1, "outcome_spend_30d"].mean()
         - pop.loc[pop.treatment == 0, "outcome_spend_30d"].mean())
print(f"Tasa de tratamiento:            {pop.treatment.mean():.1%}")
print(f"ATE real (ground truth):        {true_ate:,.2f}")
print(f"Diferencia ingenua de medias:   {naive:,.2f}   ← sesgada por confusión")
print(f"% clientes con efecto negativo: {(pop.true_effect < 0).mean():.1%}")

# --- 7. Guardar en Silver ---
table = f"{CATALOG}.silver.causal_campaign_experiment"
(spark.createDataFrame(pop).write
  .mode("overwrite")
  .option("overwriteSchema", True)
  .saveAsTable(table))

spark.sql(f"""
  COMMENT ON TABLE {table}
  IS 'Experimento SIMULADO de campaña de cupones (observacional, con confusión). true_effect y true_propensity solo existen porque es simulación: NO usarlos para entrenar.'
""")
spark.sql(f"ALTER TABLE {table} ALTER COLUMN treatment COMMENT '1 = recibió cupón por email, 0 = no recibió'")
spark.sql(f"ALTER TABLE {table} ALTER COLUMN outcome_spend_30d COMMENT 'Gasto del cliente en los 30 días posteriores a la campaña'")
spark.sql(f"ALTER TABLE {table} ALTER COLUMN true_effect COMMENT 'Efecto causal real del cupón para este cliente (solo para evaluación)'")

print(f"\n✅ Tabla guardada: {table}")
