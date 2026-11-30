# ============================================
# causal_ml/06_batch_uplift.py
# Calcular el uplift (CATE) de todos los clientes reales y definir
# la política de targeting. Guarda resultados en Gold para Genie.
# ============================================
# ⚠️ REQUERIDO: descomentar si es una sesión nueva
# %pip install econml
# dbutils.library.restartPython()

# 👇 CAMBIAR AQUÍ: poner el nombre de tu catálogo
CATALOG = "mlops_demo_catalog"

# 👇 Supuesto de negocio: costo de enviar un cupón (descuento + envío) en USD
COST_PER_CONTACT = 5.0

import mlflow
import pandas as pd

mlflow.set_registry_uri("databricks-uc")

FEATURES = [
    "total_transactions", "total_spend", "avg_transaction_value",
    "max_transaction_value", "total_items_purchased",
    "customer_lifetime_days", "distinct_purchase_days",
    "distinct_products", "distinct_franchises",
    "distinct_payment_methods", "avg_quantity_per_transaction",
    "avg_purchase_hour"
]

# --- Cargar el modelo champion ---
model_name = f"{CATALOG}.gold.bakehouse_campaign_uplift_model"
model = mlflow.pyfunc.load_model(f"models:/{model_name}@champion")
print(f"✅ Modelo cargado: {model_name} (alias: champion)")

# --- Cargar clientes reales desde Gold ---
df = spark.table(f"{CATALOG}.gold.mv_customer_metrics").toPandas()
df[FEATURES] = df[FEATURES].astype(float).fillna(0)

# --- Estimar el efecto causal del cupón por cliente ---
df["estimated_uplift"] = model.predict(df[FEATURES])["cate"].round(2).values
df["expected_net_value"] = (df["estimated_uplift"] - COST_PER_CONTACT).round(2)

# Segmentos clásicos de uplift modeling
def segment(u):
    if u > COST_PER_CONTACT:
        return "Persuadible"       # el cupón cambia su comportamiento y es rentable
    if u > 0:
        return "Bajo Impacto"      # responde, pero no alcanza a pagar el costo
    return "No Molestar"           # efecto nulo o negativo (sleeping dogs)

df["uplift_segment"] = df["estimated_uplift"].apply(segment)
df["recommended_action"] = df["uplift_segment"].map(
    lambda s: "Enviar cupón" if s == "Persuadible" else "No enviar")
df["uplift_rank"] = df["estimated_uplift"].rank(ascending=False, method="first").astype(int)

# --- Guardar en Gold ---
output_cols = [
    "customerID", "customer_name", "gender",
    "customer_city", "customer_country", "customer_continent",
    "total_transactions", "total_spend", "avg_transaction_value",
    "distinct_products", "distinct_franchises", "customer_lifetime_days",
    "is_high_value_customer",
    "estimated_uplift", "expected_net_value", "uplift_segment",
    "recommended_action", "uplift_rank"
]

table = f"{CATALOG}.gold.customer_uplift"
(spark.createDataFrame(df[output_cols]).write
  .mode("overwrite")
  .option("overwriteSchema", True)
  .saveAsTable(table))

spark.sql(f"""
  COMMENT ON TABLE {table}
  IS 'Efecto causal estimado (uplift) de la campaña de cupones por cliente, segmento de uplift y acción recomendada. Generado por el modelo causal champion.'
""")
spark.sql(f"ALTER TABLE {table} ALTER COLUMN estimated_uplift COMMENT 'Gasto adicional esperado en 30 días SI el cliente recibe el cupón (CATE, USD)'")
spark.sql(f"ALTER TABLE {table} ALTER COLUMN expected_net_value COMMENT 'estimated_uplift menos el costo del cupón ({COST_PER_CONTACT} USD)'")
spark.sql(f"ALTER TABLE {table} ALTER COLUMN uplift_segment COMMENT 'Persuadible (uplift > costo), Bajo Impacto (0 < uplift <= costo), No Molestar (uplift <= 0)'")
spark.sql(f"ALTER TABLE {table} ALTER COLUMN recommended_action COMMENT 'Enviar cupón solo a Persuadibles'")

# --- Resumen de la política ---
targeted = df[df.recommended_action == "Enviar cupón"]
print(f"\n✅ Tabla guardada: {table}")
print(f"   Total clientes: {len(df)}")
print(f"\n📊 Distribución de segmentos:")
print(df["uplift_segment"].value_counts().to_string())
print(f"\n💰 Política 'enviar solo a Persuadibles':")
print(f"   Clientes a contactar:          {len(targeted)} de {len(df)}")
print(f"   Valor neto esperado (política): {targeted.expected_net_value.sum():,.2f} USD")
print(f"   Valor neto si se envía a todos: {df.expected_net_value.sum():,.2f} USD")

# Comparación con el modelo predictivo: ¿los clientes de alto valor son los persuadibles?
print("\n🔍 Alto valor (modelo predictivo) vs segmento de uplift (modelo causal):")
print(pd.crosstab(df["is_high_value_customer"], df["uplift_segment"]).to_string())
