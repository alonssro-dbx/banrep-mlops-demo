# ============================================
# 06_batch_predictions.py
# Ejecutar predicciones batch sobre todos los clientes
# y guardar resultados en Gold para que Genie los consulte
# ============================================

# 👇 CAMBIAR AQUÍ: poner el nombre de tu catálogo
CATALOG = "mlops_demo_catalog"

import mlflow
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# --- Cargar el modelo champion ---
model_name = f"{CATALOG}.gold.bakehouse_high_value_predictor"
model = mlflow.sklearn.load_model(f"models:/{model_name}@champion")
print(f"✅ Modelo cargado: {model_name} (alias: champion)")

# --- Cargar datos de Gold ---
df = spark.table(f"{CATALOG}.gold.mv_customer_metrics").toPandas()

# --- Preparar features (mismo encoding que en entrenamiento) ---
le_gender = LabelEncoder()
df["gender_encoded"] = le_gender.fit_transform(df["gender"].fillna("unknown"))
le_continent = LabelEncoder()
df["continent_encoded"] = le_continent.fit_transform(df["customer_continent"].fillna("unknown"))

feature_cols = [
    "total_transactions", "total_spend", "avg_transaction_value",
    "max_transaction_value", "total_items_purchased",
    "customer_lifetime_days", "distinct_purchase_days",
    "distinct_products", "distinct_franchises",
    "distinct_payment_methods", "avg_quantity_per_transaction",
    "avg_purchase_hour", "gender_encoded", "continent_encoded"
]

X = df[feature_cols].fillna(0)

# --- Generar predicciones y probabilidades ---
df["predicted_high_value"] = model.predict(X)
df["probability_high_value"] = model.predict_proba(X)[:, 1].round(4)

# Clasificar en segmentos legibles
df["customer_segment"] = df["probability_high_value"].apply(
    lambda p: "Premium" if p >= 0.75
    else "Alto Potencial" if p >= 0.50
    else "Estándar" if p >= 0.25
    else "En Riesgo"
)

# --- Guardar tabla de predicciones en Gold ---
# Seleccionar columnas relevantes para el negocio (sin features técnicas)
output_cols = [
    "customerID", "customer_name", "gender",
    "customer_city", "customer_country", "customer_continent",
    "total_transactions", "total_spend", "avg_transaction_value",
    "total_items_purchased", "customer_lifetime_days",
    "distinct_products", "distinct_franchises",
    "first_purchase_date", "last_purchase_date",
    "predicted_high_value", "probability_high_value", "customer_segment"
]

predictions_df = spark.createDataFrame(df[output_cols])

(predictions_df.write
  .mode("overwrite")
  .option("overwriteSchema", True)
  .saveAsTable(f"{CATALOG}.gold.customer_predictions"))

# Agregar comentarios a la tabla y columnas clave
spark.sql(f"""
  COMMENT ON TABLE {CATALOG}.gold.customer_predictions
  IS 'Predicciones del modelo ML sobre valor de clientes. Incluye segmentación y probabilidad. Actualizado por el pipeline de ML.'
""")

spark.sql(f"""
  ALTER TABLE {CATALOG}.gold.customer_predictions
  ALTER COLUMN predicted_high_value COMMENT '1 = cliente de alto valor (top 25%% por gasto), 0 = cliente estándar'
""")

spark.sql(f"""
  ALTER TABLE {CATALOG}.gold.customer_predictions
  ALTER COLUMN probability_high_value COMMENT 'Probabilidad (0 a 1) de que el cliente sea de alto valor'
""")

spark.sql(f"""
  ALTER TABLE {CATALOG}.gold.customer_predictions
  ALTER COLUMN customer_segment COMMENT 'Segmento: Premium (>=0.75), Alto Potencial (>=0.50), Estándar (>=0.25), En Riesgo (<0.25)'
""")

# --- Resumen ---
print(f"\n✅ Tabla guardada: {CATALOG}.gold.customer_predictions")
print(f"   Total clientes: {len(df)}")
print(f"\n📊 Distribución de segmentos:")
print(df["customer_segment"].value_counts().to_string())
