# ============================================
# 04_register_and_serve.py
# Registrar mejor modelo en Unity Catalog y crear Serving Endpoint
# ============================================

# 👇 CAMBIAR AQUÍ: poner el nombre de tu catálogo
CATALOG = "<MI_CATALOGO>"

import mlflow
from mlflow import MlflowClient
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput
import time

client = MlflowClient()

# --- Obtener mejor run ---
user = spark.sql("SELECT current_user()").collect()[0][0]
experiment = mlflow.get_experiment_by_name(f"/Users/{user}/demo-bakehouse-medallion-ml")
best_run = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.f1_score DESC"],
    max_results=1
).iloc[0]

print(f"Mejor run: {best_run['params.model_type']} (F1={best_run['metrics.f1_score']:.4f})")

# --- Registrar en Unity Catalog ---
model_name = f"{CATALOG}.gold.bakehouse_high_value_predictor"
registered_model = mlflow.register_model(
    model_uri=f"runs:/{best_run.run_id}/model",
    name=model_name
)
print(f"✅ Modelo registrado: {model_name} v{registered_model.version}")

client.set_registered_model_alias(
    name=model_name, alias="champion", version=registered_model.version
)

# --- Crear Serving Endpoint ---
w = WorkspaceClient()
endpoint_name = "bakehouse-high-value-predictor"

print(f"\nCreando endpoint '{endpoint_name}'...")
try:
    w.serving_endpoints.create(
        name=endpoint_name,
        config=EndpointCoreConfigInput(
            served_entities=[ServedEntityInput(
                entity_name=model_name,
                entity_version=registered_model.version,
                scale_to_zero_enabled=True,
                workload_size="Small"
            )]
        )
    )
except Exception as e:
    if "already exists" in str(e):
        print("Endpoint ya existe, actualizando...")
        w.serving_endpoints.update_config(
            name=endpoint_name,
            served_entities=[ServedEntityInput(
                entity_name=model_name,
                entity_version=registered_model.version,
                scale_to_zero_enabled=True,
                workload_size="Small"
            )]
        )
    else:
        raise e

# Esperar
for i in range(30):
    state = str(w.serving_endpoints.get(name=endpoint_name).state.ready)
    print(f"  Estado: {state} ({(i+1)*20}s)")
    if state == "READY":
        print(f"\n🚀 Endpoint LISTO!")
        break
    time.sleep(20)
