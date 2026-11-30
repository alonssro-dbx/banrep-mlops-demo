# ============================================
# 04_register_and_serve.py
# Registrar mejor modelo en Unity Catalog y crear Serving Endpoint
# ============================================

# 👇 CAMBIAR AQUÍ: poner el nombre de tu catálogo
CATALOG = "mlops_demo_catalog"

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

# --- Crear Serving Endpoint via REST API ---
import requests, json, time

token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
host = spark.conf.get("spark.databricks.workspaceUrl")
endpoint_name = "bakehouse-high-value-predictor"

payload = {
    "name": endpoint_name,
    "config": {
        "served_entities": [{
            "entity_name": model_name,
            "entity_version": str(registered_model.version),
            "scale_to_zero_enabled": True,
            "workload_size": "Small"
        }]
    }
}

print(f"Creando endpoint '{endpoint_name}'...")
resp = requests.post(
    f"https://{host}/api/2.0/serving-endpoints",
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    json=payload
)

if resp.status_code == 200:
    print("✅ Endpoint creado!")
elif "already exists" in resp.text:
    print("Endpoint ya existe, actualizando...")
    resp = requests.put(
        f"https://{host}/api/2.0/serving-endpoints/{endpoint_name}/config",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        json={"served_entities": payload["config"]["served_entities"]}
    )
else:
    print(f"Error: {resp.status_code} - {resp.text}")

# Esperar
print("\nEsperando que esté READY...")
for i in range(30):
    r = requests.get(
        f"https://{host}/api/2.0/serving-endpoints/{endpoint_name}",
        headers={"Authorization": f"Bearer {token}"}
    )
    state = r.json().get("state", {}).get("ready", "UNKNOWN")
    print(f"  Estado: {state} ({(i+1)*20}s)")
    if state == "READY":
        print(f"\n🚀 Endpoint LISTO!")
        break
    time.sleep(20)