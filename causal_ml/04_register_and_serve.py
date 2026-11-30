# ============================================
# causal_ml/04_register_and_serve.py
# Registrar el mejor modelo causal en Unity Catalog y crear Serving Endpoint
# ============================================

# 👇 CAMBIAR AQUÍ: poner el nombre de tu catálogo
CATALOG = "mlops_demo_catalog"

import mlflow
from mlflow import MlflowClient
import requests, time

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()

# --- Obtener mejor run (por R-Score, la métrica que NO depende de la verdad) ---
user = spark.sql("SELECT current_user()").collect()[0][0]
experiment = mlflow.get_experiment_by_name(f"/Users/{user}/demo-bakehouse-causal-ml")
best_run = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="tags.stage = 'cate_model'",
    order_by=["metrics.r_score DESC"],
    max_results=1
).iloc[0]

print(f"Mejor run: {best_run['params.model_type']} "
      f"(R-Score={best_run['metrics.r_score']:.4f}, PEHE={best_run['metrics.pehe']:.2f})")

# --- Registrar en Unity Catalog ---
model_name = f"{CATALOG}.gold.bakehouse_campaign_uplift_model"
registered_model = mlflow.register_model(
    model_uri=f"runs:/{best_run.run_id}/model",
    name=model_name
)
print(f"✅ Modelo registrado: {model_name} v{registered_model.version}")

client.set_registered_model_alias(
    name=model_name, alias="champion", version=registered_model.version
)

# --- Crear Serving Endpoint via REST API ---
token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
host = spark.conf.get("spark.databricks.workspaceUrl")
endpoint_name = "bakehouse-campaign-uplift"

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

# Esperar (el primer build tarda más: instala econml en el contenedor)
print("\nEsperando que esté READY...")
for i in range(45):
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
