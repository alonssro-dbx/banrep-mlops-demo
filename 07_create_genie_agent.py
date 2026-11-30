# ============================================
# 07_create_genie_agent.py
# Crear un Genie Agent sobre las tablas Gold
# para que usuarios de negocio consulten en lenguaje natural
# ============================================

# 👇 CAMBIAR AQUÍ: poner el nombre de tu catálogo
CATALOG = "mlops_demo_catalog"

import requests, json

token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
host = spark.conf.get("spark.databricks.workspaceUrl")
user = spark.sql("SELECT current_user()").collect()[0][0]

# --- Definir el Genie Agent ---
agent_config = {
    "title": "Bakehouse Analytics Agent",
    "description": "Agente de análisis para la cadena de panaderías Bakehouse. Responde preguntas sobre clientes, ventas por franquicia, predicciones del modelo ML y segmentación de clientes.",
    "parent_path": f"/Workspace/Users/{user}",
    "warehouse_id": "1882ab44144fd00f",
    "serialized_space": json.dumps({
        "version": 2,
        "data_sources": {
            "tables": [
                {
                    "identifier": f"{CATALOG}.gold.customer_predictions",
                    "description": ["Predicciones del modelo ML con segmentación de clientes. Incluye métricas de compra, probabilidad de alto valor y segmento asignado (Premium, Alto Potencial, Estándar, En Riesgo)."]
                },
                {
                    "identifier": f"{CATALOG}.gold.mv_customer_metrics",
                    "description": ["Métricas agregadas por cliente: gasto total, frecuencia de compra, productos distintos, franquicias visitadas y clasificación de alto valor."]
                },
                {
                    "identifier": f"{CATALOG}.gold.mv_franchise_performance",
                    "description": ["Performance por franquicia: ingresos totales, clientes únicos, transacciones y productos vendidos."]
                },
                {
                    "identifier": f"{CATALOG}.silver.mv_transactions_enriched",
                    "description": ["Detalle de cada transacción enriquecida con datos de cliente, franquicia y proveedor. Usar para análisis granular."]
                }
            ]
        },
        "config": {
            "sample_questions": [
                {"id": "a1b2c3d4e5f6000000000000000000a1", "question": ["¿Cuáles son los 10 clientes con mayor gasto total?"]},
                {"id": "a1b2c3d4e5f6000000000000000000a2", "question": ["¿Cuántos clientes hay en cada segmento?"]},
                {"id": "a1b2c3d4e5f6000000000000000000a3", "question": ["¿Cuál es la franquicia con más ingresos?"]},
                {"id": "a1b2c3d4e5f6000000000000000000a4", "question": ["¿Qué producto se vende más?"]},
                {"id": "a1b2c3d4e5f6000000000000000000a5", "question": ["¿Cuántos clientes de alto valor hay por país?"]}
            ],
        }
    })
}

# --- Crear el Genie Agent via API ---
print("Creando Genie Agent 'Bakehouse Analytics Agent'...")

response = requests.post(
    f"https://{host}/api/2.0/genie/spaces",
    headers={
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    },
    json=agent_config
)

if response.status_code == 200:
    result = response.json()
    space_id = result.get("space_id", result.get("id", ""))
    print(f"\n✅ Genie Agent creado exitosamente!")
    print(f"   Nombre: Bakehouse Analytics Agent")
    print(f"   ID: {space_id}")
    print(f"   URL: https://{host}/genie/rooms/{space_id}")
    print(f"\n📋 Tablas conectadas:")
    print(f"   • {CATALOG}.gold.customer_predictions (predicciones ML)")
    print(f"   • {CATALOG}.gold.mv_customer_metrics (métricas por cliente)")
    print(f"   • {CATALOG}.gold.mv_franchise_performance (performance franquicias)")
    print(f"   • {CATALOG}.silver.mv_transactions_enriched (detalle transaccional)")
    print(f"\n💬 Preguntas de ejemplo para probar:")
    print(f"   • ¿Cuántos clientes hay en cada segmento?")
    print(f"   • ¿Cuáles son los 10 clientes con mayor gasto?")
    print(f"   • ¿Cuál es la franquicia con más ingresos?")
    print(f"   • ¿Qué producto se vende más?")
    print(f"   • ¿Cuántos clientes Premium hay por país?")
else:
    print(f"❌ Error: {response.status_code}")
    print(response.text)