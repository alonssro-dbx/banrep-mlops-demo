# ============================================
# causal_ml/07_create_genie_agent.py
# Crear un Genie Agent sobre los resultados causales
# para que marketing pregunte "¿a quién le envío la campaña?"
# ============================================

# 👇 CAMBIAR AQUÍ: poner el nombre de tu catálogo
CATALOG = "mlops_demo_catalog"
# 👇 CAMBIAR AQUÍ: ID de tu SQL Warehouse
WAREHOUSE_ID = "1882ab44144fd00f"

import requests, json

token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
host = spark.conf.get("spark.databricks.workspaceUrl")
user = spark.sql("SELECT current_user()").collect()[0][0]

agent_config = {
    "title": "Bakehouse Campaign Uplift Agent",
    "description": "Agente para decidir a qué clientes enviar la campaña de cupones según su efecto causal estimado (uplift). Responde preguntas sobre segmentos de uplift, valor neto esperado y comparación entre estimadores causales.",
    "parent_path": f"/Workspace/Users/{user}",
    "warehouse_id": WAREHOUSE_ID,
    "serialized_space": json.dumps({
        "version": 2,
        "data_sources": {
            "tables": [
                {
                    "identifier": f"{CATALOG}.gold.causal_ate_summary",
                    "description": ["Comparación de métodos para estimar el efecto promedio (ATE) de la campaña: diferencia ingenua vs. métodos causales, contra el efecto real simulado."]
                },
                {
                    "identifier": f"{CATALOG}.gold.customer_uplift",
                    "description": ["Uplift estimado por cliente: gasto adicional esperado si recibe el cupón, valor neto tras el costo, segmento (Persuadible, Bajo Impacto, No Molestar) y acción recomendada."]
                },
                {
                    "identifier": f"{CATALOG}.gold.mv_customer_metrics",
                    "description": ["Métricas históricas agregadas por cliente: gasto total, frecuencia, productos distintos y franquicias visitadas."]
                }
            ]
        },
        "config": {
            "sample_questions": [
                {"id": "c1a2b3c4d5e6000000000000000000c1", "question": ["¿Cuántos clientes hay en cada segmento de uplift?"]},
                {"id": "c1a2b3c4d5e6000000000000000000c2", "question": ["¿Cuáles son los 10 clientes con mayor uplift estimado?"]},
                {"id": "c1a2b3c4d5e6000000000000000000c3", "question": ["¿Cuál es el valor neto esperado si enviamos el cupón solo a los Persuadibles?"]},
                {"id": "c1a2b3c4d5e6000000000000000000c4", "question": ["¿Qué tan sesgada es la diferencia ingenua frente al efecto real?"]},
                {"id": "c1a2b3c4d5e6000000000000000000c5", "question": ["¿Cuántos clientes de alto valor están en el segmento No Molestar?"]}
            ],
        }
    })
}

print("Creando Genie Agent 'Bakehouse Campaign Uplift Agent'...")
response = requests.post(
    f"https://{host}/api/2.0/genie/spaces",
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    json=agent_config
)

if response.status_code == 200:
    result = response.json()
    space_id = result.get("space_id", result.get("id", ""))
    print(f"\n✅ Genie Agent creado exitosamente!")
    print(f"   ID: {space_id}")
    print(f"   URL: https://{host}/genie/rooms/{space_id}")
    print(f"\n📋 Tablas conectadas:")
    print(f"   • {CATALOG}.gold.causal_ate_summary (comparación de estimadores ATE)")
    print(f"   • {CATALOG}.gold.customer_uplift (uplift y acción por cliente)")
    print(f"   • {CATALOG}.gold.mv_customer_metrics (métricas por cliente)")
else:
    print(f"❌ Error: {response.status_code}")
    print(response.text)
