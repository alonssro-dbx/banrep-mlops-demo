# ============================================
# 07_create_genie_agent.py
# Crear un Genie Agent sobre las tablas Gold
# para que usuarios de negocio consulten en lenguaje natural
# ============================================

# 👇 CAMBIAR AQUÍ: poner el nombre de tu catálogo
CATALOG = "<MI_CATALOGO>"

import requests, json

token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
host = spark.conf.get("spark.databricks.workspaceUrl")
user = spark.sql("SELECT current_user()").collect()[0][0]

# --- Definir el Genie Agent ---
agent_config = {
    "title": "Bakehouse Analytics Agent",
    "description": "Agente de análisis para la cadena de panaderías Bakehouse. Responde preguntas sobre clientes, ventas por franquicia, predicciones del modelo ML y segmentación de clientes.",
    "parent_path": f"/Workspace/Users/{user}",
    "serialized_space": json.dumps({
        "version": 2,
        "data_sources": {
            "tables": [
                {
                    "identifier": f"{CATALOG}.gold.customer_predictions",
                    "description": "Predicciones del modelo ML con segmentación de clientes. Incluye métricas de compra, probabilidad de alto valor y segmento asignado (Premium, Alto Potencial, Estándar, En Riesgo)."
                },
                {
                    "identifier": f"{CATALOG}.gold.mv_customer_metrics",
                    "description": "Métricas agregadas por cliente: gasto total, frecuencia de compra, productos distintos, franquicias visitadas y clasificación de alto valor."
                },
                {
                    "identifier": f"{CATALOG}.gold.mv_franchise_performance",
                    "description": "Performance por franquicia: ingresos totales, clientes únicos, transacciones y productos vendidos."
                },
                {
                    "identifier": f"{CATALOG}.silver.mv_transactions_enriched",
                    "description": "Detalle de cada transacción enriquecida con datos de cliente, franquicia y proveedor. Usar para análisis granular."
                }
            ]
        },
        "config": {
            "sample_questions": [
                {"id": "q1", "question": "¿Cuáles son los 10 clientes con mayor gasto total?"},
                {"id": "q2", "question": "¿Cuántos clientes hay en cada segmento (Premium, Alto Potencial, Estándar, En Riesgo)?"},
                {"id": "q3", "question": "¿Cuál es la franquicia con más ingresos?"},
                {"id": "q4", "question": "¿Qué producto se vende más?"},
                {"id": "q5", "question": "¿Cuántos clientes de alto valor hay por país?"}
            ]
        },
        "instructions": {
            "text_instructions": [
                {
                    "id": "inst1",
                    "content": "Este agente analiza datos de la cadena de panaderías Bakehouse.\n\nTablas principales:\n- customer_predictions: Resultados del modelo ML con segmentación. Usa 'customer_segment' para filtrar por segmento y 'probability_high_value' para ranking.\n- mv_customer_metrics: Métricas detalladas por cliente. 'is_high_value_customer' = 1 significa top 25% por gasto.\n- mv_franchise_performance: Métricas por franquicia/tienda.\n- mv_transactions_enriched: Detalle transaccional.\n\nReglas:\n- Cuando pregunten por 'clientes valiosos' o 'mejores clientes', usar customer_segment = 'Premium' o predicted_high_value = 1.\n- Cuando pregunten por 'clientes en riesgo', usar customer_segment = 'En Riesgo'.\n- Montos están en dólares.\n- Los productos son: Golden Gate Ginger, Austin Almond Biscotti, Outback Oatmeal, Pearly Pies, Tokyo Tidbits, Orchard Oasis."
                }
            ],
            "example_question_sqls": [
                {
                    "id": "ex1",
                    "question": "¿Cuántos clientes hay en cada segmento?",
                    "sql": f"SELECT customer_segment, COUNT(*) AS total_clientes, ROUND(AVG(total_spend), 2) AS gasto_promedio, ROUND(AVG(probability_high_value), 3) AS prob_promedio FROM {CATALOG}.gold.customer_predictions GROUP BY customer_segment ORDER BY prob_promedio DESC"
                },
                {
                    "id": "ex2",
                    "question": "Top 10 clientes por gasto",
                    "sql": f"SELECT customer_name, customer_segment, total_spend, total_transactions, probability_high_value FROM {CATALOG}.gold.customer_predictions ORDER BY total_spend DESC LIMIT 10"
                },
                {
                    "id": "ex3",
                    "question": "Ingresos por franquicia",
                    "sql": f"SELECT franchise_name, franchise_city, franchise_country, total_revenue, unique_customers, total_transactions FROM {CATALOG}.gold.mv_franchise_performance ORDER BY total_revenue DESC"
                },
                {
                    "id": "ex4",
                    "question": "Ventas por producto",
                    "sql": f"SELECT product, COUNT(*) AS total_ventas, SUM(totalPrice) AS ingresos, AVG(totalPrice) AS ticket_promedio FROM {CATALOG}.silver.mv_transactions_enriched GROUP BY product ORDER BY ingresos DESC"
                },
                {
                    "id": "ex5",
                    "question": "Clientes Premium por país",
                    "sql": f"SELECT customer_country, COUNT(*) AS clientes_premium, ROUND(SUM(total_spend), 2) AS gasto_total FROM {CATALOG}.gold.customer_predictions WHERE customer_segment = 'Premium' GROUP BY customer_country ORDER BY clientes_premium DESC"
                }
            ]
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
