# ============================================
# 01_load_sample_data.py
# Exportar datos de samples.bakehouse al Volume como CSVs
# Simula la llegada de archivos desde una fuente externa
# ============================================

# 👇 CAMBIAR AQUÍ: poner el nombre de tu catálogo
CATALOG = "mlops_demo_catalog"

landing_path = f"/Volumes/{CATALOG}/bronze/landing_zone"

# --- Exportar cada tabla como CSV ---
tables = {
    "transactions": "samples.bakehouse.sales_transactions",
    "customers": "samples.bakehouse.sales_customers",
    "franchises": "samples.bakehouse.sales_franchises",
    "suppliers": "samples.bakehouse.sales_suppliers",
}

for folder, source_table in tables.items():
    print(f"Exportando {source_table} → {landing_path}/{folder}/")
    (spark.table(source_table)
      .write.mode("overwrite")
      .option("header", True)
      .csv(f"{landing_path}/{folder}/"))

print(f"\n✅ Datos exportados al Volume: {landing_path}")
print("   Listos para ser procesados por el pipeline")

