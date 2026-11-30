# 🧁 Bakehouse Medallion → ML Demo

Demo end-to-end de Medallion Architecture + Machine Learning en Databricks,
usando datos de la cadena de panaderías Bakehouse.

## Arquitectura

Archivos CSV → Bronze (Streaming Tables) → Silver (Materialized View) → Gold (Materialized View) → ML Model → Serving Endpoint

## Requisitos

- Workspace de Databricks con Unity Catalog habilitado
- Acceso al catálogo `samples` (viene por default)
- Permisos para crear schemas, tablas y modelos en un catálogo

## Inicio Rápido

1. Clonar este repo como **Git Folder** en tu workspace de Databricks
2. Abrir `00_setup.sql` y cambiar `<MI_CATALOGO>` por tu catálogo
3. Ejecutar los notebooks en orden: `00` → `01` → `03` → `04` → `05` → `06` → `07`
4. El notebook `02` se usa como source code de un Lakeflow Pipeline (no ejecutar manualmente)

## Notebooks

| Notebook | Tipo | Descripción |
|---|---|---|
| `00_setup.sql` | SQL | Crear schemas bronze/silver/gold y Volume |
| `01_load_sample_data.py` | Python | Exportar datos de samples al Volume |
| `02_pipeline_medallion.sql` | SQL | Definiciones para Lakeflow Pipeline (Bronze→Silver→Gold) |
| `03_train_model.py` | Python | Entrenar 3 modelos con MLflow |
| `04_register_and_serve.py` | Python | Registrar modelo + crear Serving Endpoint |
| `05_test_endpoint.py` | Python | Probar el endpoint con datos de ejemplo |
| `06_batch_predictions.py` | Python | Generar predicciones batch y guardar en Gold |
| `07_create_genie_agent.py` | Python | Crear Genie Agent sobre tablas Gold |

## Pipeline Automatizado (opcional)

Para automatizar el flujo completo:

1. Crear un **Lakeflow Pipeline** con `02_pipeline_medallion.sql` como source
2. Crear un **Job** con 2 tareas:
   - Tarea 1: Pipeline (refresh datos)
   - Tarea 2: Notebook `03` + `04` (reentrenar modelo)
3. Configurar trigger: **File arrival** en el Volume landing_zone

## Extensión: ML Causal

La carpeta [`causal_ml/`](causal_ml/README.md) extiende esta demo para estimar el efecto causal
de una campaña de marketing con DoWhy y EconML, siguiendo la misma estructura de notebooks `00` → `07`.
