-- ============================================
-- causal_ml/00_setup.sql
-- Verificar prerequisitos para la demo de ML Causal
-- ============================================
-- ⚠️ PREREQUISITO: Haber ejecutado la demo principal (carpeta raíz)
--    hasta el pipeline Medallion, para que exista gold.mv_customer_metrics.

-- 👇 CAMBIAR AQUÍ: poner el nombre de tu catálogo
USE CATALOG mlops_demo_catalog;

-- Los schemas ya existen si corriste la demo principal (no hace daño repetirlo)
CREATE SCHEMA IF NOT EXISTS silver
  COMMENT 'Capa Silver: datos limpios, validados y enriquecidos';

CREATE SCHEMA IF NOT EXISTS gold
  COMMENT 'Capa Gold: métricas de negocio listas para BI y ML';

-- Verificar que la tabla de covariables (features) existe y tiene datos
SELECT
  current_catalog()            AS catalogo,
  COUNT(*)                     AS clientes_en_gold,
  ROUND(AVG(total_spend), 2)   AS gasto_promedio,
  ROUND(AVG(avg_transaction_value), 2) AS ticket_promedio,
  'Prerequisitos OK ✅'        AS status
FROM gold.mv_customer_metrics;
