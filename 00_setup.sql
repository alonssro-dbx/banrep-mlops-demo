-- ============================================
-- 00_setup.sql
-- Crear catálogo (opcional) y schemas para Medallion Architecture
-- ============================================
CREATE CATALOG IF NOT EXISTS mlops_demo_catalog;
-- ⚠️ CONFIGURACIÓN: Cambiar el nombre del catálogo
-- Opción A: Usar el catálogo default de tu workspace
--   Ejecuta: SELECT current_catalog();  para ver cuál es
-- Opción B: Crear uno nuevo (descomentar la línea siguiente)
-- CREATE CATALOG IF NOT EXISTS mi_demo_catalog;

-- 👇 CAMBIAR AQUÍ: poner el nombre de tu catálogo
USE CATALOG <MI_CATALOGO>;

-- Crear los 3 schemas de la Medallion Architecture
CREATE SCHEMA IF NOT EXISTS bronze
  COMMENT 'Capa Bronze: datos crudos sin transformar';

CREATE SCHEMA IF NOT EXISTS silver
  COMMENT 'Capa Silver: datos limpios, validados y enriquecidos';

CREATE SCHEMA IF NOT EXISTS gold
  COMMENT 'Capa Gold: métricas de negocio listas para BI y ML';

-- Crear Volume para landing de archivos
CREATE VOLUME IF NOT EXISTS bronze.landing_zone
  COMMENT 'Zona de aterrizaje para archivos nuevos';

SELECT current_catalog() AS catalogo, 'Setup completo ✅' AS status;
