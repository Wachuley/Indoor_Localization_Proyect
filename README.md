Este es el repositorio para mi proyecto sobre la localización de un dispositivo a partir de sensores inerciales, campo magnético y orientación para mi clase de Aprendizaje Automático

Proyecto por Alexis Raúl Reyes Castillo

## INSTRUCCIONES:
## INSTALACIÓN:

    python -m pip install -r requirements.txt
    además instalar bibliotecas
    python -m pip install pandas numpy scikit-learn matplotlib joblib odfpy openpyxl

## REPRODUCCIÓN (desde esta carpeta, en este orden)

1. Preparación (opcional: `datos_entrenamiento.csv` ya viene incluido). Requiere los archivos
   originales de UCI (https://doi.org/10.24432/C5DW43), que NO están incluidos en este repositorio.

       python preparar_datos.py --sens measure1_smartphone_sens.csv --ts measure1_timestamp_id.csv \
           --map PointsMapping.ods --wifi measure1_smartphone_wifi.csv --out salida

2. Experimento original (holdout de 4 sesiones), escribe en `resultados/`:

       python entrenar_modelos.py
       python generar_evidencias.py

3. Experimentos adicionales (unos 35-40 min con 2 núcleos), escribe en `resultados_experimentos/`:

       python experimentos_adicionales.py

4. Diagnósticos (semillas, importancia por visita, entrenamiento vs. validación):

       python diagnosticos_complementarios.py

## ARCHIVOS DE SALIDA (`resultados_experimentos/`)

- comparacion_modelos_cv.csv: Modelos y variantes de variables (F0, F1, F2) 
- metricas_por_fold.csv, composicion_folds.csv: Detalle de cada fold
- hiperparametros_por_fold.csv, extra_trees_config_final.csv: Configuraciones elegidas 
- predicciones_oof.csv: Predicciones fuera de fold; sesión y place_id solo como diagnóstico 
- errores_por_sesion.csv, errores_por_ubicacion.csv, percentiles_error.csv, sesgo_y_dispersion.csv: Análisis de errores 
- diagnostico_cv_por_visita.csv, importancia_*.csv, sensibilidad_semilla.csv, entrenamiento_vs_validacion.csv: Diagnósticos 
- figuras/: Gráficas incluidas en el reporte
