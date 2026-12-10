# Evaluación final completa — contrato de integración

**Antes de test:** terminar #27, congelar las configuraciones y checkpoints, comprobar val y aprobar colectivamente la apertura de test. Los tests sintéticos no son resultados H2020.

## 1. Predicciones requeridas

Todos los CSV son privados, se guardan bajo `results/predictions/` (ignorado por Git) y contienen exactamente 4.795 IDs únicos de la partición común. Columnas: `projectID,pred_label_code_l1` o `projectID,pred_label_code_l2`, según nivel. Códigos como texto, no índices de red.

| Archivo | Nivel | Productor propuesto |
|---|---:|---|
| baseline_l1_test.csv | 1 | Darío / clásicos |
| baseline_l2_test.csv | 2 | Darío / clásicos |
| tfidf_lr_l1_test.csv | 1 | Darío / clásicos (único productor) |
| tfidf_lr_l2_test.csv | 2 | Darío / clásicos |
| w2v_lr_l1_test.csv | 1 | Darío / clásicos |
| w2v_lr_l2_test.csv | 2 | Darío / clásicos |
| context_lr_l1_test.csv | 1 | Luis |
| context_lr_l2_test.csv | 2 | Luis |
| extension_text_l2_test.csv | 2 | Luis / infer_linear_test |
| extension_metadata_l2_test.csv | 2 | Luis / infer_linear_test |
| extension_combined_l2_test.csv | 2 | Luis / infer_linear_test |
| mlp_tfidf_l2_test.csv | 2 | Héctor |
| mlp_w2v_l2_test.csv | 2 | Héctor |
| mlp_context_l2_test.csv | 2 | Héctor |
| finetuning_l1_test.csv | 1 | Héctor |
| finetuning_l2_test.csv | 2 | Héctor |

TF-IDF L2 original y referencia de texto de la extensión se mantienen separados. TF-IDF L1 es un único CSV: no volver a producirlo con el script de extensión.

## 2. Antes de abrir test

Desde la raíz, en el entorno oficial:

```bash
python -m pytest tests/test_inference_pipeline.py tests/test_classical_inference.py -v
python -m src.check_split_identity --expected ead4a3403dd956317f73ea7031b5341cd8b91f8d58b0a7b54d736ef6f98f7460
```

Auditar val de cada modelo contra su referencia histórica (sin sobrescribir los originales). Para clásicos puede usarse `python -m src.infer_classical_test --partition val --output-dir results/predictions/audit_final`. No usar los parámetros de test ni excepciones de auditoría de scripts anteriores antes del acuerdo.

## 3. Procedencia privada

Cada productor entrega el CSV y el commit completo de su implementación de inferencia, su SHA256, y en redes neuronales también el SHA256 del checkpoint usado. Registrar el hash de la referencia de validación cuando exista. No incluir rutas privadas, IDs, textos ni checkpoints en el informe. Para calcular el hash de un archivo:

```bash
python -c "from src.run_final_test_evaluation import sha256_file; import sys; print(sha256_file(sys.argv[1]))" RUTA_ARCHIVO
git rev-parse HEAD
```

Crear `results/predictions/final_provenance.json` con las 16 claves (nombre de archivo sin _test.csv). Ejemplo de estructura, con marcadores que deben sustituirse por valores reales:

```json
{
  "baseline_l1": {
    "inference_commit": "SHA_REAL_DE_40_CARACTERES",
    "prediction_sha256": "SHA256_REAL_DEL_CSV"
  },
  "finetuning_l2": {
    "inference_commit": "SHA_REAL_DE_40_CARACTERES",
    "prediction_sha256": "SHA256_REAL_DEL_CSV",
    "checkpoint_sha256": "SHA256_REAL_DEL_CHECKPOINT",
    "validation_reference_sha256": "SHA256_REAL_DEL_CSV_VAL"
  }
}
```

El ejemplo solo muestra dos de las 16 entradas; no ejecutarlo tal cual. Si una MLP se reconstruye con su configuración congelada, guardar el checkpoint resultante y registrar su procedencia sin atribuirlo al entrenamiento histórico. L2 fine-tuning tiene revisión histórica desconocida: distinguir revisión de inferencia y evidencia de recarga.

## 4. Ejecución final (solo después del acuerdo #27)

Generar primero las 16 predicciones con los productores acordados. Comprobar que el checkout contiene el acuerdo aprobado y no tiene modificaciones en archivos versionados. Sustituir SHA_ACUERDO por el commit completo del acuerdo fusionado.

```bash
python -m src.run_final_test_evaluation --confirm-frozen --decision-commit SHA_ACUERDO --provenance-json results/predictions/final_provenance.json
```

El evaluador no entrena ni selecciona modelos. Comprueba los 16 CSV y sus hashes, la huella común, las 39 clases L2/6 raíces L1, los IDs y la cobertura. No tiene opción de saltarse modelos ni de sobrescribir resultados oficiales. Si falla, corregir únicamente el problema técnico documentado, sin ajustar modelos a partir de test.

## 5. Contrato con notebook 04 / README

| Archivo en results/tables/ | Contenido |
|---|---|
| test_summary.csv | 16 experimentos, accuracy, macro-F1, weighted-F1, balanced accuracy y n_test |
| test_summary_l1.csv | 5 modelos directos L1 |
| test_summary_l2.csv | 11 modelos L2, incluidas las 3 modalidades de extensión |
| test_extension_comparison.csv | 3 modalidades |
| test_bootstrap_comparisons.csv | Tres diferencias preacordadas, IC95%, 2.000 réplicas, seed 42 |
| <model_key>_test_per_class.csv | Precision, recall, F1 y soporte de cada clase |
| <model_key>_test_confusion.csv | Matriz completa por modelo, filas reales y columnas predichas |
| finetuning_l2_test_errors.csv | Confusiones del modelo elegido en val, intra/entre raíces |
| finetuning_l2_test_alternative_labels.csv | Coincidencia descriptiva con otras anotaciones, total y por clase |
| finetuning_l2_projected_l1_test_per_class.csv / _confusion.csv | Control jerárquico del ganador L2 proyectado a L1 |

El manifiesto `results/runs/test_evaluation_run.json` reúne métricas, hashes, commits, orden de clases y comparaciones. Las figuras las integra Luis en #29 leyendo estas tablas. Las métricas de la proyección L2→L1 están separadas de las cinco configuraciones L1 directas. Las coincidencias alternativas **no** son accuracy oficial; la verdad sigue siendo la primera categoría válida. La clase 41 tiene soporte de un proyecto en test: advertir de la alta incertidumbre. No elegir ganadores ni nuevos hiperparámetros a partir de test.

Solo subir resultados agregados, código y figuras. Mantener los CSV individuales y modelos fuera de Git.

## 6. Comparaciones estadísticas preacordadas

- Fine-tuning L2 menos referencia textual de extensión L2.
- Fine-tuning L1 menos TF-IDF L1 directo.
- Texto + metadatos L2 menos solo texto L2.

IC percentil pareado por grupo de resúmenes (2.000 réplicas, semilla 42), universo de clases fijo. Si el IC incluye cero, no hay evidencia concluyente de diferencia con este procedimiento. No interpretar ausencia de evidencia como equivalencia.
