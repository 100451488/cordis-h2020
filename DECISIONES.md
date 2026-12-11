# Decisiones del proyecto

## 24 de noviembre de 2026

- Se utiliza la regla first_valid_level2: recorrer los códigos
  en orden hasta encontrar uno que permita obtener nivel 2.
- Se calcula first_code_only como comparación para la auditoría,
  no como regla principal.
- Se conservan las columnas originales y se añaden etiquetas
  derivadas sin sobrescribirlas.
- Los códigos desconocidos y demasiado generales se registran.
- Los resultados sintéticos no se presentan como resultados H2020.
- La partición y los modelos quedan pendientes de fases posteriores.

## Lectura de la tabla preparada

La lectura JSON produjo projectID con tipo int64, mientras la lectura
del Excel lo representó como object. Para comparar se usaron índices
auxiliares de texto sin modificar las columnas originales guardadas.
Se debe mantener la alineación por ID y comprobarla al reconstruir
cualquier matriz. Los dos resúmenes cortos se conservan pendientes
de revisión; no se eliminan automáticamente.

## Comparación de fechas originales y preparadas

La lectura de Excel y JSON produjo unidades internas diferentes para
las fechas. Se compararon en datetime64[ns] sin modificar los archivos.
Los valores coincidieron en todos los proyectos preparados. Si cambia
el formato de guardado, repetir la comprobación de las 19 columnas.


## Semilla y partición común

Se utiliza la semilla 42 porque la guía la propone como valor inicial.
No tiene una propiedad estadística especial y no se eligió según el
rendimiento de modelos. Su función es hacer repetibles las decisiones
aleatorias bajo los mismos datos, código y versiones.

La división inicial es estratificada por nivel 2 y después se reparan
los grupos de resúmenes duplicados con un criterio determinista de
desviación de soportes y tamaños. Cambiar la semilla, la normalización
de grupos, la regla de etiquetas o el método invalida las particiones
y los experimentos que dependan de ellas.

## 30 de noviembre de 2026 — selección y comparación en validación

- La referencia T06 de Sandra usa un hilo en el ajuste de regresión logística, tol=1e-6 y max_iter=5000. El criterio de selección entre las 12 configuraciones es macro-F1 de validación (PR #6).
- Para el control directo L1, Darío evaluó la misma rejilla con las etiquetas de las seis raíces y seleccionó por macro-F1 L1. La evaluación jerárquica convierte los códigos L2 predichos a raíces y utiliza los mismos IDs y el mismo orden de clases que el control directo.
- Las métricas conservan la procedencia de las predicciones. La comparación local de Darío y la futura comparación con el CSV de Sandra se registran por separado. El test se reserva hasta cerrar las selecciones L1, L2 y extensión.

## 8 de diciembre de 2026 — propuesta de selección para la evaluación final

Darío propone que el equipo cierre las siguientes configuraciones por macro-F1
sobre los mismos 4.799 proyectos de validación. La aprobación conjunta y el
registro de los artefactos que se usarán en test quedan pendientes.

| Tarea | Configuración candidata | Macro-F1 en validación |
| --- | --- | ---: |
| Básica, L2 (39 clases) | Fine-tuning completo de DistilBERT, configuración 2, checkpoint de época 4 | 0,474529 |
| Control directo, L1 (6 raíces) | La misma configuración de fine-tuning, entrenada con seis salidas, checkpoint propio de época 4 | 0,667260 |
| Comparador directo L1 | TF-IDF + regresión logística, unigramas y bigramas, C=10 y pesos balanceados | 0,633344 |
| Extensión L2, referencia de texto | TF-IDF de unigramas y bigramas + regresión logística, C=10 y pesos balanceados | 0,398568 |
| Extensión L2, texto con metadatos | La misma representación de texto más las variables de metadatos, C=10 y pesos balanceados | 0,389289 |
| Extensión L2, solo metadatos | Regresión logística, C=100 y pesos uniformes | 0,063467 |

En ambas ejecuciones de fine-tuning se utilizaron `distilbert/distilbert-base-uncased`,
longitud máxima 512, tasa de aprendizaje 3e-5, exponente de ponderación de clases
0,5, weight decay 0,01, lote de 16, cuatro épocas, FP16 y semilla 42. En L1 se
fijaron los hiperparámetros de L2 y se seleccionó la época por macro-F1 de
validación. El manifiesto de L1 identifica la revisión del modelo
`12040accade4e8a0f71eabdb258fecc2e7e948be`. El manifiesto original de L2 la
registra como `unknown`. Héctor comunicó en la PR #25 una recarga del checkpoint
L2 con 4.799 predicciones de validación idénticas. [Ejecución L2](results/runs/finetuning_run.json) · [Evidencia L1 y recarga](https://github.com/100451488/cordis-h2020/pull/25) · [Configuraciones de la extensión](results/runs/extension_run.json)

Para cerrar la decisión, el equipo debe identificar los checkpoints concretos de
ambos niveles, las configuraciones de los comparadores y la versión de código que
generará las predicciones. Se propone conservar el entrenamiento original y
evaluar los modelos fijados una sola vez sobre los 4.795 proyectos de test. Proponemos tres diferencias de macro-F1 para el informe:

- Fine-tuning menos TF-IDF sobre las 39 categorías L2, usando la referencia de texto de la extensión.
- Fine-tuning menos TF-IDF directo sobre las seis raíces L1.
- Texto con metadatos menos solo texto sobre L2, para estimar la aportación de los metadatos.

En cada comparación se alinearán los mismos proyectos por ID y se calculará un
IC percentil del 95 % con 2.000 remuestreos pareados por grupo de resúmenes y
semilla 42. Para cada modelo se conservarán accuracy, macro-F1, soporte y F1 por
clase. Para el ganador L2 se añadirá la matriz de confusión y el desglose de
errores dentro de una raíz y entre raíces.

## 10 de diciembre de 2026 ? cierre de Word2Vec + MLP (200d) y verificaci?n de checkpoints neuronales

- **Sustituci?n de Word2Vec + MLP 300d por 200d (justificada exclusivamente en validaci?n):** en lugar de la prueba inicial de 300 dimensiones (`sg300_mean`, `val_macro_f1 = 0,349577`, `val_accuracy = 0,456137`, conservada sin sobrescribir en `results/runs/mlp_w2v_run.json`), se selecciona para evaluaci?n final el checkpoint `mlp_w2v200_best.pt` (`w2v_200d_raw`, `TabularMLP` con capas `(256, 128)`, `dropout=0,35`, `weight_power=0,50`, `weight_decay=1e-3`, ?poca `40`, registrado en `results/runs/mlp_w2v200_run.json`), entrenado sobre exactamente los mismos embeddings Word2Vec de 200 dimensiones de `src.word2vec_lr`. En validaci?n (4.799 proyectos) alcanza **macro-F1 = 0,365688** y **accuracy = 0,474682** (+0,0161 sobre 300d y +0,0627 sobre Word2Vec + LR) y reproduce las 4.799 predicciones congeladas de `mlp_w2v200_val.csv`.
- **Artefactos neuronales verificados y scripts de inferencia:** los cinco checkpoints originales (`distilbert_finetuned_best.pt`, `distilbert_finetuned_l1_best.pt`, `mlp_tfidf_official_best.pt`, `mlp_w2v200_best.pt` y `mlp_context_best.pt`) superan la auditor?a de coincidencia exacta **4.799 / 4.799** en `val` mediante `src.infer_finetuning_test` y `src.infer_mlp_test`, que exigen auditor?a previa de validaci?n, `--confirm-frozen` y `--decision-commit` antes de inferir sobre `test`.

## 11 de diciembre de 2026 - Reproduccion local final

- TF-IDF L2: referencia local historica de extension_run.json, macro-F1 0.3985683218.
- Word2Vec L2: accuracy local 0.453428 frente a 0.4545 historico. Tolerancia maxima de reproduccion 0.002 por metrica.
- Contexto congelado: tolerancia de reproduccion 0.002. Macro-F1 local L1 0.582803 y L2 0.300470.
- Se mantienen configuraciones, particiones y manifiestos originales. No se afirma reproduccion exacta de estos modelos.
- Decisiones basadas en validacion, sin consultar metricas de test.
