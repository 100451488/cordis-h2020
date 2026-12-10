# Metodología común y evaluación experimental — CORDIS H2020

Aportación de Darío para la integración del informe académico en el README (#29). Redacción preparada con asistencia de ChatGPT a partir del código, auditorías y resultados publicados. Las métricas predictivas incluidas aquí son de **validación**; la evaluación final requiere el acuerdo experimental de #27 y los artefactos auditados. No presentar este documento como evidencia de ejecución de test.

## 1. Objetivo y fuentes

Se plantea una clasificación multiclase supervisada del ámbito científico de los proyectos H2020 a partir de sus resúmenes en inglés. El objetivo principal corresponde a 39 categorías de segundo nivel de EuroSciVoc (L2). Se añade un control directo sobre las seis raíces de primer nivel (L1) y una extensión que estudia la aportación de los metadatos. La tarea oficial se formula como clasificación de etiqueta única, aunque un proyecto puede tener varias categorías científicas anotadas.

Los datos proceden de los dos Excel facilitados por la asignatura: `projects.xlsx` contiene los proyectos y `SciVocCodes.xlsx` la taxonomía. Se utilizan los códigos y caminos de la taxonomía para recuperar las categorías, sus nombres y sus raíces, evitando inferir el nivel a partir de la longitud numérica de un código. Los originales se conservan localmente, sin publicarlos en Git.

## 2. Construcción de etiquetas

La regla principal, `first_valid_level2`, recorre las anotaciones EuroSciVoc de cada proyecto en su orden original. Se normalizan los códigos y se comprueba que existen en la taxonomía y que su camino alcanza al menos el segundo nivel. El primer candidato que satisface ambas condiciones determina la etiqueta L2; su raíz determina L1. Un código demasiado general no se convierte artificialmente en una categoría L2. Si no hay ningún candidato válido, el proyecto queda excluido de la tarea.

Se preservan las 19 columnas originales y se añaden las etiquetas principales, los nombres, el código seleccionado y las listas de categorías válidas únicas L1/L2, en orden original. Se guardan auditorías de códigos ausentes, desconocidos, demasiado generales y exclusiones; los mapas de clases determinan el universo y orden de las salidas. El objetivo se fija antes de entrenar, sin considerar el rendimiento de modelos.

| Comprobación | Resultado |
|---|---:|
| Proyectos originales | 35.378 |
| Filas de la taxonomía | 1.013 |
| Filas taxonómicas sin código | 3 |
| Proyectos con primer candidato válido L2 | 31.982 (90,4008 %) |
| Proyectos válidos examinando solo el primer código | 31.951 (90,3132 %) |
| Recuperados por seguir buscando | 31 |
| Proyectos excluidos por la regla principal | 3.396 |
| Categorías principales L2 / raíces L1 | 39 / 6 |

La diferencia con la cifra aproximada del enunciado se explica por la interpretación de la regla: los 31 proyectos recuperados tienen un primer código demasiado general y al menos un candidato posterior válido. Por tanto, se conserva la regla escrita, y la variante `first_code_only` se utiliza únicamente como auditoría. No se escoge una regla para elevar las métricas.

Evidencia: [auditoría de datos](../results/tables/data_audit.csv), [discrepancia de etiquetas](DISCREPANCIA_ETIQUETAS.md), [src/data.py](../src/data.py), [notebook 01](../notebooks/01_datos.ipynb).

## 3. Auditoría y conservación de datos

La lectura comprueba el esquema esperado y los identificadores de proyecto. Se registran tipos, valores ausentes, distribución de etiquetas y anomalías. No se detectaron IDs duplicados ni resúmenes vacíos. Los dos resúmenes de hasta tres palabras se mantienen para no seleccionar ejemplos según su dificultad. La auditoría inicial registró 21 apariciones adicionales de resúmenes tras eliminar espacios extremos; la partición aplica además una normalización de espacios internos para agrupar duplicados. Esos conteos no equivalen al número de grupos reparados.

| Campo de proyectos | Ausentes sobre 35.378 |
|---|---:|
| euroSciVocCode | 3.326 |
| startDate / endDate | 11 cada uno |
| masterCall | 20.358 |
| publicationID | 18.166 |
| patentID | 34.499 |
| summary / projectID | 0 |

La comparación de la tabla preparada con los Excel originales se realizó por ID: coincidieron los valores de las 19 columnas de los 31.982 proyectos conservados. Se utilizaron claves auxiliares de texto para comparar IDs leídos con tipos distintos, y una unidad común de fechas en copias auxiliares; no se alteraron los campos originales para forzar coincidencias.

La exploración de entrenamiento muestra desbalance importante: L2 tiene 3.464 proyectos de biological sciences (código 49) frente a nueve de other medical sciences (41) en el corpus retenido. En train, la raíz L1 natural sciences reúne 8.768 proyectos (39,16 %) y agricultural sciences 453 (2,02 %). La mediana de longitud de resumen de train es de 276 palabras (media 265,36). La distribución temporal, países coordinadores y términos frecuentes se documentan en las tablas y figuras de train. No se utilizan estadísticas de test para aprender representaciones ni modificar decisiones experimentales.

Evidencia: [tipos y ausentes](../results/tables/column_audit.csv), [soporte por clase](../results/tables/class_support_by_split.csv), [distribución L1 de train](../results/tables/train_class_distribution_l1.csv), [longitud de resumen](../results/tables/train_summary_length_stats.csv), [EDA complementario](../results/runs/exploration_extra_manifest.json), [registro de auditorías](../ESTADO_PROYECTO.md).

## 4. Partición común y prevención de fugas

La división inicial es aproximadamente 70/15/15, estratificada por L2 y con semilla 42. Se ordenan los proyectos por su ID numérico y se emplean dos divisiones estratificadas consecutivas. Para detectar resúmenes duplicados se normalizan sus espacios mediante una separación uniforme y se calcula SHA-256; esta operación no reemplaza los resúmenes originales empleados por los modelos.

Los grupos que quedaron repartidos se reasignan juntos. Se prueban los tres destinos, descartando los que dejarían alguna clase sin soporte; se minimiza la suma de desviaciones cuadráticas normalizadas de tamaños y soportes respecto al objetivo. Los empates se resuelven en orden fijo. Se repararon diez grupos, y se documentaron tres grupos con etiquetas L2 diferentes. Los proyectos se conservan aunque tengan textos iguales; no se deduplican perdiendo etiquetas. La división se fija por IDs, grupos y etiquetas, no por el rendimiento de un modelo.

| Partición | Proyectos | Proporción aproximada |
|---|---:|---:|
| Train | 22.388 | 70,00 % |
| Validación | 4.799 | 15,01 % |
| Test | 4.795 | 14,99 % |
| Total | 31.982 | 100 % |

Se comprueba que cada ID aparece una sola vez, los tres conjuntos son disjuntos, ningún grupo cruza particiones, las etiquetas y textos coinciden con la tabla preparada y las 39 clases L2 aparecen en las tres partes. La clase 41 tiene soportes 6/2/1 y un único grupo en test; por tanto, su F1 individual es especialmente inestable. El soporte agregado de grupos por clase no debe sumarse como si los grupos fueran globalmente distintos, pues un grupo puede contener varias etiquetas.

La huella canónica de la asignación, independiente del orden de filas y de los saltos de línea, es:

```text
ead4a3403dd956317f73ea7031b5341cd8b91f8d58b0a7b54d736ef6f98f7460
```

La semilla 42 permite reproducir las decisiones aleatorias; no tiene una propiedad estadística especial ni garantiza por sí sola identidad de modelos. Se conservan manifiestos, versiones, mapas y huellas de datos, código y artefactos. La carga verifica su procedencia y se detiene ante inconsistencias. Los ID, predicciones individuales y pesos se mantienen fuera del repositorio público.

### Separación de operaciones

| Operación | Train | Validación | Test |
|---|---|---|---|
| Aprender vocabulario, IDF, Word2Vec, escaladores e imputadores | Sí | No | No |
| Entrenar LR, MLP y ajustar pesos de DistilBERT | Sí | No | No |
| Elegir C, pesos de clase, arquitectura, época/checkpoint | — | Sí | No |
| Transformar e inferir con configuración ya fijada | Sí | Sí | Solo tras acuerdo |
| Evaluar rendimiento final fuera de selección | No | No | Sí |

La extracción con un encoder contextual preentrenado y congelado se hace sin actualizar sus parámetros; no se adapta el encoder usando val/test. El fine-tuning actualiza parámetros únicamente con train. La lematización por documento no aprende frecuencias del conjunto reservado. Las transformaciones aprendidas de metadatos se ajustan solo con train. La disponibilidad de metadatos en un escenario real y su momento de recogida deben discutirse como limitación de la extensión. La agrupación por igualdad tras normalizar espacios evita la fuga de duplicados exactos bajo esa regla, pero no garantiza detectar paráfrasis o textos casi idénticos.

Evidencia: [particiones](PARTICIONES.md), [soporte por grupos](../results/tables/group_support_by_split.csv), [implementación](../src/splits.py), [carga verificada](../src/load_splits.py).

## 5. Selección experimental y evaluación

Se comparan TF-IDF, Word2Vec medio y DistilBERT congelado con regresión logística; las tres representaciones con MLP en L2; y DistilBERT con fine-tuning completo. Se usa el baseline mayoritario por nivel como referencia. Las búsquedas y selección de época se realizan exclusivamente en validación. El control L1 compara las tres representaciones con LR, el baseline y el fine-tuning con seis salidas. No se confunde el modelo entrenado directamente en L1 con una proyección de las predicciones L2 a sus raíces.

El criterio de selección es macro-F1: la media aritmética de los F1 por clase en el universo de etiquetas fijado. Cada F1 es la media armónica de precisión y recall (cero si la operación no está definida bajo el protocolo). La accuracy es la fracción de aciertos; weighted-F1 pondera por soporte y balanced accuracy promedia los recalls de las clases presentes. Se informan también precisión, recall, F1, soporte y matrices de confusión, con filas de etiqueta real y columnas de predicción. Macro-F1 evita que el rendimiento de las clases mayoritarias domine el criterio, aunque las clases raras hacen su estimación sensible a pocos ejemplos.

En validación, fine-tuning de DistilBERT alcanza 0,474529 en L2 y 0,667260 en L1, los mayores macro-F1 de las configuraciones registradas para esos objetivos. Las configuraciones propuestas para test se documentan en #27 y se congelan antes de conocer sus resultados. El evaluador ampliado de #33 requiere 16 CSV: cinco modelos directos L1, ocho modelos básicos L2 (incluido baseline) y tres modalidades de extensión L2. El TF-IDF L2 original y la referencia textual de la extensión conservan identidades experimentales separadas. No se elige un modelo nuevo por sus resultados de test ni se vuelve a ajustar hiperparámetros a partir de ellos.

Las cifras de validación son estimaciones utilizadas para seleccionar modelos; por ello pueden ser optimistas. Los resultados finales se obtienen sobre la partición reservada, con la misma definición de etiqueta y evaluador alineado por projectID, y se incorporarán al informe cuando estén disponibles.

Evidencia: [manifiestos](../results/runs/), [evaluador común](../src/evaluation.py), [protocolo final](EVALUACION_FINAL.md), [acuerdo #27](https://github.com/100451488/cordis-h2020/pull/27), [evaluador final #33](https://github.com/100451488/cordis-h2020/pull/33).

## 6. Comparación estadística: bootstrap pareado por grupos

El interés es estimar la incertidumbre de la diferencia de macro-F1 entre dos modelos evaluados sobre los mismos proyectos, no comparar dos intervalos marginales independientes. Se emplea un bootstrap pareado por grupos de resúmenes: en cada réplica se extraen con reemplazo tantos grupos como grupos distintos hay en la partición evaluada. Cada aparición de un grupo cuenta todos sus proyectos; los dos modelos reciben exactamente los mismos pesos de remuestreo. Se conserva el universo de clases incluso si alguna no aparece en una réplica. Se calcula macro-F1(A) menos macro-F1(B) y se toman los percentiles 2,5 y 97,5 de las 2.000 diferencias con semilla 42.

La diferencia observada se calcula sobre la partición completa. El intervalo cuantifica incertidumbre asociada al remuestreo de esos grupos, condicionada a los modelos ajustados y a los datos disponibles. No cuantifica la variabilidad entre semillas de entrenamiento ni corrige comparaciones múltiples. Un intervalo que incluye cero no demuestra equivalencia ni ausencia de efecto; un resultado con soporte muy escaso requiere cautela.

Comparaciones preespecificadas para test, pendientes de consolidar en #27:

1. Fine-tuning L2 menos la referencia textual de la extensión L2.
2. Fine-tuning L1 menos TF-IDF + LR directo L1.
3. Texto más metadatos menos solo texto, ambos L2.

Como evidencia previa, en validación la comparación local de Darío entre TF-IDF L2 proyectado a L1 y TF-IDF directo L1 obtuvo una diferencia de +0,002261 (IC95 %: −0,010441 a +0,015184; 4.793 grupos). La extensión combinada frente a texto obtuvo −0,009279 (IC95 %: −0,026882 a +0,008141). Ambos intervalos incluyen cero. Son comparaciones de validación, no resultados finales ni pruebas de equivalencia.

Evidencia: [bootstrap](../src/bootstrap.py), [registro de comparaciones de validación](../ESTADO_PROYECTO.md), [contrato final](EVALUACION_FINAL.md).

## 7. Ambigüedad de las etiquetas y análisis de errores

El objetivo oficial conserva una sola categoría principal, aunque 10.307 proyectos tienen una única categoría L2 distinta (32,23 %) y 21.675 tienen varias (67,77 %). El primer código válido es una regla determinista para convertir la anotación a etiqueta única, no una prueba de que sea la única categoría científicamente correcta. Parte de las anotaciones EuroSciVoc puede derivar de procedimientos automáticos basados en textos; por ello la evaluación mide el acuerdo con la anotación disponible y no una verdad científica independiente establecida por expertos. El grado de automatización no se estima aquí.

La matriz L2 permite distinguir errores entre categorías hermanas (misma raíz) y errores que cambian de raíz. Se cuenta por separado si una predicción incorrecta respecto a la etiqueta oficial coincide con otra categoría válida anotada. Se mantiene la métrica oficial sin modificaciones; la coincidencia con cualquier anotación es exclusivamente descriptiva.

En una ejecución local de TF-IDF de Darío sobre validación:

| Resultado | Proyectos |
|---|---:|
| Aciertos de la etiqueta principal | 2.541 |
| Errores que coinciden con otra etiqueta anotada | 1.252 |
| Errores sin coincidencia con las anotaciones | 1.006 |
| Total | 4.799 |

El 55,4 % de los 2.258 errores corresponde a otra categoría anotada. El 79,04 % de las predicciones coincide con alguna anotación (3.793/4.799), pero la accuracy oficial sigue siendo 52,95 % y el macro-F1 oficial de esa ejecución es 0,3986. No presentar 79,04 % como accuracy ni como resultado del modelo histórico de Sandra. La etiqueta principal puede penalizar una predicción temáticamente razonable; tampoco se demuestra que cualquier anotación alternativa sea correcta en términos absolutos.

El evaluador final aplica el mismo desglose al fine-tuning L2 seleccionado antes de test, informa los errores intra/entre raíces y exporta la proyección L2→L1 separada del modelo L1 directo. Las conclusiones sobre clases raras, ambigüedad y confusiones se completarán con los resultados reales, sin modificar retrospectivamente las etiquetas.

Evidencia: [registro de validación de Darío](../ESTADO_PROYECTO.md), [análisis de errores](../src/error_analysis.py), [evaluador final](../src/run_final_test_evaluation.py).

## 8. Reproducibilidad y contribuciones

El protocolo común se puede reproducir desde un clon limpio con los Excel locales y el entorno de referencia, siguiendo [PARTICIONES.md](PARTICIONES.md) y [EVALUACION_FINAL.md](EVALUACION_FINAL.md). No regenerar ni sobrescribir resultados históricos sin documentar el motivo. El evaluador exige identificación de las predicciones, commits de inferencia, huella de partición y hashes de checkpoints neuronales; la auditoría de validación y la aprobación del acuerdo corresponden además al equipo. La revisión de código no sustituye la verificación de los artefactos.

Darío: construcción de etiquetas, auditorías, particiones, evaluador común, controles jerárquicos, análisis de errores, bootstrap, coordinación y pipeline final. También asumió la implementación de inferencia clásica de #32 y preparó la documentación de modelos clásicos de #34. Sandra: desarrollo original de baseline, TF-IDF y Word2Vec con LR y notebook 02, según el registro de contribuciones. Luis integra el informe; Héctor desarrolla los modelos neuronales. El equipo debe verificar la declaración final de contribuciones reales y citar la asistencia de ChatGPT/Codex empleada.

**Pendiente de cierre:** confirmar el acuerdo #27, auditar todos los productores, ejecutar test una vez autorizado, añadir las tablas/figuras reales y sus interpretaciones al README. No se han inventado resultados ni se afirma que la suite completa se haya ejecutado en esta redacción.
