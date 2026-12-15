# CORDIS — clasificación temática de proyectos H2020

Proyecto final de Procesamiento de Datos · Darío, Sandra, Luis y Héctor

## Objetivo

¿Podemos identificar el área científica de un proyecto de Horizonte 2020 leyendo solo su resumen?
En la prueba de 39 categorías, **DistilBERT con ajuste fino obtuvo un macro-F1 de 0,4589**.
La mejor alternativa clásica, TF-IDF con regresión logística, alcanzó 0,4148.
Añadir datos administrativos al texto no produjo una mejora concluyente.

[Datos y etiquetas](#datos-y-etiquetas) · [Método](#método) · [Validación](#validación) · [Prueba final](#prueba-final) · [Errores](#análisis-de-errores) · [Reproducción](#reproducción) · [Contribuciones](#contribuciones)

## Datos y etiquetas

El conjunto CORDIS facilitado en la asignatura contiene 35.378 proyectos. Para cada uno
recorrimos los códigos EuroSciVoc en su orden original y elegimos el primero cuya ruta
alcanzaba el segundo nivel (L2). Su raíz determina la etiqueta del primer nivel (L1).
Guardamos las categorías adicionales para interpretar errores. En el problema básico el
modelo recibe solo el resumen en inglés (`summary`).

| [Auditoría de las etiquetas](results/tables/data_audit.csv) | Proyectos |
| --- | ---: |
| Con categoría L2 válida en la primera posición | 31.951 |
| Recuperados al seguir leyendo los códigos | 31 |
| Sin categoría L2 válida, excluidos | 3.396 |
| **Total incluido en el estudio** | **31.982** |

Usamos una partición común estratificada por L2 con semilla 42. Al detectar resúmenes
idénticos tras normalizar los espacios, mantuvimos cada grupo completo en una sola
partición. Las 39 categorías aparecen en las tres. [Regla de etiquetado](docs/DISCREPANCIA_ETIQUETAS.md) · [Partición](docs/PARTICIONES.md) · [Soporte por grupos](results/tables/group_support_by_split.csv)

| Partición | Proyectos | Uso |
| --- | ---: | --- |
| Entrenamiento | 22.388 | Aprender el vocabulario, los pesos IDF, los vectores Word2Vec y los parámetros de las transformaciones y los modelos |
| Validación | 4.799 | Elegir hiperparámetros y época por macro-F1 |
| Prueba | 4.795 | Evaluar las configuraciones fijadas en el [acuerdo previo](https://github.com/100451488/cordis-h2020/pull/27) |

## Análisis exploratorio

Analizamos el vocabulario, los países y las frecuencias de las clases en
entrenamiento. La mediana fue de [276 palabras por resumen](results/tables/train_summary_length_stats.csv)
y de [366 tokens de DistilBERT](results/tables/context_token_stats.csv).

En entrenamiento, ciencias biológicas tiene 2.425 proyectos y otras ciencias médicas solo 6.
Por eso usamos **macro-F1**, la media del F1 de las clases, que da el mismo peso a cada categoría.
En prueba L2, predecir siempre la categoría más frecuente da un 10,84 % de aciertos,
pero solo 0,0050 de macro-F1. Las otras 38 categorías tienen F1 cero. [Resultados por categoría](results/tables/baseline_l2_test_per_class.csv)

![Distribución de las 39 categorías en entrenamiento](results/figures/train_class_distribution_l2.png)

<details>
<summary>Distribución por área, año, país y vocabulario de entrenamiento</summary>

Ciencias naturales reúne 8.768 proyectos (39,16 %) y ciencias agrícolas 453 (2,02 %).
El año de inicio más frecuente fue 2019, con 3.388 proyectos. Los países coordinadores
más frecuentes fueron Reino Unido, España, Alemania, Francia e Italia. Los términos
`project` y `new` aparecen en más de la mitad de los documentos en el
[recuento exploratorio](results/tables/train_top_terms.csv).

![Distribución de las seis áreas de entrenamiento](results/figures/train_class_distribution_l1.png)
![Distribución temporal de proyectos en entrenamiento](results/figures/train_projects_by_year.png)
![Quince países coordinadores más frecuentes](results/figures/train_top_countries.png)
![Términos más frecuentes en entrenamiento](results/figures/train_top_terms.png)

</details>

## Método

Para separar el efecto de la representación del efecto del clasificador comparamos tres
formas de representar un resumen, primero con regresión logística (LR) y después con
redes densas en PyTorch (MLP). Además, ajustamos el propio Transformer.

| Representación | Cómo se construyó | Selección con LR en L2 |
| --- | --- | --- |
| [TF-IDF](results/tables/tfidf_lr_validation_search.csv) | spaCy lematiza y pasa a minúsculas. Se conservan términos alfabéticos de al menos tres letras, salvo palabras vacías. Frecuencia sublineal, `min_df=5` y `max_df=0.5`. | 12 configuraciones. Ganaron unigramas y bigramas, pesos balanceados y C = 10. |
| [Word2Vec](results/tables/w2v_lr_validation_search.csv) | Aprendimos vectores de 200 dimensiones con skip-gram solo en el conjunto de entrenamiento. Promediamos las palabras conocidas y estandarizamos los vectores para LR. | 6 configuraciones. Ganó C = 1 sin ponderar las clases. |
| [DistilBERT congelado](results/tables/context_lr_validation_search.csv) | Texto original, truncado a 512 tokens. Promediamos los vectores de la última capa excluyendo el relleno y los tokens especiales, sin actualizar el modelo. | 16 configuraciones. Ganó la normalización por norma euclídea con C = 100 sin ponderar las clases. |

| Cobertura | Entrenamiento | Validación |
| --- | ---: | ---: |
| [Tokens fuera del vocabulario de Word2Vec](results/tables/w2v_oov_by_split.csv) | 2,59 % | 3,55 % |
| Resúmenes sin palabras conocidas, representados con un vector cero | 1 | 0 |
| [Resúmenes que superaron los 512 tokens de DistilBERT](results/tables/context_token_stats.csv) | 19 | 6 |

En LR probamos con y sin ponderación de clases. Con TF-IDF combinamos dos rangos
de n-gramas con C de 1, 10 o 100. Con Word2Vec probamos C de 0,01, 0,1 o 1.
Con DistilBERT congelado comparamos estandarización y normalización por documento
con C de 0,1, 1, 10 o 100. En validación y prueba se reutilizaron los parámetros de las transformaciones aprendidos en entrenamiento.

Las [redes densas](src/models.py) combinan capas lineales, normalización por lotes, ReLU y
*dropout*. Variamos la arquitectura, la regularización y la ponderación de clases.
Conservamos la época de mayor macro-F1 en validación. En la prueba final usamos el
Word2Vec de 200 dimensiones. La variante de 300 quedó como experimento de validación.
[Búsqueda con TF-IDF](results/tables/mlp_tfidf_validation_search.csv) · [Word2Vec](results/tables/mlp_w2v200_validation_search.csv) · [Contexto](results/tables/mlp_context_validation_search.csv)

En el [ajuste fino](results/runs/finetuning_run.json) actualizamos también los pesos de
[DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased). Probamos tres
configuraciones de cuatro épocas con lotes de 16. Para el control L1 entrenamos una
salida de seis clases con los hiperparámetros seleccionados en L2 y elegimos su época
en validación. [Control directo L1](results/runs/finetuning_l1_run.json)

## Validación

Al usar TF-IDF con unigramas, bigramas y pesos balanceados, subir C de 10 a
100 mejoró la exactitud de 0,5295 a 0,5353, pero redujo el macro-F1 de 0,3980 a 0,3930.
Elegimos C = 10. [Búsqueda completa](results/tables/tfidf_lr_validation_search.csv)

La tabla recoge el [macro-F1 de validación](results/tables/summary_validation_all_models.csv)
para las 39 categorías y las seis áreas. Una raya indica que no hay un resultado publicado para ese control.

| Método | L2 · 39 categorías | L1 directo · 6 raíces |
| --- | ---: | ---: |
| Clase mayoritaria de entrenamiento | 0,0050 | 0,0938 |
| TF-IDF + regresión logística | 0,3980 | 0,6333 |
| Word2Vec + regresión logística | 0,3030 | 0,5644 |
| DistilBERT congelado + regresión logística | 0,3001 | 0,5816 |
| MLP con TF-IDF | 0,3947 | — |
| MLP con Word2Vec (300 dimensiones) | 0,3496 | — |
| MLP con Word2Vec (200 dimensiones) | 0,3657 | — |
| MLP con DistilBERT congelado | 0,3463 | — |
| DistilBERT con ajuste fino | **0,4745** | **0,6673** |

En el control L1, TF-IDF superó al contexto congelado con la misma familia de clasificadores.
La diferencia de macro-F1 en validación fue +0,0517 (IC del 95 % de +0,0308 a +0,0726).
[Comparación pareada sobre los 4.793 grupos de validación](https://github.com/100451488/cordis-h2020/pull/23#issuecomment-7454464825)

### Ajuste fino de DistilBERT

![Evolución del macro-F1 de validación durante las cuatro épocas de ajuste fino](results/figures/finetuning_l2_macro_f1_val.png)

La [configuración 2](results/tables/finetuning_validation_search.csv) alcanzó su máximo de macro-F1
(0,4745) en la cuarta época, con tasa de aprendizaje de 0,00003 y exponente 0,5
para los pesos de clase. El [control L1](results/tables/finetuning_l1_validation_search.csv)
también seleccionó la cuarta época.

<details>
<summary>Comparación en validación y resultados por clase</summary>

![Comparativa de modelos en validación L1 y L2](results/figures/validation_models_comparison.png)
![Clases con mayor y menor F1 en validación con DistilBERT](results/figures/finetuning_l2_per_class_val.png)

</details>

### Extensión con metadatos

Comparamos el texto, la ficha administrativa y su combinación mediante
[24 configuraciones de regresión logística](results/tables/extension_validation_search.csv).
A partir de siete campos calculamos el coste y la financiación europea en escala
logarítmica, la proporción financiada, la duración, el año de inicio, el número de
países, el país coordinador y el esquema de financiación. Ajustamos la imputación,
la codificación de categorías y el escalado en entrenamiento. En cada modalidad
probamos cuatro valores de C (0,1, 1, 10 y 100) con y sin ponderación de clases.

![Macro-F1 por modalidad en validación](results/figures/extension_modality_comparison_val.png)

En [validación](results/tables/extension_modality_comparison_val.csv), la ficha sola
obtuvo 0,0635, el texto 0,3986 y la combinación 0,3893. La ejecución de texto de la
extensión y el TF-IDF básico (0,3980) son registros distintos. En prueba, sus archivos
de predicciones tienen la misma huella SHA-256. Para las comparaciones de L2 usamos
la referencia de la extensión, según el acuerdo previo.

## Prueba final

Tras cerrar la selección evaluamos **16 ejecuciones sobre los mismos 4.795 proyectos**.
Alineamos las predicciones por `projectID` y calculamos las métricas por separado para cada
nivel. [Resultados consolidados](results/tables/test_summary.csv) · [Manifiesto y huellas](results/runs/test_evaluation_run.json) · [Evaluador](src/run_final_test_evaluation.py)

### Resultados por nivel

| Modelo L2 (`39` clases) | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| **DistilBERT fine-tuning** (`finetuning_l2`) | **0,4589** | **0,5796** |
| TF-IDF + LR (`tfidf_lr_l2`) | 0,4148 | 0,5320 |
| Extensión con solo texto (`extension_text_l2`) | 0,4148 | 0,5320 |
| Extensión con texto y metadatos (`extension_combined_l2`) | 0,4098 | 0,5285 |
| TF-IDF + MLP (`mlp_tfidf_l2`) | 0,3897 | 0,4953 |
| Word2Vec + MLP (`mlp_w2v_l2`, 200d) | 0,3490 | 0,4655 |
| DistilBERT congelado + MLP (`mlp_context_l2`) | 0,3286 | 0,4453 |
| Word2Vec + LR (`w2v_lr_l2`) | 0,3052 | 0,4503 |
| DistilBERT congelado + LR (`context_lr_l2`) | 0,3037 | 0,4548 |
| Extensión con solo metadatos (`extension_metadata_l2`) | 0,0536 | 0,1798 |
| Baseline mayoritario (`baseline_l2`) | 0,0050 | 0,1084 |

| Modelo L1 directo (`6` raíces) | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| **DistilBERT fine-tuning** (`finetuning_l1`) | **0,6775** | **0,7176** |
| TF-IDF + LR (`tfidf_lr_l1`) | 0,6380 | 0,6809 |
| Word2Vec + LR (`w2v_lr_l1`) | 0,5711 | 0,6425 |
| DistilBERT congelado + LR (`context_lr_l1`) | 0,5544 | 0,6279 |
| Baseline mayoritario (`baseline_l1`) | 0,0938 | 0,3914 |

![Evaluación final en test L1 y L2](results/figures/test_models_comparison.png)
![Extensión multimodal en test](results/figures/test_extension_comparison.png)

### Incertidumbre de las diferencias

En cada una de 2.000 réplicas sorteamos con reemplazo 4.793 grupos de resúmenes
(semilla 42). Ambos modelos reciben la misma muestra. Restamos sus macro-F1
y tomamos los percentiles 2,5 y 97,5. Consideramos que hay evidencia de una
diferencia cuando el intervalo excluye el cero. La magnitud necesaria depende
de la comparación. Los intervalos estiman la incertidumbre de la muestra de
prueba para modelos ya entrenados. [Comparaciones](results/tables/test_bootstrap_comparisons.csv) · [Código](src/bootstrap.py)

| Comparación | $\Delta$ Macro-F1 | IC 95 % | Conclusión |
| --- | ---: | --- | --- |
| `finetuning_l2` − `extension_text_l2` (TF-IDF + LR) | `+0,0442` | `[+0,0170, +0,0675]` | Mejora estadísticamente significativa |
| `finetuning_l1` − `tfidf_lr_l1` | `+0,0396` | `[+0,0204, +0,0585]` | Mejora estadísticamente significativa |
| `extension_combined_l2` − `extension_text_l2` | `−0,0049` | `[−0,0265, +0,0164]` | El intervalo incluye cero |

## Análisis de errores

DistilBERT con ajuste fino acertó la categoría principal de **2.779 proyectos de 4.795**
(57,96 %). Cada fila de la matriz recoge todas las predicciones de una categoría real y suma el 100 %. La diagonal
muestra qué proporción de esa categoría recupera el modelo. El número entre paréntesis
indica cuántos proyectos hay en cada fila.

![Matriz de confusión de DistilBERT ajustado en prueba, con 39 categorías L2 y porcentajes por fila](results/figures/finetuning_l2_test_confusion.png)

La celda más oscura fuera de la diagonal corresponde a un único proyecto de otras
ciencias médicas (41), clasificado como informática (47). En cambio, la confusión
más frecuente en recuentos afecta a 39 de los 520 proyectos de ciencias biológicas.

| Categoría real | Predicción | Errores | % de la fila | ¿Cambia de área L1? |
| --- | --- | ---: | ---: | --- |
| Ciencias biológicas (49) | Medicina básica (35) | 39 | 7,50 % | Sí |
| Informática (47) | Ingeniería eléctrica, electrónica y de la información (73) | 37 | 8,49 % | Sí |
| Medicina básica (35) | Medicina clínica (39) | 26 | 9,06 % | No |
| Ingeniería ambiental (67) | Ciencias químicas (53) | 23 | 7,57 % | Sí |

De los 2.016 errores, **676 mantienen la raíz y 1.340 cambian de área**.
El F1 fue cero en las clases 41, 71 y 79, con solo 1, 4 y 5 proyectos, respectivamente.
Una sola predicción puede cambiar mucho el resultado de esas clases. En biotecnología
médica, con 106 proyectos, el F1 fue 0,7273.

[Matriz de recuentos](results/tables/finetuning_l2_test_confusion.csv) · [Métricas por categoría](results/tables/finetuning_l2_test_per_class.csv) · [Pares de errores](results/tables/finetuning_l2_test_errors.csv)

### ¿Y si el proyecto pertenece a varias categorías?

En prueba, 3.259 proyectos tenían más de una categoría L2 anotada. Examinamos los mismos
errores desde una segunda perspectiva. Una predicción puede cambiar de área y coincidir
a la vez con otra etiqueta del proyecto.

| [Coincidencia con las anotaciones](results/tables/finetuning_l2_test_alternative_labels.csv) | Proyectos |
| --- | ---: |
| Categoría principal | 2.779 |
| Otra categoría anotada | 1.089 |
| Ninguna categoría anotada | 927 |

El **54,02 % de los errores** (1.089 de 2.016) coincide con otra categoría anotada.
Si aceptáramos cualquier anotación, la coincidencia sería del 80,67 %. Este cálculo
sirve para entender el efecto de elegir una única etiqueta. La exactitud oficial sigue
siendo del 57,96 %.

## Conclusiones y límites

- **El ajuste fino consiguió el mayor macro-F1 en los dos niveles.** Frente a TF-IDF ganó 0,0442 en L2 y 0,0396 en L1. Ambos intervalos quedaron por encima de cero.
- **Con regresión logística, el orden en prueba se mantuvo al pasar de 39 categorías a seis áreas.** TF-IDF quedó primero, seguido de Word2Vec y DistilBERT congelado. En validación L1 las dos representaciones densas habían intercambiado posiciones. La diferencia entre ambas es descriptiva.
- **La ficha administrativa por sí sola obtuvo un macro-F1 de 0,0536.** Al añadirla al texto, el cambio de macro-F1 fue −0,0049. El intervalo admite tanto una pequeña mejora como un empeoramiento. Los datos no permiten afirmar que añadir la ficha perjudique al modelo.
- La partición agrupa duplicados tras normalizar espacios, pero pueden quedar paráfrasis. La escasez de ejemplos en algunas clases y la elección de una única etiqueta limitan la interpretación del F1. Sería útil evaluar la clasificación multietiqueta con umbrales elegidos en validación.

## Reproducción

Los agregados de [resultados](results/tables/) y los [registros de ejecución](results/runs/)
están en el repositorio. Con las dependencias instaladas, `python -m src.report_artifacts`
regenera las comparativas de validación y prueba a partir de esos archivos.

<details>
<summary>Regenerar la matriz de confusión desde el CSV agregado</summary>

Ejecutar desde la raíz con pandas y Matplotlib. Este fragmento solo escribe la figura del informe.

```python
import pandas as pd
import matplotlib.pyplot as plt

tabla = pd.read_csv("results/tables/finetuning_l2_test_confusion.csv",
                    dtype={"real": str}, index_col="real")
assert tabla.shape == (39, 39) and list(tabla.index) == list(tabla.columns)
n = tabla.sum(axis=1)
assert n.sum() == 4795 and n.gt(0).all()
fig, ax = plt.subplots(figsize=(11, 10), layout="constrained")
mapa = ax.imshow(tabla.div(n, axis=0) * 100, cmap="Blues", vmin=0, vmax=100)
ax.set_xticks(range(len(n)), tabla.columns, rotation=90)
ax.set_yticks(range(len(n)), [f"{c}   ({v})" for c, v in n.items()])
ax.tick_params(labelsize=9, length=0)
ax.set_xlabel("Categoría predicha · Código EuroSciVoc")
ax.set_ylabel("Categoría real · Código EuroSciVoc (n.º de proyectos)")
ax.set_title("DistilBERT con ajuste fino · 39 categorías · 4.795 proyectos de prueba", pad=14)
fig.colorbar(mapa, ax=ax, shrink=0.82, label="% de la categoría real")
fig.savefig("results/figures/finetuning_l2_test_confusion.png", dpi=150)
plt.close(fig)
```

</details>

Para repetir el procesamiento desde los Excel o verificar las predicciones se necesitan
los datos locales y, para los modelos neuronales ya entrenados, los pesos correspondientes.
Los registros documentan variaciones numéricas entre entornos y una tolerancia de 0,002
en las comprobaciones indicadas en [DECISIONES.md](DECISIONES.md). La revisión exacta del
modelo base L2 quedó sin identificar en su manifiesto histórico. Estas limitaciones impiden
garantizar resultados idénticos en todos los entornos.

[Guía de reproducción](docs/REPRODUCCION.md) · [Método común](docs/METODOLOGIA_COMUN.md) · [Modelos clásicos](docs/INFORME_MODELOS_CLASICOS.md) · [Evaluación final](docs/EVALUACION_FINAL.md) · [Cuadernos](notebooks/)

<details>
<summary>Entorno inicial, preparación de los datos y pruebas</summary>

### Reproducción de la fase 1

La fase 1 se ejecutó con Python 3.12.16 en el entorno Conda `cordis`.
Las versiones comprobadas de las bibliotecas están en requirements.txt.
La instalación se ha comprobado en un entorno conda nuevo en Windows. También se ha regenerado y verificado la tabla en una carpeta temporal.

1. Obtener los dos Excel originales de la asignatura, `projects.xlsx` y `SciVocCodes.xlsx`.
2. Colocarlos en `data/raw/` y mantenerlos fuera de Git.
3. Ejecutar los siguientes comandos desde la raíz.

```bash
python -m unittest discover -s tests -v
python -m src.phase1
python -m src.load_prepared
python tests/check_notebook.py
```

src.phase1 genera los datos preparados y auditorías locales.
src.load_prepared comprueba el manifiesto antes de cargar la tabla.
La prueba del notebook lo ejecuta en memoria y no guarda sus salidas.

Los archivos por proyecto se guardan en data/processed/, excluido de Git.
Las tablas agregadas se guardan en results/tables/.

### Pruebas de la red densa

Para comprobar la red densa de [PyTorch](src/models.py) con las pruebas unitarias, ejecutar lo siguiente desde la raíz.

```bash
python -m pip install torch pytest
python -m pytest tests/test_mlp.py tests/test_mlp_review.py -v
```

La correspondencia entre las salidas `0–38` de la MLP y los códigos EuroSciVoc de nivel 2 se guarda en `results/tables/mlp_label_mapping.json`.

</details>

## Contribuciones

| Persona | Trabajo documentado | Evidencia |
| --- | --- | --- |
| Darío | Verificó la preparación y la partición común, contrastó predicciones por ID, ejecutó los controles L1 con regresión logística, integró la inferencia clásica y el evaluador consolidado de test, y redactó documentación común y clásica. | [Partición](docs/PARTICIONES.md) · [Controles L1](https://github.com/100451488/cordis-h2020/pull/23) · [Evaluación](https://github.com/100451488/cordis-h2020/pull/24) · [Clásicos](https://github.com/100451488/cordis-h2020/pull/32) · [Evaluador](https://github.com/100451488/cordis-h2020/pull/33) |
| Sandra | Preparó el baseline (T05), TF-IDF + LR (T06), Word2Vec + LR (T07), el protocolo reproducible LR (un hilo, `tol=1e-6`, `max_iter=5000`) con verificación cruzada de huellas que resolvió `C=10`/`C=100`, el notebook 02 y revisiones con reproducción local (#1, #11, #23, #24) y de código (#17, #25, #26). | [Baseline](https://github.com/100451488/cordis-h2020/pull/5) · [TF-IDF](https://github.com/100451488/cordis-h2020/pull/6) · [Word2Vec](https://github.com/100451488/cordis-h2020/pull/8) · [Notebook 02](notebooks/02_representaciones_modelos.ipynb) |
| Héctor | Implementó y documentó las ejecuciones MLP y de ajuste fino, entrenó el control directo L1 de DistilBERT y preparó los scripts de inferencia neuronal y cierre de reproducibilidad. | [MLP](https://github.com/100451488/cordis-h2020/pull/9) · [MLP contextual](https://github.com/100451488/cordis-h2020/pull/16) · [Ajuste fino L2](https://github.com/100451488/cordis-h2020/pull/17) · [Control L1](https://github.com/100451488/cordis-h2020/pull/25) · [Cierre](https://github.com/100451488/cordis-h2020/pull/26) · [Inferencia](https://github.com/100451488/cordis-h2020/pull/38) |
| Luis | Realizó el EDA y EDA complementario (`train`), el contexto congelado con regresión logística (L1/L2) y su inferencia, la extensión multimodal, el cuaderno 04, la integración del README y revisiones de MLP (#9, #26). | [Exploración](https://github.com/100451488/cordis-h2020/pull/7) · [Contexto](https://github.com/100451488/cordis-h2020/pull/14) · [Extensión](https://github.com/100451488/cordis-h2020/pull/20) · [EDA extra](https://github.com/100451488/cordis-h2020/pull/31) · [Inferencia](https://github.com/100451488/cordis-h2020/pull/37) |

## Reconocimiento de fuentes y asistencia de IA

Los Excel de proyectos CORDIS y de la taxonomía EuroSciVoc proceden del material
facilitado en la asignatura. Usamos el modelo de inglés [en_core_web_sm](https://spacy.io/models/en#en_core_web_sm)
de spaCy y el modelo preentrenado [DistilBERT base sin distinción de mayúsculas](https://huggingface.co/distilbert/distilbert-base-uncased).
El [preprocesamiento](src/preprocessing.py) y las representaciones clásicas siguen las pautas
del apéndice A del enunciado.

- El equipo revisó el código inicial de **Codex** y Darío lo ejecutó con los datos reales de la fase 1 ([PR #1](https://github.com/100451488/cordis-h2020/pull/1)).
- **Sandra** utilizó **Claude** como apoyo en la implementación de T05–T07, el cuaderno 02 y la preparación de revisiones.
- **Luis** utilizó **Antigravity (Gemini)** como apoyo en la implementación del EDA, contexto congelado, extensión, cuaderno 04, revisión de MLP e integración documental.
- **Darío** utilizó **ChatGPT y Codex** como apoyo en la implementación, la revisión de código, el análisis de errores y la preparación del informe y de la defensa.
- **Héctor** utilizó **Gemini** como herramienta de apoyo en su parte del proyecto.

<details>
<summary>Organización inicial y calendario de trabajo del equipo</summary>

## Equipo

| Persona | Responsabilidad principal | Revisión de otros bloques |
| --- | --- | --- |
| Darío | GitHub, datos, etiquetas, particiones y protocolo | TF-IDF, extensión y evaluación |
| Sandra | TF-IDF, Word2Vec, regresión logística y baseline | Etiquetas y fine-tuning |
| Héctor | Red PyTorch y fine-tuning con Luis | Particiones y representaciones densas |
| Luis | Contexto congelado, metadatos e integración del informe | MLP y ejecución reproducible |

Darío conserva el puesto de coordinación.
Los otros tres puestos se asignaron aleatoriamente.

Cada persona programa, revisa y documenta sus bloques.
Luis integra el informe, pero no escribe por los demás.
Darío coordina las integraciones, pero no aprueba sus propias PR.

## Origen de la implementación

Codex preparó una implementación de fase 1 y comprobó:
- 36 pruebas con datos sintéticos.
- Cinco celdas de código del notebook en un kernel nuevo.

La implementación se integró mediante la PR #1 tras la revisión de Sandra. Darío ejecutó seis pruebas de esta entrega en su entorno.

Los Excel se han procesado localmente, sin subirlos al repositorio.
Se han comprobado 31.982 proyectos con etiqueta válida, 39 clases
de nivel 2 y 6 raíces de nivel 1. La comparación con la regla de
usar solo el primer código identifica 31 proyectos recuperados.
La explicación está en docs/DISCREPANCIA_ETIQUETAS.md.

## Primera reunión

1. Leer completos el enunciado oficial y la guía.
2. Compartir los nombres de usuario de GitHub.
3. Darío crea el repositorio e invita a los demás.
4. Todos aceptan la invitación y clonan el repositorio.
5. Incorporar y revisar el código inicial de fase 1.
6. Conseguir los Excel originales por un canal fuera de GitHub.
7. Ejecutar la preparación y revisar sus auditorías.

No atribuir a un estudiante como implementación original el código
inicial generado con asistencia. Registrar lo que cada persona
realmente revise, corrija, ejecute y amplíe.

## Hoja de ruta común

| Fase | Responsable | Condición para cerrar |
| --- | --- | --- |
| 1. Datos y etiquetas | Darío; revisa Sandra | Datos reales auditados, parseo revisado y discrepancia explicada |
| 2. Exploración y partición | Darío, con Luis y Sandra | Una partición común, duplicados juntos y clases presentes |
| 3. TF-IDF + LR | Sandra; revisa Darío | Ajuste con train y selección por macro-F1 de validación |
| 4. Word2Vec y contexto | Sandra y Luis; revisa Héctor | IDs alineados, OOV y truncamiento documentados |
| 5. Red PyTorch | Héctor; revisa Luis | Adaptación DL2 y mejor checkpoint elegido con validación |
| 6. Fine-tuning | Héctor y Luis; revisa Sandra | Actualización real del encoder y ejecución completa documentada |
| 7. Extensión | Luis, con Sandra; revisa Darío | Texto, metadatos y combinación seleccionados en validación |
| 8. Evaluación | Darío coordina; todos aportan | Selección L1/L2/extensión cerrada antes de abrir test |
| 9. Informe y defensa | Todos; Luis integra | Resultados visibles, reproducción y contribuciones reales |

El control de nivel 1 debe entrenarse y seleccionarse antes de
consultar resultados de test. No basta con convertir predicciones
de nivel 2 a sus raíces.

## Reglas comunes

- Usar exclusivamente `summary` como entrada del problema básico.
- Conservar las columnas originales y los nombres acordados.
- Mantener una única partición para todas las comparaciones.
- Conservar juntos los resúmenes duplicados.
- Ajustar vocabularios, IDF, Word2Vec, escaladores e imputaciones
  exclusivamente con entrenamiento.
- Seleccionar hiperparámetros y checkpoints con validación.
- Reservar test hasta cerrar todas las selecciones.
- Distinguir código escrito, pruebas cortas y experimentos completos.
- No subir Excel, corpus, apuntes, pesos ni credenciales.
- Guardar configuraciones, versiones, semillas y evidencias.
- Actualizar ESTADO_PROYECTO.md y DECISIONES.md al cerrar cada fase.

## Coordinación de archivos

Darío integra:
- notebooks/01_datos.ipynb
- config.json
- estado, decisiones y particiones

Sandra integra:
- notebooks/02_representaciones_modelos.ipynb
- funciones clásicas de representación y regresión logística

Héctor integra:
- entrenamiento PyTorch
- notebooks/03_finetuning.ipynb

Luis integra:
- extracción contextual y metadatos
- notebooks/04_evaluacion_extension.ipynb
- formato final del README

Cuando dos personas modifican el mismo módulo, acuerdan funciones,
integran cambios pequeños y actualizan su rama antes de continuar.
No mantienen versiones completas incompatibles.

## Calendario orientativo

- 19–21 noviembre: arranque y datos.
- 22–23 noviembre: exploración y partición.
- 24–25 noviembre: TF-IDF y regresión logística.
- 26–28 noviembre: Word2Vec y contexto congelado.
- 29 noviembre–1 diciembre: red PyTorch.
- 2–4 diciembre: fine-tuning.
- 5–6 diciembre: extensión.
- 7–8 diciembre: control L1 y evaluación final.
- 9–10 diciembre: informe y reproducción.
- 11 diciembre: revisión y entrega.

Este calendario recoge los objetivos iniciales del equipo. Las fechas oficiales se consultan en Aula Global.

</details>
