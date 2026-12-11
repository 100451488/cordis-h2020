# CORDIS — clasificación temática de proyectos H2020

Proyecto final de Tratamiento de Datos.

## Objetivo

Clasificar proyectos de investigación a partir de su resumen `summary`,
asignando una categoría principal de segundo nivel de EuroSciVoc.

Compararemos:
- TF-IDF, Word2Vec y embeddings contextuales congelados.
- Regresión logística y una red propia en PyTorch.
- Un Transformer adaptado mediante fine-tuning.

Incluiremos evaluación de nivel 1, macro-F1, métricas por clase,
incertidumbre y análisis de errores. La extensión prevista compara
texto, metadatos y su combinación.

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

## Resultados de validación al 8 de diciembre de 2026

La partición común reúne 22.388 proyectos de entrenamiento, 4.799 de validación
y 4.795 de test. Los grupos de resúmenes duplicados se mantienen juntos. El
problema principal predice una de las 39 categorías L2. El control L1 entrena
un clasificador para las seis raíces. Las cifras de la tabla son el macro-F1
sobre los mismos 4.799 proyectos de validación. [Partición](docs/PARTICIONES.md)

| Método | L2 · 39 categorías | L1 directo · 6 raíces |
| --- | ---: | ---: |
| Clase mayoritaria de entrenamiento | 0,0050 | 0,0938 |
| TF-IDF + regresión logística | 0,3980 | 0,6333 |
| Word2Vec + regresión logística | 0,3030 | 0,5644 |
| DistilBERT congelado + regresión logística | 0,3001 | 0,5816 |
| MLP con TF-IDF | 0,3947 | — |
| MLP con Word2Vec | 0,3496 | — |
| MLP con DistilBERT congelado | 0,3463 | — |
| DistilBERT con ajuste fino | **0,4745** | **0,6673** |

El guion indica que el repositorio carece de una ejecución publicada para esa
combinación. La procedencia de las cifras está en los
[manifiestos](results/runs/) y el [registro de los baselines](ESTADO_PROYECTO.md).

**Representaciones y ajuste fino.** TF-IDF obtuvo el mejor macro-F1 entre
las tres regresiones logísticas en ambos niveles. En L1, su ventaja frente
al encoder congelado fue de +0,051722 (IC del 95 % de +0,030784 a +0,072553,
bootstrap pareado con 4.793 grupos y 2.000 réplicas). El ajuste fino de
DistilBERT obtuvo los mayores valores globales, con accuracy de 0,5893 en L2 y
0,7147 en L1. El control L1 heredó los hiperparámetros elegidos en L2 y
seleccionó la cuarta época por macro-F1 de validación.
[Comparación pareada](https://github.com/100451488/cordis-h2020/pull/23#issuecomment-7454464825)
· [Ejecución L2](results/runs/finetuning_run.json)
· [Ejecución L1](results/runs/finetuning_l1_run.json)

![Evolución del macro-F1 L2 en validación durante las cuatro épocas de las tres configuraciones de ajuste fino](results/figures/finetuning_l2_macro_f1_val.png)

La curva usa el historial de las tres configuraciones publicado en el manifiesto L2. La configuración 2 alcanzó su máximo (0,4745) en la cuarta época. [Código de la figura](notebooks/02_representaciones_modelos.ipynb)

**Metadatos y errores.** En la extensión L2, el macro-F1 fue 0,3986 con
texto, 0,0635 con metadatos y 0,3893 al combinarlos. Para la diferencia
«combinación menos texto», el IC del 95 % abarcó de −0,026882 a +0,008141.
En la ejecución TF-IDF L2 de Darío, 1.252 de los 2.258 errores frente a la
categoría principal (55,4 %) coincidieron con otra categoría anotada.
[Comparación de modalidades](results/tables/extension_modality_comparison_val.csv)
· [Desglose de errores](ESTADO_PROYECTO.md#errores-l2-y-categorías-alternativas)

**Pendiente de cierre.** El evaluador de test para ambos niveles ya está
integrado y probado con datos sintéticos. Queda acordar y registrar las
configuraciones finales antes de abrir el test, generar las predicciones
correspondientes y publicar sus métricas agregadas y análisis de errores.
[Evaluador final](src/evaluate_test.py) · [PR #24](https://github.com/100451488/cordis-h2020/pull/24)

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

Según el enunciado, la entrega termina el 11 de diciembre de 2026
a las 23:59. Comprobar cambios en Aula Global.

Las fechas son objetivos, no trabajo ya realizado.
Si hay retrasos, reducir búsquedas antes de mirar test, sin omitir
requisitos básicos.

## Contribuciones

| Persona | Trabajo documentado | Evidencia |
| --- | --- | --- |
| Darío | Verificó la preparación y la partición común, contrastó predicciones por ID, ejecutó los controles L1 con regresión logística, integró la inferencia clásica y el evaluador consolidado de test, y redactó documentación común y clásica. | [Partición](docs/PARTICIONES.md) · [Controles L1](https://github.com/100451488/cordis-h2020/pull/23) · [Evaluación](https://github.com/100451488/cordis-h2020/pull/24) · [Clásicos](https://github.com/100451488/cordis-h2020/pull/32) · [Evaluador](https://github.com/100451488/cordis-h2020/pull/33) |
| Sandra | Preparó el baseline (T05), TF-IDF + LR (T06), Word2Vec + LR (T07), el protocolo reproducible LR (un hilo, `tol=1e-6`, `max_iter=5000`) con verificación cruzada de huellas que resolvió `C=10`/`C=100`, el notebook 02 y revisiones con reproducción local (#1, #11, #23, #24) y de código (#17, #25, #26). | [Baseline](https://github.com/100451488/cordis-h2020/pull/5) · [TF-IDF](https://github.com/100451488/cordis-h2020/pull/6) · [Word2Vec](https://github.com/100451488/cordis-h2020/pull/8) · [Notebook 02](notebooks/02_representaciones_modelos.ipynb) |
| Héctor | Implementó y documentó las ejecuciones MLP y de ajuste fino, entrenó el control directo L1 de DistilBERT y preparó los scripts de inferencia neuronal y cierre de reproducibilidad. | [MLP](https://github.com/100451488/cordis-h2020/pull/9) · [MLP contextual](https://github.com/100451488/cordis-h2020/pull/16) · [Ajuste fino L2](https://github.com/100451488/cordis-h2020/pull/17) · [Control L1](https://github.com/100451488/cordis-h2020/pull/25) · [Cierre](https://github.com/100451488/cordis-h2020/pull/26) · [Inferencia](https://github.com/100451488/cordis-h2020/pull/38) |
| Luis | Realizó el EDA y EDA complementario (`train`), el contexto congelado con regresión logística (L1/L2) y su inferencia, la extensión multimodal, el cuaderno 04, la integración del README y revisiones de MLP (#9, #26). | [Exploración](https://github.com/100451488/cordis-h2020/pull/7) · [Contexto](https://github.com/100451488/cordis-h2020/pull/14) · [Extensión](https://github.com/100451488/cordis-h2020/pull/20) · [EDA extra](https://github.com/100451488/cordis-h2020/pull/31) · [Inferencia](https://github.com/100451488/cordis-h2020/pull/37) |

Cada integrante debe poder defender también las decisiones comunes.

## Reproducción de la fase 1

Se ha ejecutado con Python 3.12.16 en el entorno conda cordis.
Las versiones comprobadas de las bibliotecas están en requirements.txt.
La instalación se ha comprobado en un entorno conda nuevo en Windows. También se ha regenerado y verificado la tabla en una carpeta temporal.

1. Obtener projects.xlsx y SciVocCodes.xlsx por el canal del equipo.
2. Colocarlos en data/raw/. No añadirlos a Git.
3. Desde la raíz del proyecto, ejecutar:

    python -m unittest discover -s tests -v
    python -m src.phase1
    python -m src.load_prepared
    python tests/check_notebook.py

src.phase1 genera los datos preparados y auditorías locales.
src.load_prepared comprueba el manifiesto antes de cargar la tabla.
La prueba del notebook lo ejecuta en memoria y no guarda sus salidas.

Los archivos por proyecto se guardan en data/processed/, excluido de Git.
Las tablas agregadas se guardan en results/tables/.

## Modelos neuronales (PyTorch)

Para ejecutar la red densa (`src/models.py`) y su batería de pruebas unitarias:

```bash
pip install torch pytest
python -m pytest tests/test_mlp.py tests/test_mlp_review.py -v
```

La correspondencia entre las salidas `0–38` de la MLP y los códigos EuroSciVoc de nivel 2 se guarda en `results/tables/mlp_label_mapping.json`.

## Análisis exploratorio (EDA sobre `train`)

El análisis exploratorio se ha realizado exclusivamente sobre los `22.388` proyectos de `train` para no contaminar `val` ni `test`:

- **Fuerte desbalanceo de clases:** en Nivel 1 (`6` raíces), `natural sciences` concentra el `39,16 %` (`8.768`), frente a `humanities` (`3,59 %`) y `agricultural sciences` (`2,02 %`). En Nivel 2 (`39` clases), el soporte va de `2.425` proyectos (`biological sciences`) a `6` (`other medical sciences`, con `6/2/1` en `train/val/test`). Esto justifica seleccionar los modelos por **macro-F1**.
- **Longitud de `summary` y truncamiento:** mediana de `276` palabras (`366` tokens en DistilBERT); solo el `0,0849 %` en `train` (`19` proyectos) y `0,1250 %` en `val` (`6`) superan `max_length=512` tokens.
- **Distribución temporal, geográfica y léxica:** el grueso de proyectos se inicia entre `2015` y `2021` (pico en `2019` con `3.388`), liderado por `UK`, `ES`, `DE`, `FR` e `IT`. Los términos más frecuentes sin *stopwords* (`project`, `new`, `research`, `based`, `development`) reflejan vocabulario transversal de convocatoria, motivo por el cual `max_df=0.5` en TF-IDF filtra términos poco discriminativos.

![Distribución de clases Nivel 1 en train](results/figures/train_class_distribution_l1.png)
![Distribución de clases Nivel 2 en train](results/figures/train_class_distribution_l2.png)
![Distribución temporal de proyectos en train](results/figures/train_projects_by_year.png)
![Top 15 países coordinadores en train](results/figures/train_top_countries.png)
![Top 25 términos frecuentes en train](results/figures/train_top_terms.png)

## Comparativa de modelos y extensión multimodal (validación)

Bajo la partición común (`train=22.388`, `val=4.799`, `test=4.795` reservado):

- **Representaciones y modelos:** en Nivel 2 lideran `DistilBERT Fine-tuning` (`0,4745` macro-F1, `0,5893` accuracy), seguido de `TF-IDF + LR` (`0,3980`) y `MLP + TF-IDF` (`0,3947`). En representaciones densas (`Word2Vec` y `DistilBERT` congelado), la MLP no lineal mejora claramente sobre la Regresión Logística (`0,3657` con Word2Vec 200d — `0,3496` con 300d — y `0,3463` frente a `0,3030` y `0,3001`). En Nivel 1 directo, `DistilBERT Fine-tuning` alcanza `0,6673` frente a `0,6333` de `TF-IDF + LR`.
- **Extensión multimodal:** usando `TF-IDF (1–2)` y metadatos limpios (`totalCost`, `ecMaxContribution` con `log1p`, duración, `coordinatorCountry`, países únicos en `countryContr` incluyendo contribución cero y `fundingScheme`, imputados y escalados solo con `train`), **solo texto** obtiene `0,3986` macro-F1, **solo metadatos** `0,0635` y la **combinación** `0,3893` (IC 95 % por grupos de `combinación - texto`: `[−0,026882, +0,008141]`). Los metadatos aportan señal débil sobre el baseline (`0,0050`), pero al concatenarse con TF-IDF añaden ruido administrativo y no mejoran al texto; además, las asociaciones estadísticas con país o presupuesto no implican causalidad.
- **Evaluación final en `test`:** ejecutada tras cerrar el acuerdo #27 (`1a5689e`) sobre los `4.795` proyectos de `test` con `src/run_final_test_evaluation.py` ([manifiesto final](results/runs/test_evaluation_run.json)).
- **Documentación detallada de apoyo:** [Metodología común](docs/METODOLOGIA_COMUN.md) · [Informe de modelos clásicos](docs/INFORME_MODELOS_CLASICOS.md) · [Evaluación final](docs/EVALUACION_FINAL.md) · [Reproducción y preflight](docs/REPRODUCCION.md).

![Comparativa de modelos en validación L1 y L2](results/figures/validation_models_comparison.png)
![Extensión multimodal en validación](results/figures/extension_modality_comparison_val.png)
![Mejores y peores clases en validación con DistilBERT](results/figures/finetuning_l2_per_class_val.png)

## Evaluación final en `test` (`4.795` proyectos)

### Resultados en Nivel 2 (39 categorías) y Nivel 1 directo (6 raíces)

| Modelo L2 (`39` clases) | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| **DistilBERT fine-tuning** (`finetuning_l2`) | **0,4589** | **0,5796** |
| **TF-IDF + LR** (`tfidf_lr_l2` / `extension_text_l2`) | **0,4148** | **0,5320** |
| **Extensión: Texto + metadatos** (`extension_combined_l2`) | **0,4098** | **0,5285** |
| **TF-IDF + MLP** (`mlp_tfidf_l2`) | **0,3897** | **0,4953** |
| **Word2Vec + MLP** (`mlp_w2v_l2`, 200d) | **0,3490** | **0,4655** |
| **DistilBERT congelado + MLP** (`mlp_context_l2`) | **0,3286** | **0,4453** |
| **Word2Vec + LR** (`w2v_lr_l2`) | **0,3052** | **0,4503** |
| **DistilBERT congelado + LR** (`context_lr_l2`) | **0,3037** | **0,4548** |
| **Extensión: Solo metadatos** (`extension_metadata_l2`) | **0,0536** | **0,1798** |
| **Baseline mayoritario** (`baseline_l2`) | **0,0050** | **0,1084** |

| Modelo L1 directo (`6` raíces) | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| **DistilBERT fine-tuning** (`finetuning_l1`) | **0,6775** | **0,7176** |
| **TF-IDF + LR** (`tfidf_lr_l1`) | **0,6380** | **0,6809** |
| **Word2Vec + LR** (`w2v_lr_l1`) | **0,5711** | **0,6425** |
| **DistilBERT congelado + LR** (`context_lr_l1`) | **0,5544** | **0,6279** |
| **Baseline mayoritario** (`baseline_l1`) | **0,0938** | **0,3914** |

### Comparaciones pareadas (bootstrap por grupos, `4.793` grupos, `2.000` réplicas, `seed=42`)

| Comparación | $\Delta$ Macro-F1 | IC 95 % | Conclusión |
| --- | ---: | --- | --- |
| `finetuning_l2` − `extension_text_l2` (TF-IDF + LR) | `+0,0442` | `[+0,0170, +0,0675]` | Mejora estadísticamente significativa |
| `finetuning_l1` − `tfidf_lr_l1` | `+0,0396` | `[+0,0204, +0,0585]` | Mejora estadísticamente significativa |
| `extension_combined_l2` − `extension_text_l2` | `−0,0049` | `[−0,0265, +0,0164]` | Incluye cero; sin evidencia de mejora |

### Análisis de errores e incertidumbre en `test`

- **Etiquetas alternativas:** de los `4.795` proyectos de `test`, `3.259` tienen múltiples categorías EuroSciVoc L2 anotadas. En `finetuning_l2` (`2.779` aciertos oficiales, `2.016` errores), **`1.089` errores (`54,02 %`) predicen otra categoría L2 válida anotada en ese mismo proyecto**; contando cualquier etiqueta anotada del proyecto, la coincidencia alcanza el **`80,67 %`** (`results/tables/finetuning_l2_test_alternative_labels.csv`).
- **Confusiones principales:** se concentran entre áreas fronterizas o interdisciplinares (`biological sciences` → `basic medicine` con `39` errores; `computer and information sciences` → `electrical/electronic/information engineering` con `37`; `basic medicine` → `clinical medicine` con `26`; `environmental engineering` → `chemical sciences` con `23`).
- **Clases minoritarias:** en `test`, las clases `41` (`other medical sciences`, soporte `1`), `71` (`environmental biotechnology`, soporte `4`) y `79` (`agricultural biotechnology`, soporte `5`) obtienen F1 `0,0000`, reflejando alta incertidumbre por soporte mínimo; en contraste, `medical biotechnology` (`0,7273`), `clinical medicine` (`0,6756`), `mathematics` (`0,6618`) y `social geography` (`0,6613`) superan `0,66` F1.

![Evaluación final en test L1 y L2](results/figures/test_models_comparison.png)
![Extensión multimodal en test](results/figures/test_extension_comparison.png)

### Regeneración automática de tablas, figuras y verificación de contexto

```bash
python -m src.report_artifacts
python -m src.infer_context_test --partition val
```

Los cuadernos integrados del proyecto son `notebooks/01_datos.ipynb`, `notebooks/02_representaciones_modelos.ipynb`, `notebooks/03_finetuning.ipynb` y `notebooks/04_evaluacion_extension.ipynb`.

## Reconocimiento de fuentes y asistencia de IA

- **Implementación inicial (Fase 1):** asistencia de Codex revisada, ejecutada y validada sobre datos reales por Darío y el equipo (PR #1).
- **Sandra:** utilizó **Claude** como apoyo en la implementación de T05–T07, el cuaderno 02 y la preparación de revisiones.
- **Luis:** utilizó **Antigravity (Gemini)** como apoyo en la implementación del EDA, contexto congelado, extensión, cuaderno 04, revisión de MLP e integración documental.
- **Darío:** utilizó **ChatGPT** como apoyo en la redacción de documentación y seguimiento.
- **Héctor:** pendiente de registrar su herramienta de apoyo al cierre final.
