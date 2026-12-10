# Modelos clásicos: metodología y discusión para el informe final

Texto de integración de las aportaciones de Sandra (T05–T07), preparado por Darío con asistencia de ChatGPT. Revisar autoría y contribuciones reales con el equipo. Cifras históricas exclusivamente de **validación**; no se ha consultado test.

## Baseline y protocolo común

El objetivo es clasificar cada resumen de proyecto en su primera categoría EuroSciVoc válida de nivel 2 (39 clases) y, como control, entrenar clasificadores directos de nivel 1 (6 raíces). Se utiliza la partición común de 22.388 proyectos de entrenamiento, 4.799 de validación y 4.795 de test, con semilla 42 y agrupación de resúmenes duplicados. Se ajustan las representaciones y los clasificadores exclusivamente con train; se seleccionan hiperparámetros por macro-F1 en validación. Test se reserva para las configuraciones fijadas antes de consultar sus resultados.

El baseline predice siempre la clase más frecuente en train, independientemente del texto. Se calcula por separado para cada nivel. Si hay empate, se selecciona el código menor conforme al orden de códigos numéricos de texto. Esta referencia es especialmente útil en un problema desbalanceado: una accuracy superior a cero no implica que el modelo reconozca las clases minoritarias. El macro-F1 pondera todas las clases por igual y penaliza la predicción exclusiva de la clase mayoritaria.

## Preprocesamiento y TF-IDF (T06)

Se procesa el resumen con spaCy (`en_core_web_sm`): se conservan tokens alfabéticos de al menos tres caracteres, que no sean stopwords, y se representan mediante su lema en minúsculas. Se aplica la misma transformación por documento en todas las particiones. La lematización no aprende estadísticas de este corpus; el vocabulario, los filtros por frecuencia documental y el IDF sí se ajustan solo con train. Se conserva la alineación por `projectID` y la representación dispersa.

TF-IDF pondera la frecuencia de términos en un documento mediante la frecuencia documental inversa, reduciendo el peso de los términos demasiado comunes. Se emplean `min_df=5`, `max_df=0.5` y frecuencia sublineal (`sublinear_tf=True`). Se comparan unigramas y unigramas más bigramas; la segunda variante incorpora información local de secuencias de dos palabras, a cambio de aumentar dimensionalidad y dispersión.

Sobre esta representación se ajusta la regresión logística multiclase de scikit-learn, con penalización L2 por defecto, semilla 42, tolerancia `1e-6`, máximo 5.000 iteraciones y un hilo de cálculo. La rejilla es el producto de dos tipos de n-gramas, dos esquemas de pesos de clase (sin ponderar o `balanced`) y C en {1, 10, 100}: 12 configuraciones por nivel. C controla inversamente la intensidad de la regularización; una C mayor permite un ajuste menos regularizado. `balanced` da mayor peso a las clases menos frecuentes según sus frecuencias de entrenamiento.

En L1 y L2 gana la configuración de unigramas y bigramas, C=10 y pesos balanceados. El vocabulario pasa de 16.968 unigramas a 111.104 características al incluir bigramas. En L2, la configuración con C=100 y pesos balanceados alcanza accuracy 0,5353, pero macro-F1 0,3930, por debajo del 0,3980 de C=10. Por ello se selecciona C=10: no se maximiza accuracy a costa del criterio previamente fijado.

## Word2Vec (T07)

Word2Vec aprende vectores densos de palabras a partir de sus contextos. Se entrena con Gensim únicamente sobre los tokens de train, con arquitectura skip-gram, 200 dimensiones, ventana de 5, frecuencia mínima 5, 10 épocas, semilla 42, un trabajador y función hash estable en la implementación reproducible. El vector de un documento es la media de los embeddings de sus tokens presentes en el vocabulario. Los tokens fuera de vocabulario (OOV) se ignoran; un resumen sin ningún token conocido recibe un vector cero. No se eliminan proyectos.

El vocabulario histórico contiene 22.822 palabras. La cobertura registrada es:

| Partición | Tokens | Tokens OOV | Tasa OOV | Documentos sin tokens conocidos |
|---|---:|---:|---:|---:|
| Train | 3.500.383 | 90.805 | 2,59 % | 1 |
| Validación | 750.004 | 26.639 | 3,55 % | 0 |

El OOV en train se explica por la frecuencia mínima de Word2Vec; en validación también aparecen términos que el modelo no vio durante el entrenamiento. Se aplica StandardScaler a los vectores densos, ajustado únicamente con train dentro del pipeline de regresión logística. La búsqueda compara C en {0,01; 0,1; 1} con o sin pesos balanceados, es decir, seis configuraciones por nivel. Gana C=1 sin pesos en L2 y C=0,1 sin pesos en L1. En L2, C=0,1 sin pesos obtuvo 0,3020 frente a 0,3030 de C=1; la diferencia puntual es pequeña y no demuestra una ventaja estadísticamente significativa.

La media conserva parte de la información semántica aprendida, pero pierde el orden de las palabras y puede diluir términos técnicos poco frecuentes que son informativos para la categoría. Esta es una explicación plausible, no una causa demostrada, del menor rendimiento de Word2Vec en esta comparación.

## Resultados de validación

| Representación y clasificador | Macro-F1 L2 | Accuracy L2 | Macro-F1 L1 | Accuracy L1 |
|---|---:|---:|---:|---:|
| Baseline mayoritario | 0,0050 | 0,1081 | 0,0938 | 0,3913 |
| TF-IDF + LR | 0,3980 | 0,5295 | 0,6333 | 0,6791 |
| Word2Vec + LR | 0,3030 | 0,4545 | 0,5644 | 0,6443 |

La accuracy L2 del baseline se obtiene de la tabla de soporte publicada: biological sciences (código 49), 2.425 proyectos en train y 519 en validación. Así, accuracy = 519/4.799 = 0,108148 y macro-F1 = [2p/(1+p)]/39 = 0,005005, con p = 519/4.799. En L1 la raíz mayoritaria es natural sciences (23), con 8.768 proyectos en train y 1.878 en validación; accuracy = 1.878/4.799 = 0,391332 y macro-F1 = 0,093755. Los soportes, no las predicciones de test, son la fuente de estas cifras. La diferencia descriptiva TF-IDF menos Word2Vec es de 0,0950 en L2 y 0,0689 en L1. Con las representaciones y búsquedas estudiadas, TF-IDF obtiene mayor macro-F1 en ambos niveles. La clasificación L1 obtiene mejores métricas, de forma consistente con un objetivo más agregado; no comparar directamente las métricas de los dos niveles como si tuvieran la misma dificultad.

Al utilizar el mismo tipo de clasificador se reduce una fuente de variación, aunque cada representación tiene su propia rejilla, escalado y dimensionalidad. No se concluye que TF-IDF sea universalmente superior a Word2Vec. La hipótesis de que los términos especializados y bigramas distinguen temas científicos es compatible con los resultados, pero no se ha aislado causalmente. La media Word2Vec de 200 dimensiones de esta LR no es idéntica a la representación de 300 dimensiones utilizada por la MLP; esa comparación cambia también la representación.

### Reproducibilidad y límites

Durante la revisión de TF-IDF se observaron diferencias numéricas entre entornos, incluida la selección de C=10 o C=100 bajo otros límites de hilos y tolerancia. Se acordó el protocolo de un hilo, tolerancia 1e-6 y 5.000 iteraciones. El registro histórico de Sandra para L2 es 0,3980; la ejecución de Darío que se usa como referencia textual de la extensión obtuvo 0,398568. Se mantienen separadas, incluso si comparten hiperparámetros. La comparación estadística preacordada con fine-tuning L2 utiliza la referencia de extensión.

La huella de entrada del Word2Vec L2 histórico difiere de la de TF-IDF, y su manifiesto no contiene el hash de tokens de train del esquema actual. Esto limita lo que puede afirmarse sobre identidad exacta de entradas históricas. El Word2Vec L1 sí incorpora procedencia de esquema 2. La inferencia clásica de #32 valida la partición y las métricas, y verifica coincidencia exacta cuando dispone del CSV original. Darío ha comunicado que sus comprobaciones locales de la #32 han salido correctamente; conservar la evidencia privada y no confundirlo con una recarga demostrada del artefacto histórico si no se verificó el CSV exacto.

## Fuentes y reproducción

- [Preprocesamiento](../src/preprocessing.py), [baseline](../src/baseline.py), [TF-IDF](../src/tfidf_lr.py), [Word2Vec](../src/word2vec_lr.py), [inferencia fija](../src/infer_classical_test.py).
- Manifiestos: [TF-IDF L2](../results/runs/tfidf_lr_run.json), [TF-IDF L1](../results/runs/tfidf_lr_l1_run.json), [Word2Vec L2](../results/runs/w2v_lr_run.json), [Word2Vec L1](../results/runs/w2v_lr_l1_run.json).
- Búsquedas: [TF-IDF L2](../results/tables/tfidf_lr_validation_search.csv), [TF-IDF L1](../results/tables/tfidf_lr_l1_validation_search.csv), [Word2Vec L2](../results/tables/w2v_lr_validation_search.csv), [Word2Vec L1](../results/tables/w2v_lr_l1_validation_search.csv).
- [Soporte por clase y partición](../results/tables/class_support_by_split.csv), [distribución L1 train](../results/tables/train_class_distribution_l1.csv) y [notebook 02](../notebooks/02_representaciones_modelos.ipynb) (cálculo del baseline).
- [OOV L2](../results/tables/w2v_oov_by_split.csv), [OOV L1](../results/tables/w2v_l1_oov_by_split.csv), [revisión TF-IDF](REVISION_TFIDF.md), [revisión Word2Vec](REVISION_WORD2VEC.md).
- [PR #5](https://github.com/100451488/cordis-h2020/pull/5), [PR #6](https://github.com/100451488/cordis-h2020/pull/6), [PR #8](https://github.com/100451488/cordis-h2020/pull/8), [PR #27](https://github.com/100451488/cordis-h2020/pull/27), [PR #32](https://github.com/100451488/cordis-h2020/pull/32).

Desde el repositorio y el entorno de referencia, con datos preparados y particiones verificadas:

```bash
python -m pytest tests/test_classical_inference.py -v
python -m src.infer_classical_test --partition val --output-dir results/predictions/audit_clasicos
```

La inferencia sobre test solo se realiza después de aprobar #27, con `--partition test --confirm-frozen`; no repetir búsquedas ni ajustar hiperparámetros. Los seis CSV y sus hashes se entregan a Darío por el canal privado, no se suben a Git.

## Preparación de la defensa (Sandra)

**Diapositiva 1. Representaciones y baseline.** Explicar por qué el baseline es necesario ante el desbalance, cómo se limpia el resumen, qué aporta TF-IDF y qué pierde una media de Word2Vec. Destacar que el vocabulario, IDF, embeddings y escalado aprenden solo de train.

**Diapositiva 2. Comparación de resultados.** Tabla de macro-F1 de validación L1/L2, TF-IDF con C=10 balanced, Word2Vec sin pesos. Explicar por qué la mayor accuracy L2 de C=100 no determina la selección. Presentar OOV y dimensión de la representación. Incorporar resultados de test una vez calculados y distinguirlos visualmente.

**Preguntas que debe poder responder:**
- ¿Por qué no ajustar IDF con todos los proyectos? Porque se aprenderían frecuencias del conjunto reservado.
- ¿Por qué Word2Vec tiene OOV en train? Por min_count y el vocabulario aprendido; palabras raras no se incorporan.
- ¿Qué significa C? Inverso de la fuerza de regularización.
- ¿Por qué macro-F1? Para dar el mismo peso a cada clase y no ocultar errores de clases minoritarias.
- ¿Por qué no afirmar que TF-IDF siempre es mejor? La conclusión solo se aplica a los experimentos fijados.
- ¿Qué se hace si no coinciden los resultados históricos? Auditar procedencia, entorno y validación; registrar la decisión antes de test, sin elegir la reproducción según sus métricas de test.

## Comparación de representaciones con regresión logística (contexto de la aportación)

Para el informe global, las tres representaciones se comparan sobre el mismo objetivo, la misma división y el mismo tipo de clasificador. El contexto congelado es la aportación de Luis; se incluye únicamente para situar los modelos clásicos.

| Representación | Macro-F1 L2 | Macro-F1 L1 |
|---|---:|---:|
| TF-IDF | 0,3980 | 0,6333 |
| Word2Vec | 0,3030 | 0,5644 |
| DistilBERT congelado | 0,3001 | 0,5816 |

TF-IDF lidera ambos controles de validación. Word2Vec y contexto congelado cambian de orden entre niveles; en L2 la diferencia puntual es de 0,0029, insuficiente para afirmar una ventaja estadísticamente estable sin una comparación específica. En L1 el contexto supera a Word2Vec en 0,0172. Esta tabla no atribuye a Sandra el desarrollo contextual ni convierte la clasificación L1 en una proyección L2. Fuentes: [contexto L2](../results/runs/context_lr_run.json), [contexto L1](../results/runs/context_lr_l1_run.json) y manifiestos clásicos.

## Cierre operativo para el equipo

- Darío asumió las configuraciones finales y el script de inferencia clásica de #32; esa PR está fusionada. Las comprobaciones de validación fueron comunicadas como satisfactorias por Darío; no se ha verificado aquí la salida exacta de su terminal.
- La PR #33, también fusionada, define el evaluador global y el contrato de archivos en `docs/EVALUACION_FINAL.md`. El productor clásico debe generar los seis CSV una vez autorizado test, y conservar sus hashes y el manifiesto privado. TF-IDF L1 es un único productor; la referencia de extensión L2 se mantiene separada.
- La contribución de Sandra debe describir su implementación original de T05–T07 y el notebook 02, no atribuirle la inferencia posterior de Darío ni los controles que hicieron otros compañeros. Sandra revisará la redacción y su parte de defensa.
- Luis puede incorporar las secciones anteriores y sus referencias al README sin esperar a test. Reservar la discusión de test para las cifras reales; evitar duplicar texto de metodología común.

**Pendiente de cierre:** Luis integra estas secciones en README junto a la comparación de contexto congelado, redes neuronales, extensión y resultados finales. Sandra revisa la redacción, sus contribuciones y las dos diapositivas. No insertar métricas ficticias de test.
