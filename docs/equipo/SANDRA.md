# Hoja individual — Sandra

## Tu responsabilidad

Preprocesamiento del texto, TF-IDF, Word2Vec,
regresión logística y baseline.

## Qué parte ya preparada te corresponde

Cuando incorporemos la base:
- Revisar tests/test_data.py y los casos de etiquetado.
- Comprender src/data.py y el contrato de prepared_df.
- Utilizar los nombres y parámetros iniciales de la guía.

No están implementados todavía TF-IDF, Word2Vec ni LR.

## Primeros pasos

1. Leer enunciado y guía.
2. Revisar la primera PR de Darío.
3. Aceptar invitación y clonar el repositorio.
4. Ejecutar las pruebas cuando esté incorporado el código.
5. Revisar con Darío las etiquetas y auditorías reales.
6. Esperar a la partición común antes de ajustar vocabularios.

## Ruta individual

1. Fase 2: baseline con clase mayoritaria calculada solo en train.
   Evaluar en validación.
2. Fase 3: limpieza, TF-IDF y regresión logística.
3. Fase 4: Word2Vec, media de tokens, OOV y escalado.
4. Ayudar a Luis a usar la misma LR con contexto.
5. Preparar los controles L1 de las familias LR seleccionadas.
6. Escribir metodología y discusión de tus resultados.

Integras notebooks/02_representaciones_modelos.ipynb,
recibiendo aportaciones de Héctor y Luis.

## Material docente

- Text_Vectorization_I.pdf, páginas 6–9 y 21–26.
- Text_Vectorization_II.pdf, páginas 8–15.
- logreg_v2.pdf, páginas 23–30.
- python_review_advanced.pdf, páginas 3–13.

Las prácticas de vectorización mencionadas en diapositivas no
están adjuntas. No afirmar que se reutilizó su código.

## Controles esenciales

- Ajustar vocabulario e IDF solo con train.
- Entrenar Word2Vec solo con train.
- Ajustar escaladores solo con train.
- Mantener TF-IDF disperso.
- Contar OOV y documentos sin tokens útiles.
- No eliminar proyectos de una representación aislada.
- Alinear matrices e IDs.
- Seleccionar por macro-F1 de validación.
- Guardar búsquedas, configuración y costes.

Presupuesto inicial:
- TF-IDF + LR: 12 configuraciones.
- Word2Vec + LR: 6.
- Contexto + LR: 6, coordinado con Luis.

Son propuestas iniciales, no hiperparámetros óptimos demostrados.

## Revisiones

Darío revisa baseline y TF-IDF.
Héctor revisa Word2Vec.

Tú revisas etiquetas y fine-tuning.

## Defensa

Debes explicar:
- Representación frente a clasificador.
- Qué aprende IDF y por qué solo usa train.
- Qué pierde la media de Word2Vec.
- Por qué hay OOV incluso entrenando con el corpus.
- Por qué macro-F1 y cómo se elige C sin test.