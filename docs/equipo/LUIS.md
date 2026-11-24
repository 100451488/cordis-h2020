# Hoja individual — Luis

## Tu responsabilidad

Embeddings contextuales congelados, metadatos,
extensión e integración documental.

Apoyas a Héctor en tokenizer, GPU, lotes y guardado del fine-tuning.

## Qué parte ya preparada te corresponde

Cuando incorporemos la base:
- tests/check_notebook.py: ejecución sintética del notebook.
- README.md y organización del informe.
- docs/MATERIALES.md.
- Evidencia previa de ejecución del notebook.

No están implementados todavía contexto congelado ni metadatos.

## Primeros pasos

1. Leer enunciado y guía.
2. Clonar el repositorio de Darío.
3. Ejecutar la comprobación del notebook cuando exista su código.
4. Revisar que el informe distingue resultados reales y previstos.
5. Coordinar recursos de GPU con Héctor.
6. Tras la partición común, aportar exploración.
7. Al llegar a fase 4, implementar contexto congelado.

Darío integra el notebook de datos; acuerda con él tus celdas.
Sandra integra el notebook de representaciones.

## Ruta individual

1. Fase 2: figuras y explicación exploratoria.
2. Fase 4: encoder congelado y LR coordinada con Sandra.
3. Fases 5–6: revisar MLP y apoyar fine-tuning.
4. Fase 7: texto, metadatos y combinación.
5. Integrar notebooks/04_evaluacion_extension.ipynb.
6. Integrar formato, figuras y enlaces del README.

Cada autor redacta su metodología y resultados.
No tienes que escribir el informe de todos.

## Material docente

- Text_Vectorization_II.pdf, páginas 35–42.
- DL3, apartado 5.
- Material de clasificación, validación y evaluación pertinente.

Antes de usar el Transformer, comprobar su ficha oficial,
configuración, tokenizer y API de la versión instalada.

## Controles de contexto

- Usar summary original.
- Encoder congelado, modo eval y sin gradientes.
- Pooling con máscara, excluyendo tokens especiales.
- Registrar truncamiento y longitud en tokens.
- Guardar IDs, dimensiones, configuración y revisión.
- Ajustar escalador solo con train.
- No sustituir estos vectores por los de un encoder fine-tuned.

## Controles de metadatos

- Coste y contribución UE: revisar negativos antes de log1p.
- Duración: revisar fechas y diferencias negativas.
- País: categorías ausentes y desconocidas bien tratadas.
- countryContr: contar países únicos, incluso con contribución cero.
- Imputación y escalado solo con train.
- No usar etiquetas, topic, convocatorias o títulos como atajos.

Comparar solo texto, solo metadatos y combinación con el mismo
protocolo. Seleccionar todo antes de la evaluación final de test.

## Revisiones

Héctor revisa contexto.
Darío revisa extensión.

Tú revisas MLP y sus controles L1.

## Defensa

Debes explicar pooling, máscaras, tokens frente a palabras,
truncamiento, coste de extracción y aportación de metadatos.

Una asociación de país o presupuesto con una categoría no
demuestra causalidad.