# Hoja individual — Héctor

## Tu responsabilidad

Red densa PyTorch, bucle de entrenamiento y fine-tuning
del Transformer con apoyo de Luis.

## Qué parte ya preparada te corresponde

Cuando incorporemos la base:
- tests/test_phase1.py: pruebas de integración.
- requirements.txt: entorno mínimo de fase 1.
- Registros de comprobaciones como evidencia previa.

No hay todavía red, entrenamiento ni checkpoints.
Las dependencias de modelos se añadirán en sus fases.

## Primeros pasos

1. Leer enunciado y guía completos.
2. Estudiar DL2 antes de adaptar la red.
3. Clonar el repositorio de Darío.
4. Comprobar instalación y pruebas.
5. Revisar la partición de Darío.
6. Coordinar con Luis disponibilidad de GPU.
7. Esperar las representaciones alineadas antes de entrenar.

Comprobar el entorno no equivale a ejecutar ahora todos los modelos.

## Ruta individual

1. Fase 5: adaptar DL2 a clasificación multiclase.
2. Comparar la MLP con las tres representaciones.
3. Fase 6: realizar fine-tuning con Luis.
4. Reentrenar controles L1 de las familias MLP seleccionadas.
5. Repetir fine-tuning L1 si corresponde según la guía.
6. Documentar curvas, arquitectura, parámetros y costes.

Integras notebooks/03_finetuning.ipynb.
Coordinas src/models.py con Sandra sobre su versión ya integrada.

## Material docente

- DL2_DeepNetworks_PyTorch.ipynb, apartados 2.4–3.3.
- Deep_Learning.pdf, páginas 13–15 y 27–42.
- Optimization.pdf, páginas 10–17.
- DL3, apartado 5, como referencia de transferencia.

No copiar el uso de test para seleccionar modelos de las prácticas:
esa función corresponde a validación.

## Controles esenciales

- Conservar nombres compatibles, incluida la lógica de train_net.
- Etiquetas enteras consecutivas de tipo torch.long.
- Salida de logits con una columna por clase.
- CrossEntropyLoss sin softmax previo.
- No aplicar argmax a etiquetas enteras.
- Calcular macro-F1 sobre toda validación, no promediar lotes.
- Copiar y restaurar el mejor estado.
- Evaluar con eval y sin gradientes.
- Densificar TF-IDF solo por minibatch.
- Separar pruebas cortas y entrenamientos completos.

Para fine-tuning:
- Comprobar que el encoder recibe actualizaciones.
- Entrenar solo la cabeza no cumple el requisito.
- Seleccionar épocas/checkpoints con validación.
- Registrar modelo, revisión, GPU, tiempos y configuración.

## Revisiones

Luis revisa MLP.
Sandra revisa fine-tuning.

Tú revisas particiones y representaciones densas.

## Defensa

Debes explicar logits, entropía cruzada, dropout, train/eval,
paciencia, checkpoint y diferencia entre congelación y fine-tuning.
Un resultado negativo correcto también se documenta.