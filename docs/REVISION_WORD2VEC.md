# Revisión de T07 tras la PR #8

## Cambios y alcance

- Word2Vec conserva su entrenamiento exclusivo con train y reutiliza el
  protocolo numérico de la LR de T06: tolerancia 1e-6, máximo de 5000
  iteraciones y un hilo durante ajuste y predicción.
- Ambos modelos registran huellas comparables por train y val que incluyen
  ID, etiqueta L2, resumen y tokens. Se distingue contenido canónico y orden
  efectivo; el comparador exige ambos iguales.
- T07 verifica accuracy y macro-F1 con el evaluador común, alineado por ID,
  antes de escribir resultados definitivos.
- Las tablas y manifiestos existentes son históricos: no corresponden a
  una ejecución de este código. No se han regenerado ni se presentan como
  resultados nuevos. La huella de entrada antigua de T06 (3426f30d...) y
  T07 (1f29b702...) difiere; puede deberse al orden u otros cambios de
  entrada. El manifiesto antiguo T07 tampoco registra train_tokens_sha256.

## Cargar el modelo desde otro programa

El comando de T07 guarda el modelo en `artifacts/word2vec/v2/w2v_train.model`.
La primera ejecución con esta versión lo entrena con los tokens de train.
Para compartirlo, copiar la carpeta v2 completa, incluidos los archivos de matrices
que Gensim pueda guardar junto al modelo. Desde otro proceso con el repositorio
y las dependencias disponibles:

```python
from gensim.models import Word2Vec

model = Word2Vec.load("artifacts/word2vec/v2/w2v_train.model")
```

## Comprobaciones pendientes con los datos locales

Desde la raíz, en el entorno de referencia, con la partición validada y
el modelo spaCy instalado:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.tfidf_lr --force
python -m src.word2vec_lr --force
python -m src.model_provenance results/runs/tfidf_lr_run.json results/runs/w2v_lr_run.json
python -m src.evaluate_validation results/predictions/tfidf_lr_val.csv
python -m src.evaluate_validation results/predictions/w2v_lr_val.csv
```

Si las huellas no coinciden, revisar primero partición, orden de IDs,
resúmenes y tokens; no dar por cerrada la comparación. Contrastar las
métricas con los manifiestos y registrar las nuevas tablas agregadas.
Realizar después la comparación mediante bootstrap pareado por grupos
sobre las predicciones locales. No subir predicciones, datos ni modelos
a Git y no evaluar test.

La revisión de código y las pruebas sintéticas añadidas no sustituyen
la reproducción con los Excel originales. Solicitar a Héctor que
compruebe este protocolo antes de integrar en main.
