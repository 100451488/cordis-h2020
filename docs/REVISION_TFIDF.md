# Revisión de reproducibilidad de TF-IDF y regresión logística

La búsqueda compara 12 configuraciones y selecciona por macro-F1 de
validación. Los resultados siguientes corresponden a validación.

## Ejecuciones observadas

| Ejecución | Mejor configuración | Macro-F1 | Accuracy |
| --- | --- | ---: | ---: |
| Sandra, protocolo original | Bigramas, balanced, C=10 | 0,3991 | 0,5291 |
| Darío, protocolo original | Bigramas, balanced, C=100 | 0,4013 | 0,5322 |
| Darío, un hilo, tol=1e-6, max_iter=5000 | Bigramas, balanced, C=10 | 0,3986 | 0,5295 |

La ejecución de Darío con un hilo y tolerancia 1e-6 fue una comprobación
temporal de las 12 configuraciones. No modificó los parámetros del código
ni las tablas originales de Sandra.

En las pruebas de Darío, la selección entre C=10 y C=100 varió al
cambiar el límite de hilos y la tolerancia. La causa de la diferencia
entre ordenadores sigue pendiente de comprobar.

## Procedencia comprobada en el ordenador de Darío

- Partición canónica: ead4a3403dd956317f73ea7031b5341cd8b91f8d58b0a7b54d736ef6f98f7460
- Python 3.12.16, NumPy 2.5.4, pandas 3.1.0, SciPy 1.18.1 y scikit-learn 1.9.1.
- spaCy 3.8.18 y en_core_web_sm 3.8.0.
- Huella de tokens de train: 4911bac19cfecfa01d44a14fb02267895f99841e7fb17faf3b6d9f13b4ee2656
- Huella de tokens de validación: ff9f85ffed531405c0207aaa6c2be50baec874111cfafd29f44705c081071dde

Queda pendiente comparar la partición y los tokens con Sandra y acordar
qué ejecución y configuración se utilizarán como referencia del equipo.

## Comparación de las tres representaciones sobre las seis raíces

Entrenar la regresión logística con las etiquetas L1 y la partición común.
Cada representación usa su propia rejilla de L2 y selecciona por macro-F1
sobre los mismos proyectos de validación. El control TF-IDF ya dispone de
tablas agregadas. Para generar los otros dos controles desde la raíz:

```bash
python -m src.word2vec_lr --level 1
python -m src.evaluate_validation results/predictions/w2v_lr_l1_val.csv --level 1
python -m src.context_lr --level 1
python -m src.evaluate_validation results/predictions/context_lr_l1_val.csv --level 1
```

La primera extracción contextual requiere PyTorch, Transformers y acceso al
modelo DistilBERT. La caché v2 comprueba los IDs, los textos y el orden de
cada partición. Puede reutilizarse al cambiar de nivel. Los archivos previos
se conservan en su ruta original. Para ordenar las representaciones dentro
de cada nivel, usar el macro-F1 de la fila ganadora de cada búsqueda. Las
predicciones por proyecto se conservan en local.
