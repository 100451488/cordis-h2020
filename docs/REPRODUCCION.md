# Reproducción y comprobación final

Este documento complementa [PARTICIONES.md](PARTICIONES.md) y [EVALUACION_FINAL.md](EVALUACION_FINAL.md). No sustituye el acuerdo #27, ni constituye una ejecución de test.

## 1. Entornos y preparación

El entorno local de referencia se registró con Python 3.12.16; sus dependencias están en requirements.txt. Crear un entorno separado, instalar y ejecutar pip check:

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pip check
python -m pytest tests/ -v
```

Para los modelos neuronales/contextuales se necesitan además Transformers y PyTorch. Las versiones **registradas en los manifiestos históricos** difieren por entorno:

| Ejecución | Python | PyTorch | Transformers |
|---|---|---|---|
| Contexto congelado L2 | 3.14.7 | 2.11.0+cu128 | 5.26.0 |
| Fine-tuning L1/L2 | 3.13.16 | 2.14.1+cu130 | 5.24.0 |

Fuentes: [contexto](../results/runs/context_lr_run.json), [fine-tuning L2](../results/runs/finetuning_run.json), [fine-tuning L1](../results/runs/finetuning_l1_run.json). Las versiones describen los registros, no una instalación común comprobada. No actualizar el entorno histórico durante el cierre. Los productores deben confirmar sus versiones actuales y usar sus entornos ya auditados. No forzar en un único entorno versiones CUDA diferentes.

Para una reproducción contextual en entorno separado se puede instalar la versión registrada con `python -m pip install transformers==5.26.0`; para el entorno de fine-tuning, la versión registrada es `transformers==5.24.0`. La compatibilidad con el hardware y resto de dependencias debe comprobarse por el productor. El paquete transformers se añade como dependencia explícita de los modelos neuronales en requirements.txt; la versión exacta se determina por el entorno registrado.

En clon limpio, colocar las copias originales de los Excel en data/raw/ y seguir los pasos de PARTICIONES.md. No regenerar artefactos en una copia de trabajo que ya contiene la preparación histórica. No editar config.json ahora: el apartado planned_not_implemented tiene un nombre histórico desactualizado, pero el fichero completo se valida contra manifiestos. La implementación real y el contrato están documentados en código y en EVALUACION_FINAL.md.

## 2. Antes de abrir test

```bash
python -m pytest tests/test_final_readiness.py -v
python -m src.check_final_readiness
python -m src.check_split_identity --expected ead4a3403dd956317f73ea7031b5341cd8b91f8d58b0a7b54d736ef6f98f7460
```

El inventario comprueba solo la existencia de nombres de archivo. No abre predicciones ni datos y no afirma que el contenido de un archivo presente sea correcto. Es normal que indique 0/16 antes de recibir predicciones autorizadas. No generar archivos ficticios para completar el inventario.

## 3. Recibir predicciones y procedencia (solo después del acuerdo)

Cada productor aporta los CSV privados con los nombres de EVALUACION_FINAL.md y la evidencia de sus auditorías de validación. Sandra/Darío (clásicos) entregan además el JSON privado audit_*_test.json generado por infer_classical_test. El recopilador lo convierte automáticamente al contrato del evaluador.

Luis entrega cinco registros de procedencia en un JSON privado (por ejemplo luis_provenance.json), con las claves context_lr_l1, context_lr_l2, extension_text_l2, extension_metadata_l2 y extension_combined_l2.

Héctor entrega cinco registros (por ejemplo hector_provenance.json), con las claves mlp_tfidf_l2, mlp_w2v_l2, mlp_context_l2, finetuning_l1 y finetuning_l2. Cada registro contiene inference_commit (40 caracteres), prediction_sha256 (64 caracteres) y, para MLP/fine-tuning, checkpoint_sha256. Incluir validation_reference_sha256 cuando se verificó la referencia original. Registrar también la evidencia de configuración, entorno y validación en los manifiestos de productor; el recopilador no puede demostrar por sí solo que los hashes declarados correspondan a un checkpoint histórico.

Los hashes se calculan **en origen** antes de transferir los CSV. No calcular un hash nuevo de un CSV recibido para hacer pasar una discrepancia. No incluir rutas privadas, IDs, texto, ni pesos en Git.

Ejemplo de uso (sustituir RUTA_AUDIT_CLASICO por el nombre real):

```bash
python -m src.collect_final_provenance --confirm-frozen --classical-audit RUTA_AUDIT_CLASICO --fragment results/predictions/luis_provenance.json --fragment results/predictions/hector_provenance.json
```

El recopilador admite varios --fragment y --classical-audit si la producción se reparte. Rechaza productores duplicados, faltantes, claves adicionales, hashes incompatibles y falta de hash de checkpoint para redes. No sobrescribe final_provenance.json. No inventa datos ausentes.

## 4. Preflight completo (solo después del acuerdo)

Sustituir SHA_ACUERDO por el commit real del acuerdo aprobado, presente en el historial del checkout:

```bash
python -m src.check_final_readiness --verify --confirm-frozen --decision-commit SHA_ACUERDO
```

Verifica el conjunto de 4.795 IDs exactos por archivo, códigos válidos del nivel, columnas, ausencia de duplicados, huella común y hashes de procedencia. No compara predicciones con etiquetas reales ni calcula métricas. La comprobación de ancestro Git y la confirmación explícita no sustituyen la aprobación humana de #27 ni garantizan que un productor no haya utilizado test para seleccionar. La validación de los manifiestos y auditorías sigue siendo responsabilidad del equipo.

Cuando aparezca PREFLIGHT_OK y el equipo haya autorizado la evaluación:

```bash
python -m src.run_final_test_evaluation --confirm-frozen --decision-commit SHA_ACUERDO --provenance-json results/predictions/final_provenance.json
```

No ejecutar con salidas oficiales ya existentes. Publicar solo resultados agregados, revisar tablas y figuras con Luis y conservar el manifiesto final. No modificar modelos después de consultar métricas de test.

## 5. Comprobación antes de entregar

Revisar git status y git diff --stat; verificar que no hay Excel, datos preparados, predicciones individuales o checkpoints versionados. Comprobar enlaces y figuras visibles en GitHub, declaración real de contribuciones y asistencia empleada. La prueba de instalación en un clon limpio debe realizarse y documentarse, no darse por hecha por este documento.
