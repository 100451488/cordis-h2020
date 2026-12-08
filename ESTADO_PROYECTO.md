# Estado del proyecto

## Situación al 8 de diciembre de 2026

Los tres controles L1 con regresión logística están integrados (#23) y el
evaluador final de ambos niveles está disponible (#24). Héctor aportó en
la PR #25 la ejecución L1 del ganador de L2. La PR #26 reúne cambios del
MLP y del cuaderno de fine-tuning que siguen en revisión. Las cifras de esta
sección corresponden a los 4.799 proyectos de validación. [Controles L1](https://github.com/100451488/cordis-h2020/pull/23) · [Evaluador final](https://github.com/100451488/cordis-h2020/pull/24) · [Fine-tuning L1](https://github.com/100451488/cordis-h2020/pull/25) · [Reproducibilidad](https://github.com/100451488/cordis-h2020/pull/26)

| Nivel | Orden de representaciones con regresión logística, por macro-F1 | Fine-tuning de DistilBERT, macro-F1 |
| --- | --- | ---: |
| L1 | TF-IDF (0,6333), contexto congelado (0,5816), Word2Vec (0,5644) | 0,6673 |
| L2 | TF-IDF (0,3980), Word2Vec (0,3030), contexto congelado (0,3001) | 0,4745 |

TF-IDF encabeza ambas comparaciones de representaciones. Word2Vec y contexto
congelado intercambian el segundo puesto. En L2 se muestran los valores de los
manifiestos de las ejecuciones de referencia. La distancia entre Word2Vec y
contexto congelado en L2 es de 0,0029 y su incertidumbre queda por cuantificar.
[Ejecuciones de referencia](results/runs/)

En L1, Darío comparó las predicciones de TF-IDF y contexto congelado
sobre los mismos proyectos de validación, alineados por ID. La diferencia de macro-F1 (TF-IDF menos
contexto) fue +0,051722, con IC percentil del 95 % de +0,030784 a +0,072553.
El bootstrap pareado remuestreó 4.793 grupos de resúmenes, con 2.000 réplicas y
semilla 42. El intervalo describe estas dos predicciones sobre validación.
[Comparación de Darío](https://github.com/100451488/cordis-h2020/pull/23)

### Trabajo para la entrega del 11 de diciembre

1. **Darío y equipo.** Registrar el acuerdo sobre los candidatos L1, L2 y
   extensión y los comparadores de test. Comprobar la carga de los
   checkpoints y el orden de clases con predicciones de validación.
   [Propuesta de selección](DECISIONES.md)
2. **Héctor y Sandra.** Completar la revisión de reproducibilidad de la PR
   #26 y comprobar que el código reproduce los niveles y las configuraciones
   que se describen en los manifiestos.
3. **Darío con el equipo.** Con la selección cerrada, calcular las predicciones
   finales, verificarlas por ID y generar métricas globales y por clase,
   matriz de confusión, errores entre raíces e intervalos para las comparaciones
   principales. [Evaluador de test](src/evaluate_test.py)
4. **Luis con el equipo.** Completar el cuaderno 04 de evaluación y extensión
   y el informe en el README o en GitHub Pages. Incorporar curvas, tablas,
   matriz de confusión, interpretación por clase, incertidumbre y limitaciones.
5. **Todo el equipo.** Comprobar la reproducción desde un clon limpio y el
   acceso público al repositorio, y preparar las diapositivas y la declaración
   de contribuciones. Una persona entregará el enlace y los documentos en Aula
   Global antes del 11 de diciembre a las 23:59. [Calendario](README.md#calendario-orientativo)

## Situación al 5 de diciembre de 2026

Darío verificó la huella común y reprodujo con el evaluador del equipo las predicciones L2 de Héctor sobre los 4.799 proyectos de validación. Los resultados completos están en [los manifiestos de ejecución](results/runs/).

| Modelo | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| DistilBERT con fine-tuning | 0,4745 | 0,5893 |
| MLP con TF-IDF | 0,3947 | 0,4918 |
| MLP con Word2Vec | 0,3496 | 0,4561 |
| MLP con DistilBERT congelado | 0,3463 | 0,4436 |

La extensión comparó ocho configuraciones por modalidad. Solo texto obtuvo 0,3986 de macro-F1, solo metadatos 0,0635 y la combinación 0,3893. La diferencia de la combinación frente a solo texto fue −0,009279 y su intervalo del 95 % por grupos abarcó de −0,026882 a +0,008141, compatible con una pérdida o una pequeña mejora. [Comparación de modalidades](results/tables/extension_modality_comparison_val.csv)

El control TF-IDF directo de nivel 1, el evaluador por nivel y las correcciones de procedencia y de carga de Word2Vec están integrados. Para cerrar la selección quedan la comparación de las tres representaciones sobre las seis raíces, el control L1 de la configuración finalmente elegida y el acuerdo del equipo sobre las configuraciones que pasarán a test. Después se realizará la evaluación final y se completarán el informe y la presentación.

## Situación al 30 de noviembre de 2026

Los datos, las etiquetas, la partición, las auditorías y la evaluación común están integrados en main (PR #1–#4). También lo están el baseline L2 de Sandra (#5), TF-IDF + regresión logística (#6) y la exploración de entrenamiento de Luis (#7). El baseline obtuvo macro-F1 0,0050 en validación. Con el protocolo de referencia, Sandra y Darío seleccionaron unigramas y bigramas, pesos balanceados y C=10 para L2. Sandra obtuvo macro-F1 0,3980 y Darío 0,3986, ambos con accuracy 0,5295.

### Control directo L1 y comparación jerárquica de Darío

Darío entrenó TF-IDF + regresión logística directamente sobre seis raíces L1, con 22.388 proyectos de entrenamiento y selección por macro-F1 entre 12 configuraciones. Ganó la configuración 11 (unigramas y bigramas, pesos balanceados, C=10). Para la comparación entrenó localmente la configuración seleccionada para L2, convirtió sus predicciones a raíces con la correspondencia L2 → L1 de entrenamiento y alineó ambas series por projectID.

| Método evaluado sobre las seis raíces | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| Baseline L1, raíz mayoritaria 23 | 0,093755 | 0,391332 |
| TF-IDF directo L1, Darío | 0,633344 | 0,679100 |
| TF-IDF L2 convertido a L1, Darío | 0,635606 | 0,690769 |

| Raíz | Proyectos de validación | F1 directo | F1 desde L2 |
| --- | ---: | ---: | ---: |
| 21 · medical and health sciences | 770 | 0,7297 | 0,7392 |
| 23 · natural sciences | 1.878 | 0,7045 | 0,7166 |
| 25 · engineering and technology | 996 | 0,6547 | 0,6677 |
| 27 · agricultural sciences | 97 | 0,4175 | 0,3960 |
| 29 · social sciences | 886 | 0,6434 | 0,6635 |
| 31 · humanities | 172 | 0,6503 | 0,6307 |

En los 4.799 proyectos de validación, convertir L2 a raíz dio 56 aciertos más y una diferencia de macro-F1 de +0,002261. El modelo directo obtuvo mayor F1 en ciencias agrícolas y humanidades. Para estas dos predicciones locales, el bootstrap pareado por grupos de resúmenes (4.793 grupos, 2.000 réplicas, semilla 42) dio un IC percentil del 95 % de −0,010441 a +0,015184 para la diferencia de macro-F1 (L2 convertido a raíz menos L1 directo). El intervalo incluye cero y es compatible con una pequeña ventaja de cualquiera de los dos métodos. La comparación con las predicciones de referencia de Sandra queda pendiente. El test permanece reservado para la evaluación final.

### Errores L2 y categorías alternativas

En la ejecución local de TF-IDF de Darío, 3.312 de los 4.799 proyectos
de validación tenían varias categorías L2 anotadas. El modelo acertó la
categoría principal en 2.541 proyectos. De los 2.258 errores, en 1.252
(55,4 %) predijo otra categoría anotada para ese proyecto y en 1.006
predijo una categoría fuera de su anotación.

La evaluación oficial usa la categoría principal y obtuvo accuracy
0,5295 y macro-F1 0,3986. El desglose de etiquetas alternativas ayuda
a interpretar qué tipos de errores recoge esa evaluación.

### Trabajo en curso

- Word2Vec + regresión logística de Sandra está en la PR #8, con revisión solicitada a Héctor. Sandra y Darío seleccionaron C=1 sin ponderación de clases.
- La PR #9 de Héctor presenta resultados de MLP en validación. Los manifiestos registran macro-F1 0,3947 con TF-IDF y 0,3496 con Word2Vec. Luis revisa el modelo. Darío pidió los CSV de predicciones y el código de la ejecución para completar el seguimiento.
- Siguen pendientes las representaciones contextuales, el fine-tuning, la extensión con metadatos, el cierre de selecciones, la evaluación final y el informe.

[PR #8](https://github.com/100451488/cordis-h2020/pull/8) · [PR #9](https://github.com/100451488/cordis-h2020/pull/9)

## Historial

Las entradas siguientes describen la situación en la fecha de cada comprobación.

## 24 de noviembre de 2026 — fase 1 en curso

- Repositorio creado en GitHub.
- Rama de trabajo: setup/fase1.
- Equipo invitado al repositorio.
- Implementado parcialmente src/data.py: carga, validación,
  taxonomía y construcción de etiquetas.
- Entorno conda local: cordis.
- Python 3.12.16, pandas 3.1.0 y openpyxl 3.1.5.
- Prueba sintética de tres proyectos superada.
- No se han entrenado modelos ni creado particiones.

## Pendiente para cerrar fase 1

- Localizar y leer projects.xlsx y SciVocCodes.xlsx.
- Completar auditorías, guardado de artefactos y notebook.
- Ejecutar pruebas adicionales y revisar incidencias.
- Comprobar las cifras de la guía con los datos reales.
- Documentar la discrepancia entre las dos reglas de etiquetado.
- Abrir una pull request y solicitar revisión a Sandra.

## Primera comprobación con datos reales

Se han cargado los Excel desde data/raw/, sin subirlos a Git.

- projects.xlsx: 35.378 filas y 19 columnas.
- projectID duplicados: 0.
- euroSciVocCode ausentes: 3.326.
- SciVocCodes.xlsx: 1.013 filas; 3 sin code.
- Primer código válido de nivel 2: 31.982 proyectos (90,4008 %).
- Solo primer código: 31.951 proyectos.
- Recuperados al seguir buscando: 31.
- Los 31 tenían un primer código demasiado general.
- Proyectos excluidos con la regla principal: 3.396.
- Clases de nivel 2: 39.
- Raíces de nivel 1: 6.
- Ejemplo 898294: categoría 113, obtenida del segundo candidato.

La primera ejecución mostró estos resultados en pantalla. Después se
guardaron la tabla preparada y las auditorías por proyecto en data/processed/.
La fase 1 sigue abierta. No se han entrenado modelos ni creado particiones.

## Comprobaciones adicionales de fase 1

- La tabla preparada se ha leído y verificado con el manifiesto:
  31.982 filas, IDs ordenados y listas de etiquetas coincidentes.
- Sin incidencias de parseo de listas o códigos inválidos.
- Resúmenes preparados iguales a los originales al alinear por ID.
- El índice de projectID se leyó como object desde Excel e int64
  desde JSON; se comparó mediante índices auxiliares de texto.
- Clase mayoritaria L2: biological sciences, 3.464 proyectos.
- Clase minoritaria L2: other medical sciences, 9 proyectos.
- Una única categoría L2 distinta: 10.307 proyectos (32,23 %).
- Resúmenes de hasta tres palabras: proyectos 743407 y 830949;
  se conservan y queda pendiente revisar su contenido.
- startDate y endDate: 11 ausentes cada una y ningún valor no nulo
  no interpretable en la comprobación realizada.
- Cinco pruebas sintéticas superadas en el entorno cordis.
- El lector rechazó una configuración modificada y una huella
  de tabla simulada incorrecta.

Pendiente: revisar los dos resúmenes cortos, completar la auditoría
y el notebook, ampliar pruebas de integración y preparar la PR.

## Revisión de resúmenes cortos

Se revisaron localmente los resúmenes de los proyectos 743407 y
830949. Ambos contienen texto, pero son muy breves y aportan poco
contexto. Se conservan según la guía; no se ha publicado su contenido.

## Comprobación del notebook

- notebooks/01_datos.ipynb creado y validado.
- Cinco celdas ejecutadas sin errores en un kernel nuevo del entorno cordis.
- La ejecución utilizó los datos y artefactos reales de fase 1.
- Las salidas no se guardaron dentro del notebook.
- Aparecieron avisos del entorno de Jupyter en Windows; no detuvieron
  la ejecución.
- nbformat 5.11.1, nbclient 0.11.0 e ipykernel 7.3.0.

## Conservación de columnas originales

Se compararon las 19 columnas originales de los 31.982 proyectos
preparados con projects.xlsx, alineando por projectID.

- Los valores de todas las columnas coincidieron.
- startDate y endDate se leyeron con distinta unidad interna:
  datetime64[ns] desde JSON y datetime64[us] desde Excel.
- Al comparar ambas en nanosegundos, las fechas coincidieron.
- La conversión se aplicó solo a copias auxiliares de comparación.

## Manifiesto ampliado y notebook

- Se regeneraron los artefactos con huellas de los mapas y auditorías,
  además de la tabla preparada, entradas y código.
- Se registró también la versión de NumPy.
- El lector verificó los 31.982 proyectos con el manifiesto nuevo.
- Una huella incorrecta simulada de class_maps.json fue rechazada.
- tests/check_notebook.py ejecutó las cinco celdas con datos reales
  en un kernel nuevo del entorno cordis; no guardó salidas.

Pendiente: comprobar instalación en un entorno limpio, ampliar pruebas
de integración y solicitar revisión de Sandra mediante PR.

## Reproducción en entorno limpio

Se creó el entorno conda cordis-repro con Python 3.12.16 y se
instalaron las dependencias de requirements.txt mediante pip.

- pip check: sin dependencias incompatibles detectadas.
- Cinco pruebas sintéticas: correctas.
- Lectura de la tabla de trabajo: 31.982 proyectos verificados.
- Notebook: cinco celdas ejecutadas en kernel nuevo, sin guardar salidas.
- Preparación desde cero y lectura verificadas en una carpeta temporal
  con copias de los Excel; los conteos mostrados coincidieron.
- Los artefactos de trabajo no se sobrescribieron.

La comprobación se realizó en Windows. Sigue pendiente ampliar
pruebas de integración y obtener la revisión de Sandra.

## Estado para revisión de Sandra

- Seis pruebas automatizadas correctas en cordis-repro, incluida
  una prueba de integración con Excel sintéticos temporales.
- Instalación con requirements.txt comprobada en un entorno conda
  nuevo en Windows; pip check no detectó incompatibilidades.
- Preparación y lectura reales repetidas en una carpeta temporal.
- Notebook sin salidas ni contadores guardados.
- Las tablas previstas para Git contienen auditorías agregadas y
  distribuciones por clase, sin textos ni filas individuales.

Pendiente: revisión de Sandra y resolución de sus comentarios.
No se han creado particiones ni entrenado modelos.


## Particiones de fase 2

- Asignación generada con semilla 42: train 22.388, val 4.799,
  test 4.795 proyectos.
- Los 31.982 IDs aparecen una sola vez; no se separan grupos de
  resúmenes duplicados y las 39 clases aparecen en las tres partes.
- Se repararon 10 grupos; hay 3 grupos con etiquetas L2 distintas.
- Clase minoritaria 41: soporte 6/2/1 en train/val/test.
- Se reprodujo la asignación en otro proceso.
- Se corrigió una comparación entre tipos str y string de pandas;
  los archivos regenerados coincidieron con el respaldo.
- 14 pruebas correctas, incluida una integración sintética.
- SciPy 1.18.1 y Scikit-learn 1.9.1 comprobados en cordis.
- No se han entrenado modelos ni evaluado resultados predictivos.

La asignación y su manifiesto son locales y están ignorados por Git.
Sigue pendiente la revisión de Héctor. La fase 2 también necesita
exploración y baseline antes de darse por cerrada.


## Comprobaciones previas a la PR de particiones

- 17 pruebas automatizadas correctas en el entorno cordis de Darío.
- La prueba de integración comprueba la creación y lectura de la
  partición, el rechazo de una asignación alterada y el tratamiento
  de una tabla agregada existente, tanto correcta como incorrecta.
- La huella canónica de 31.982 asignaciones coincide con la registrada
  en docs/PARTICIONES.md.
- Se actualizó y verificó el manifiesto después de la corrección para
  aceptar una tabla de soporte ya presente en un clon.
- La asignación y sus auditorías no cambiaron.

Pendiente: revisión de Héctor y comprobación en su propio entorno.
La fase 2 también requiere exploración y baseline antes de cerrarse.
No hay modelos entrenados ni resultados predictivos de test.


## Auditoría de soporte por grupos

En la rama feat/dario-soporte-grupos se ha añadido una auditoría
agregada de proyectos y grupos por clase y partición.

- La huella canónica coincidió con la partición común antes de ejecutar.
- Se generaron la tabla de 39 clases y el registro de ejecución.
- Los soportes de proyectos coinciden con la tabla anterior.
- Una clase tiene un único grupo en test: código 41, con soporte 6/2/1.
- 21 pruebas automatizadas correctas, incluidas cuatro nuevas con datos
  sintéticos para el soporte por grupos.
- Se verificaron las huellas de tabla, código y asignación.
- No se han entrenado modelos ni calculado métricas predictivas de test.

Pendiente: revisión de la PR. La fase 2 continúa abierta: Luis trabaja
en exploración y Sandra en el baseline según el reparto acordado.
