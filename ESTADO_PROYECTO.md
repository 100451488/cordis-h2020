# Estado del proyecto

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
