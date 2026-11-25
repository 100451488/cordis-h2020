# Decisiones del proyecto

## 24 de noviembre de 2026

- Se utiliza la regla first_valid_level2: recorrer los códigos
  en orden hasta encontrar uno que permita obtener nivel 2.
- Se calcula first_code_only como comparación para la auditoría,
  no como regla principal.
- Se conservan las columnas originales y se añaden etiquetas
  derivadas sin sobrescribirlas.
- Los códigos desconocidos y demasiado generales se registran.
- Los resultados sintéticos no se presentan como resultados H2020.
- La partición y los modelos quedan pendientes de fases posteriores.

## Lectura de la tabla preparada

La lectura JSON produjo projectID con tipo int64, mientras la lectura
del Excel lo representó como object. Para comparar se usaron índices
auxiliares de texto sin modificar las columnas originales guardadas.
Se debe mantener la alineación por ID y comprobarla al reconstruir
cualquier matriz. Los dos resúmenes cortos se conservan pendientes
de revisión; no se eliminan automáticamente.

## Comparación de fechas originales y preparadas

La lectura de Excel y JSON produjo unidades internas diferentes para
las fechas. Se compararon en datetime64[ns] sin modificar los archivos.
Los valores coincidieron en todos los proyectos preparados. Si cambia
el formato de guardado, repetir la comprobación de las 19 columnas.


## Semilla y partición común

Se utiliza la semilla 42 porque la guía la propone como valor inicial.
No tiene una propiedad estadística especial y no se eligió según el
rendimiento de modelos. Su función es hacer repetibles las decisiones
aleatorias bajo los mismos datos, código y versiones.

La división inicial es estratificada por nivel 2 y después se reparan
los grupos de resúmenes duplicados con un criterio determinista de
desviación de soportes y tamaños. Cambiar la semilla, la normalización
de grupos, la regla de etiquetas o el método invalida las particiones
y los experimentos que dependan de ellas.
