# Partición común del proyecto

## Estado

La partición común quedó integrada en main mediante la PR #2 tras la revisión de Héctor. Se utiliza en los experimentos de validación. La comprobación local se hace con la huella canónica indicada más abajo.

## Método

1. Ordenar los proyectos por projectID.
2. Crear una primera división estratificada por etiqueta de nivel 2.
3. Agrupar resúmenes tras normalizar sus espacios y calcular SHA-256.
   El texto original de summary no se modifica.
4. Reparar los grupos repartidos entre particiones, moviendo juntos
   sus miembros. Para cada destino posible se comprueba que no falte
   ninguna clase y se mide la desviación respecto a los tamaños y
   soportes objetivo. Los empates se resuelven en orden fijo.
5. Validar los IDs, los textos, las etiquetas, los grupos y el soporte.

La división solo utiliza IDs, grupos y etiquetas. No utiliza el
rendimiento de modelos para elegir la semilla ni reparar grupos.

## Semilla

Se utiliza la semilla 42, propuesta como valor inicial
en la guía. El número 42 no tiene ninguna propiedad especial: se fija
para reproducir las decisiones aleatorias y comparar todos los modelos
con las mismas particiones.

La reproducción también depende de los datos, el código y las versiones.
Cambiar la semilla, la regla de etiquetas o la división invalida los
experimentos dependientes, que deberán repetirse.

## Resultado observado

| Partición | Proyectos |
| --- | ---: |
| Train | 22388 |
| Validación | 4799 |
| Test | 4795 |

- Se han reparado 10 grupos repetidos.
- Hay 3 grupos con etiquetas L2 distintas.
- Las 39 clases aparecen en las tres particiones.
- La clase 41 tiene 6 proyectos en train, 2 en validación y 1 en test.
  Su rendimiento tendrá una incertidumbre especialmente alta.
- La asignación se reprodujo en otro proceso y la ejecución posterior
  a la corrección del lector produjo archivos idénticos al respaldo.
- La batería incluye 14 pruebas, una de integración de particiones.

## Archivos y comprobación

`data/splits/assignments.csv` y los registros por grupo son locales y
están excluidos de Git. `results/tables/class_support_by_split.csv`
contiene soportes agregados por clase.

SHA-256 de assignments.csv:

    bee7518e11a96bad60b8f6a594cc61ddf2594e46fb79715f42b84f8453df8a68

El manifiesto local `data/splits/manifest.json` registra las huellas
de entradas, código y artefactos, las versiones y la configuración.
Para cargar la división desde la raíz del proyecto:

    python -m src.load_splits

Si cambia una huella o una versión registrada, investigar antes de
regenerar. El estado provisional del manifiesto generado describe la ejecución local. La revisión del equipo quedó registrada en la [PR #2](https://github.com/100451488/cordis-h2020/pull/2).


## Huella canónica para comparar entre equipos

La huella anterior corresponde a los bytes del CSV generado localmente.
Para comparar el contenido sin depender de sus saltos de línea, se
ordenaron las filas por projectID numérico y se serializaron como una
lista JSON compacta, con estos campos en este orden:

projectID, summary_group, split, label_code_l1, label_code_l2.

La serialización usó ensure_ascii=True y separators=(",", ":").
Todos los valores se leyeron como cadenas.

SHA-256 canónico:

    ead4a3403dd956317f73ea7031b5341cd8b91f8d58b0a7b54d736ef6f98f7460

Filas incluidas: 31982. Esta huella no sustituye a la validación
del manifiesto local. Los miembros deben utilizar los mismos datos y
versiones, y verificar la asignación antes de entrenar.


## Reproducción desde main

Cada miembro
necesita una copia local de los mismos Excel, obtenida por el canal del
equipo, y las dependencias de requirements.txt. No subir los Excel a Git.

En un clon limpio de main, con los Excel colocados
en data/raw/, ejecutar desde la raíz:

    python -m unittest discover -s tests -v
    python -m src.phase1
    python -m src.create_splits
    python -m src.load_splits
    python -m src.check_split_identity --expected ead4a3403dd956317f73ea7031b5341cd8b91f8d58b0a7b54d736ef6f98f7460

src.phase1 genera artefactos locales. src.create_splits no sobrescribe
una asignación ya existente. Si la tabla agregada de soporte ya existe,
comprueba que coincide y la conserva. No borrar una asignación previa
para repetir la prueba sin antes revisar y conservar sus resultados.

La huella canónica debe coincidir antes de comparar modelos. Si no
coincide, detenerse y revisar datos, configuración, código y versiones
con Darío. No buscar otra semilla para obtener la misma cifra ni usar
una división distinta silenciosamente.

En la revisión de T06, Sandra comunicó que había comprobado las huellas de partición y tokens en su equipo. [Comprobación de T06](https://github.com/100451488/cordis-h2020/pull/6#issuecomment-7262981276)


## Soporte de proyectos y grupos por clase

La tabla agregada `results/tables/group_support_by_split.csv` contiene,
para cada clase de nivel 2 y partición, el número de proyectos y el
número de grupos distintos de resúmenes.

Los grupos se cuentan dentro de cada clase. Como un mismo resumen puede
aparecer en proyectos con etiquetas distintas, no se deben sumar los
grupos de diferentes clases como si fueran necesariamente grupos globales
distintos.

Comprobaciones con la partición real:

- 39 clases y 31.982 proyectos en total.
- Los soportes de proyectos coinciden con
  `results/tables/class_support_by_split.csv`.
- Todas las clases tienen al menos un grupo en cada partición.
- Una clase tiene un único grupo en test: `other medical sciences`,
  código 41. Su soporte es 6 proyectos en train, 2 en validación y
  1 en test. Su métrica por clase será muy sensible a ese único caso.
- No se han calculado predicciones ni métricas predictivas de test.

El informe se genera con:

    python -m src.group_support

El programa verifica primero la partición y guarda también un registro
de ejecución en `results/runs/group_support_manifest.json`. No sobrescribe
resultados existentes: si ya están presentes, revisar su procedencia
antes de repetir la ejecución.
