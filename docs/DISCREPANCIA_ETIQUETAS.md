# Discrepancia de las reglas de etiquetado

El enunciado pide utilizar la primera categoría EuroSciVoc disponible
para la que pueda obtenerse un objetivo válido de segundo nivel.

Con los Excel proporcionados y la ejecución real de fase 1:

| Regla | Proyectos conservados |
| --- | ---: |
| Primer código que permite obtener nivel 2 | 31.982 |
| Examinar únicamente el primer código | 31.951 |
| Recuperados al seguir buscando | 31 |

Los 31 proyectos recuperados tienen un primer código demasiado general
para obtener nivel 2 y, al menos, un candidato posterior válido.

Por ejemplo, projectID 898294 obtiene la categoría de nivel 2 con
código 113 a partir de su segundo candidato. La posición registrada
por Python es 1 porque empieza a contar en cero.

Se aplica `first_valid_level2`, ya que corresponde a la regla escrita.
La comparación `first_code_only` se conserva como auditoría. No se
ha elegido la regla según el rendimiento de ningún modelo.

Las comparaciones por proyecto están en
`data/processed/label_rule_comparison.csv`, fuera de Git.
