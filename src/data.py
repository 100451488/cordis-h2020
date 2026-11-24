"""Carga y etiquetas de fase 1; no ajusta modelos ni crea particiones.

La entrada original se conserva. Los códigos se normalizan únicamente en los
diccionarios y columnas derivadas, nunca sobre las columnas de los Excel.
"""

import ast
from decimal import Decimal, InvalidOperation
from numbers import Integral, Real
from pathlib import Path
import re

import pandas as pd


PROJECT_COLUMNS = [
    "projectID", "acronym", "title", "summary", "startDate", "endDate",
    "totalCost", "ecMaxContribution", "masterCall", "subCall", "fundingScheme",
    "rcn", "topic", "topic_title", "countryContr", "coordinatorCountry",
    "euroSciVocCode", "publicationID", "patentID",
]

SCIVOC_COLUMNS = ["full_path", "title", "code", "full_code"]

DERIVED_COLUMNS = [
    "label_code_l2", "label_name_l2", "label_code_l1", "label_name_l1",
    "all_label_codes_l2", "all_label_codes_l1", "selected_euroscivoc_code",
]


def _is_missing(value):
    """Comprueba ausentes escalares sin confundirlos con listas."""
    if isinstance(value, (list, tuple, dict, set)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def normalize_code(value):
    """Devuelve un entero no negativo como cadena, sin truncar decimales.

    Por ejemplo: 613, 613.0, '00613' y '613.0' se convierten en '613'.
    No se aceptan booleanos, ausentes, infinitos ni valores fraccionarios.
    """
    if isinstance(value, bool) or _is_missing(value):
        raise ValueError(f"Código ausente o booleano: {value!r}")

    if not isinstance(value, (str, Integral, Real, Decimal)):
        raise ValueError(f"Tipo de código no admitido: {type(value).__name__}")

    text = str(value).strip()

    if not re.fullmatch(r"\+?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", text):
        raise ValueError(f"Código no numérico o negativo: {value!r}")

    try:
        number = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"Código no interpretable: {value!r}") from exc

    if not number.is_finite() or number < 0 or number != number.to_integral_value():
        raise ValueError(f"El código no es un entero no negativo: {value!r}")

    return str(int(number))


def _validate_columns(frame, expected, source):
    """Comprueba que la tabla tenga exactamente las columnas esperadas."""
    if frame.columns.duplicated().any():
        raise ValueError(f"{source}: nombres de columnas duplicados")

    missing = [name for name in expected if name not in frame.columns]
    extra = [name for name in frame.columns if name not in expected]

    if missing or extra:
        raise ValueError(
            f"{source}: faltan columnas {missing}; columnas inesperadas {extra}"
        )


def _validate_projects(projects_df):
    """Comprueba el esquema y que los identificadores sean válidos y únicos."""
    _validate_columns(projects_df, PROJECT_COLUMNS, "projects.xlsx")

    canonical_ids = []
    for row, value in enumerate(projects_df["projectID"], start=2):
        try:
            canonical_ids.append(normalize_code(value))
        except ValueError as exc:
            raise ValueError(
                f"projectID inválido en fila Excel {row}: {value!r}"
            ) from exc

    if pd.Series(canonical_ids, dtype="object").duplicated().any():
        raise ValueError(
            "projects.xlsx: projectID duplicados, "
            "incluso tras normalizar su representación"
        )


def load_data(projects_path, scivoc_path):
    """Lee los Excel locales, comprueba su esquema y conserva sus columnas."""
    paths = [Path(projects_path), Path(scivoc_path)]
    missing = [str(path) for path in paths if not path.is_file()]

    if missing:
        raise FileNotFoundError("Faltan archivos de entrada: " + ", ".join(missing))

    projects_df = pd.read_excel(
        paths[0],
        engine="openpyxl",
        dtype={"projectID": object, "euroSciVocCode": object},
        keep_default_na=False,
        na_values=[""],
    )

    scivoc_df = pd.read_excel(
        paths[1],
        engine="openpyxl",
        dtype={"code": object, "full_code": object},
        keep_default_na=False,
        na_values=[""],
    )

    _validate_projects(projects_df)
    _validate_columns(scivoc_df, SCIVOC_COLUMNS, "SciVocCodes.xlsx")

    return projects_df, scivoc_df


def parse_euroscivoc_codes(value):
    """Lee una lista ordenada con literal_eval y registra incidencias.

    Un elemento inválido conserva su posición como None. Así, al comparar
    con la regla de usar solo el primer código, no se salta al siguiente.
    """
    if _is_missing(value) or (isinstance(value, str) and not value.strip()):
        return [], [{
            "kind": "missing",
            "position": None,
            "value": repr(value),
            "detail": "euroSciVocCode ausente",
        }]

    parsed = value

    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value.strip())
        except (SyntaxError, ValueError, TypeError, RecursionError):
            return [], [{
                "kind": "malformed_list",
                "position": None,
                "value": repr(value),
                "detail": "No es una lista literal válida",
            }]

    if not isinstance(parsed, list):
        return [], [{
            "kind": "malformed_list",
            "position": None,
            "value": repr(value),
            "detail": "Se requiere una lista ordenada",
        }]

    if not parsed:
        return [], [{
            "kind": "empty",
            "position": None,
            "value": repr(value),
            "detail": "Lista sin candidatos",
        }]

    codes, issues = [], []

    for position, candidate in enumerate(parsed):
        try:
            codes.append(normalize_code(candidate))
        except ValueError as exc:
            codes.append(None)
            issues.append({
                "kind": "invalid_code",
                "position": position,
                "value": repr(candidate),
                "detail": str(exc),
            })

    return codes, issues


def _path_segments(value, column, row):
    """Separa una ruta por barras y descarta segmentos vacíos."""
    if not isinstance(value, str):
        # Excel puede representar una raíz numérica como número.
        if column == "full_code" and not _is_missing(value):
            value = normalize_code(value)
        else:
            raise ValueError(
                f"Taxonomía fila {row}: {column} ausente o no textual"
            )

    parts = [part.strip() for part in value.split("/") if part.strip()]

    if not parts:
        raise ValueError(f"Taxonomía fila {row}: {column} sin segmentos")

    return parts


def build_taxonomy(scivoc_df):
    """Construye rutas y relaciones de nivel 2 a nivel 1.

    Las filas sin code se registran y se ignoran. Si existen códigos
    duplicados o rutas contradictorias, la función detiene la ejecución.
    """
    _validate_columns(scivoc_df, SCIVOC_COLUMNS, "SciVocCodes.xlsx")

    code_to_path = {}
    prefixes = {}
    l2_to_l1 = {}
    issues = []

    for row_number, row in enumerate(scivoc_df.to_dict("records"), start=2):
        raw_code = row["code"]

        if _is_missing(raw_code) or (
            isinstance(raw_code, str) and not raw_code.strip()
        ):
            issues.append({
                "row": row_number,
                "kind": "missing_code",
                "detail": "Fila ignorada: no se inventa code a partir de la ruta",
            })
            continue

        try:
            code = normalize_code(raw_code)
            codes = [
                normalize_code(part)
                for part in _path_segments(
                    row["full_code"], "full_code", row_number
                )
            ]
            names = _path_segments(row["full_path"], "full_path", row_number)
        except ValueError as exc:
            raise ValueError(f"Taxonomía fila {row_number}: {exc}") from exc

        if code in code_to_path:
            raise ValueError(
                f"Taxonomía fila {row_number}: code duplicado {code}"
            )

        if len(codes) != len(names):
            raise ValueError(
                f"Taxonomía fila {row_number}: niveles de "
                "full_code y full_path distintos"
            )

        if codes[-1] != code:
            raise ValueError(
                f"Taxonomía fila {row_number}: code no coincide "
                "con el final de full_code"
            )

        if not isinstance(row["title"], str) or row["title"].strip() != names[-1]:
            raise ValueError(
                f"Taxonomía fila {row_number}: title no coincide "
                "con el final de full_path"
            )

        if len(set(codes)) != len(codes):
            raise ValueError(
                f"Taxonomía fila {row_number}: código repetido dentro de la ruta"
            )

        # Cada ancestro debe tener siempre la misma ruta y los mismos nombres.
        for depth, ancestor in enumerate(codes, start=1):
            prefix = (tuple(codes[:depth]), tuple(names[:depth]))

            if ancestor in prefixes and prefixes[ancestor] != prefix:
                raise ValueError(
                    f"Taxonomía fila {row_number}: rutas o nombres "
                    f"contradictorios para {ancestor}"
                )

            prefixes[ancestor] = prefix

        code_to_path[code] = {"codes": codes, "names": names}

        if len(codes) >= 2:
            if codes[1] in l2_to_l1 and l2_to_l1[codes[1]] != codes[0]:
                raise ValueError(
                    f"Taxonomía: más de una raíz para el nivel 2 {codes[1]}"
                )
            l2_to_l1[codes[1]] = codes[0]

    taxonomy_issues_df = pd.DataFrame(
        issues,
        columns=["row", "kind", "detail"],
    )

    return code_to_path, l2_to_l1, taxonomy_issues_df


def prepare_projects(projects_df, code_to_path, label_rule="first_valid_level2"):
    """Añade etiquetas y conserva los datos originales de proyectos válidos.

    La regla principal busca el primer candidato válido de nivel 2.
    first_code_only se conserva como regla de auditoría.
    Los resúmenes vacíos o cortos no se eliminan aquí.
    """
    if label_rule not in {"first_valid_level2", "first_code_only"}:
        raise ValueError(f"Regla de etiquetado no admitida: {label_rule}")

    _validate_projects(projects_df)

    selected_positions = []
    labels = []
    exclusions = []
    issues = []
    comparison = []

    for row_position, (project_id, raw_codes) in enumerate(zip(
        projects_df["projectID"],
        projects_df["euroSciVocCode"],
    )):
        codes, parse_issues = parse_euroscivoc_codes(raw_codes)

        for issue in parse_issues:
            issues.append({
                "projectID": project_id,
                "position": issue["position"],
                "code": issue["value"],
                "kind": issue["kind"],
                "detail": issue["detail"],
            })

        valid = []
        all_l2 = []
        all_l1 = []

        first_code_reason = parse_issues[0]["kind"] if not codes else None

        for position, code in enumerate(codes):
            if code is None:
                reason = "invalid_code"

            elif code not in code_to_path:
                reason = "unknown"

            elif len(code_to_path[code]["codes"]) < 2:
                reason = "too_general"

            else:
                reason = None
                path = code_to_path[code]
                valid.append((position, code, path))

                # Las alternativas son únicas y mantienen su orden original.
                if path["codes"][1] not in all_l2:
                    all_l2.append(path["codes"][1])

                if path["codes"][0] not in all_l1:
                    all_l1.append(path["codes"][0])

            if position == 0:
                first_code_reason = reason

            if reason in {"unknown", "too_general"}:
                issues.append({
                    "projectID": project_id,
                    "position": position,
                    "code": code,
                    "kind": reason,
                    "detail": "Código no resoluble a una categoría de nivel 2",
                })

        first_valid = valid[0] if valid else None

        first_only = (
            first_valid
            if first_valid is not None and first_valid[0] == 0
            else None
        )

        comparison.append({
            "projectID": project_id,
            "first_valid_level2": (
                first_valid[2]["codes"][1] if first_valid else None
            ),
            "first_code_only": (
                first_only[2]["codes"][1] if first_only else None
            ),
            "recovered": first_valid is not None and first_only is None,
            "first_valid_position": first_valid[0] if first_valid else None,
            "first_code_reason": first_code_reason,
        })

        chosen = first_valid if label_rule == "first_valid_level2" else first_only

        if chosen is None:
            if not codes:
                reason = parse_issues[0]["kind"]
            elif label_rule == "first_code_only" and first_valid is not None:
                reason = "first_code_not_valid"
            else:
                reason = "no_valid_level2"

            exclusions.append({
                "projectID": project_id,
                "reason": reason,
                "detail": (
                    "No se asigna ninguna etiqueta con la regla " + label_rule
                ),
            })
            continue

        _, code, path = chosen
        selected_positions.append(row_position)

        labels.append({
            "label_code_l2": path["codes"][1],
            "label_name_l2": path["names"][1],
            "label_code_l1": path["codes"][0],
            "label_name_l1": path["names"][0],
            "all_label_codes_l2": all_l2,
            "all_label_codes_l1": all_l1,
            "selected_euroscivoc_code": code,
        })

    prepared_df = projects_df.iloc[selected_positions].copy()

    # Las columnas originales no se sobrescriben.
    for column in DERIVED_COLUMNS:
        prepared_df[column] = [record[column] for record in labels]

    exclusions_df = pd.DataFrame(
        exclusions,
        columns=["projectID", "reason", "detail"],
    )

    code_issues_df = pd.DataFrame(
        issues,
        columns=["projectID", "position", "code", "kind", "detail"],
    )

    comparison_df = pd.DataFrame(
        comparison,
        columns=[
            "projectID",
            "first_valid_level2",
            "first_code_only",
            "recovered",
            "first_valid_position",
            "first_code_reason",
        ],
    )

    return prepared_df, exclusions_df, code_issues_df, comparison_df
