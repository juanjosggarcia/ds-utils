import keyword
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_float_dtype,
    is_integer_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype
)


def infer_pandera_type(dtype) -> str:
    """
    Infer the corresponding Pandera type from a pandas dtype.

    Parameters
    ----------
    dtype : pandas dtype
        Data type to inspect.

    Returns
    -------
    str
        Pandera type representation as a string.

    Notes
    -----
    Supported mappings:
    - Boolean -> bool
    - Integer -> int
    - Float -> float
    - Categorical -> pa.Category
    - Datetime -> pa.DateTime
    - String/Object -> str
    - Other types -> object
    """

    if is_bool_dtype(dtype):
        return "bool"

    if is_integer_dtype(dtype):
        return "int"

    if is_float_dtype(dtype):
        return "float"

    if isinstance(dtype, pd.CategoricalDtype):
        return "pa.Category"

    if is_datetime64_any_dtype(dtype):
        return "pa.DateTime"

    if is_string_dtype(dtype) or is_object_dtype(dtype):
        return "str"

    return "object"


def generate_pandera_schema(
    df: pd.DataFrame,
    class_name: str,
    target: str | None = None,
    index: str | None = None,
    nullable_default: bool = False,
) -> str:
    """
    Generate Pandera schema and semantic column definitions from a DataFrame.

    Creates two Python classes: ``{name}Schema`` with inferred column
    types and nullability, and ``{name}Columns`` with semantic feature
    groups (BINARY, NUMERICAL and CATEGORICAL).

    Parameters
    ----------
    df : pd.DataFrame
        Source DataFrame used for schema inference.
    name : str
        Domain name used as the prefix for generated class names.
    target : str, optional
        Target column. Excluded from feature groups.
    index : str, optional
        Identifier column. Excluded from feature groups.
    nullable_default : bool, default=False
        If True, allows null values in all columns. Otherwise, nullability
        is inferred from the source DataFrame.

    Returns
    -------
    str
        Generated Python source code containing both classes.

    Raises
    ------
    TypeError
        If the input is not a DataFrame or column names are not strings.
    ValueError
        If column names are duplicated or invalid, or target/index
        references are invalid.

    Notes
    -----
    Column types and feature groups are inferred from pandas dtypes.
    Boolean, numeric and categorical columns are assigned to their
    respective groups. Other types remain unclassified.

    No semantic constraints (e.g. ranges, uniqueness or allowed values)
    are inferred. Generated code must be reviewed and customized.
    """

    # --------------------------------------------------
    # Validaciones
    # --------------------------------------------------

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df debe ser un pandas DataFrame.")

    if not class_name.isidentifier() or keyword.iskeyword(class_name):
        raise ValueError(f"Nombre de clase no válido: {class_name}")

    if not df.columns.is_unique:
        raise ValueError("El DataFrame contiene nombres de columnas duplicados.")

    if not all(isinstance(column, str) for column in df.columns):
        raise TypeError("Todos los nombres de columnas deben ser strings.")

    for column in df.columns:
        if not column.isidentifier() or keyword.iskeyword(column):
            raise ValueError(
                f"Nombre de columna no válido como atributo Python: {column}"
            )

    if target is not None and target not in df.columns:
        raise ValueError(f"Target '{target}' no existe en el DataFrame.")

    if index is not None and index not in df.columns:
        raise ValueError(f"Index '{index}' no existe en el DataFrame.")

    if target is not None and target == index:
        raise ValueError("Target e index no pueden ser la misma columna.")

    # --------------------------------------------------
    # Nombres de las clases
    # --------------------------------------------------

    schema_name = f"{class_name}Schema"
    columns_name = f"{class_name}Columns"

    # --------------------------------------------------
    # Clasificación automática
    # --------------------------------------------------

    binary_columns = []
    numerical_columns = []
    categorical_columns = []

    excluded_columns = {
        column
        for column in (target, index)
        if column is not None
    }

    for column in df.columns:

        if column in excluded_columns:
            continue

        dtype = df[column].dtype

        if is_bool_dtype(dtype):
            binary_columns.append(column)

        elif is_integer_dtype(dtype) or is_float_dtype(dtype):
            numerical_columns.append(column)

        elif isinstance(dtype, pd.CategoricalDtype):
            categorical_columns.append(column)

    # --------------------------------------------------
    # Generación de campos Pandera
    # --------------------------------------------------

    def generate_field(column: str) -> str:

        dtype = infer_pandera_type(df[column].dtype)

        nullable = (
            nullable_default
            or bool(df[column].isna().any())
        )

        return (
            f"    {column}: Series[{dtype}] = "
            f"pa.Field(nullable={nullable}, coerce=True)"
        )

    # --------------------------------------------------
    # Construcción del código
    # --------------------------------------------------

    lines = [
        "import pandera.pandas as pa",
        "from pandera.typing import Series",
        "from dataclasses import dataclass",
        "",
        "",
        f"class {schema_name}(pa.DataFrameModel):",
        '    """Contrato de datos para el dataset."""',
        "",
    ]

    # Todas las columnas, incluido target e index
    for column in df.columns:
        lines.append(generate_field(column))

    # Configuración global
    lines.extend([
        "",
        "    class Config:",
        "        strict = False",
        "        coerce = True",
    ])

    # --------------------------------------------------
    # Generación de CardioColumns
    # --------------------------------------------------

    lines.extend([
        "",
        "",
        "@dataclass(frozen=True)",
        f"class {columns_name}:",
        '    """Agrupación semántica de columnas para los pipelines."""',
        "",
    ])

    # --- INDEX ---
    if index is not None:
        lines.append(f"    INDEX: str = {schema_name}.{index}")

    # --- TARGET ---
    if target is not None:
        lines.append(f"    TARGET: str = {schema_name}.{target}")

    # --- BINARY ---
    lines.extend([
        "",
        "    BINARY: tuple[str, ...] = (",
    ])

    for column in binary_columns:
        lines.append(f"        {schema_name}.{column},")

    lines.append("    )")

    # --- NUMERICAL ---
    lines.extend([
        "",
        "    NUMERICAL: tuple[str, ...] = (",
    ])

    for column in numerical_columns:
        lines.append(f"        {schema_name}.{column},")

    lines.append("    )")

    # --- CATEGORICAL ---
    lines.extend([
        "",
        "    CATEGORICAL: tuple[str, ...] = (",
    ])

    for column in categorical_columns:
        lines.append(f"        {schema_name}.{column},")

    lines.append("    )")


    return "\n".join(lines)
