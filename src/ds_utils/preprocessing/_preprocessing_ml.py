import numpy as np
import pandas as pd
from typing import Collection, Literal
from numpy.typing import ArrayLike

# region Aux Class -------------------------------------------------------------

# endregion Aux Class ----------------------------------------------------------

# region CONSTANTS -------------------------------------------------------------

# endregion CONSTANTS ----------------------------------------------------------

# region Aux Functions ---------------------------------------------------------

def _process_object_string_column(
    col_data: pd.Series,
    col_name: str,
    bool_as_int: bool,
    bool_null_as_false: bool,
    numeric_null_as_zero: bool,
    categorical_strategy: Literal["category", "label", "onehot", "drop"],
    max_onehot_categories: int | None
) -> pd.Series | pd.DataFrame | None:
    """
    Infer and convert the data type of an Object/String column.

    The function inspects textual values to identify boolean-like,
    numeric or categorical data and converts the column accordingly.

    Processing order
    ----------------
    1. Normalize textual values and missing-value representations.
    2. Detect boolean-like values and convert them to bool or int.
    3. Attempt strict numeric conversion.
    4. Process remaining values as categorical data according to
       ``categorical_strategy``.

    Boolean detection accepts the following values:
        - True:  "true", "1", "1.0"
        - False: "false", "0", "0.0"

    The following textual representations are treated as missing values:
        "na", "n/a", "nan", "nat", "none", "null", "".

    Missing values in detected boolean columns are replaced with
    ``BOOL_DEFAULT_VALUE`` if ``bool_null_as_false`` is ``True``.

    Parameters
    ----------
    col_data : pd.Series
        Input column containing Object or String values.

    col_name : str
        Original column name. Used as prefix when applying
        One-Hot Encoding.

    bool_as_int : bool
        Whether detected boolean values should be represented as
        integers (0/1) instead of bool.

    bool_null_as_false : bool
        Whether missing values in boolean columns should be replaced
        with False (or 0 when ``bool_as_int=True``).

        - ``True``:
        Replace missing values with False or 0.

        - ``False``:
        Preserve missing values using Pandas nullable dtypes:
        ``boolean`` when ``bool_as_int=False`` or ``Int64`` when
        ``bool_as_int=True``.

    numeric_null_as_zero : bool
        Whether missing values in numeric columns should be replaced
        with ``0``.

        This applies to both native numeric columns and numeric values
        inferred from Object/String columns.

        - ``True``:
        Replace missing numeric values with ``0``.

        - ``False``:
        Preserve missing numeric values using the appropriate
        Pandas nullable dtype when applicable.

    categorical_strategy : {"category", "label", "onehot", "drop"}
        Strategy used when the column contains categorical values.

        - ``"category"``:
          Convert the column to pandas ``category`` dtype.

        - ``"label"``:
          Encode categories as integer labels. Missing values are
          represented by -1.

        - ``"onehot"``:
          Generate one binary column per category using
          ``pd.get_dummies()``.

        - ``"drop"``:
          Discard the column.

    max_onehot_categories : int or None
        Maximum number of unique categories allowed when applying
        One-Hot Encoding.

        If a column exceeds this limit, it is returned unchanged.

        Set to None to disable the limit.

    Returns
    -------
    pd.Series, pd.DataFrame or None
        Transformed column.

        - ``pd.Series`` for boolean, numeric, category and label
          transformations.
        - ``pd.DataFrame`` for One-Hot Encoding.
        - ``None`` when ``categorical_strategy="drop"``.

    Notes
    -----
    Numeric conversion is strict: if any non-null value cannot be
    interpreted as numeric, the column is treated as categorical.

    One-Hot Encoding does not generate a separate indicator column
    for missing values because ``dummy_na=False`` by default.
    """

    # Literal argument validation
    valid_categorical_strategy = ["category", "label", "onehot", "drop"]
    if categorical_strategy not in valid_categorical_strategy:
        raise ValueError(f"Invalid categorical_strategy '{categorical_strategy}'. Allowed values: {valid_categorical_strategy}")

    # Max one-hot categories argument validation
    if max_onehot_categories is not None and max_onehot_categories < 1:
        raise ValueError("max_onehot_categories must be greater than 0 or None")

    # Selected output for boolean
    bool_type = int if bool_as_int else bool

    # --- CONSTANTS ---

    # Null string values to map
    NULL_VALUES = {
        "na", "n/a", "nan", "NA", "NaT", "none", "null", ""
    }

    # Boolean string values ​​to map
    VALID_BOOL_VALUES = {
        "true", "1", "1.0",
        "false", "0", "0.0"
    }


    # Map to transform string to boolean
    BOOL_MAP = {
        "true": True,
        "1": True,
        "1.0": True,
        "false": False,
        "0": False,
        "0.0": False
    }

    # Default value used to replace missing values in Pandas dtype 'Boolean' columns
    BOOL_NULL_VALUES = False

    # Default value used to replace missing values in Pandas dtype 'numeric' columns
    NUMERIC_NULL_VALUES = 0

    # ------------------------------------------------------------------
    # 1. Normalize text and missing values
    # ------------------------------------------------------------------
    cleaned_data = (
        col_data.astype("string")
        .str.strip()
        .str.lower()
    )

    normalized_data = cleaned_data.mask(
        cleaned_data.isin(NULL_VALUES),
        pd.NA
    )

    non_null = normalized_data.dropna()

    # ------------------------------------------------------------------
    # 2. Detect boolean-like values
    # ------------------------------------------------------------------
    if not non_null.empty:
        unique_vals = set(non_null.unique())

        if unique_vals.issubset(VALID_BOOL_VALUES):

            mapped_col = normalized_data.map(BOOL_MAP).astype("boolean") # Incluye nulos

            # return mapped_col.fillna(BOOL_NULL_VALUES).astype(bool_type)

            if bool_as_int:
                if bool_null_as_false:
                    return mapped_col.fillna(BOOL_NULL_VALUES).astype(int) # Rellenamos los nulos con el valor de la constante y lo pasamos a entero sin nulos

                return mapped_col.astype("Int64") # Devolvemos los enteros con nulos

            else:
                if bool_null_as_false:
                    return mapped_col.fillna(BOOL_NULL_VALUES).astype(bool) # Rellenamos los nulos con el valor de la constante y lo pasamos a bool sin nulos

                return mapped_col.astype("boolean") # Devolvemos los boolean con nulos

    # ------------------------------------------------------------------
    # 3. Try strict numeric conversion
    # ------------------------------------------------------------------
    try:
        # return pd.to_numeric(normalized_data, errors="raise")
        numeric_col = pd.to_numeric(normalized_data, errors="raise")

        if numeric_null_as_zero:
            numeric_col = numeric_col.fillna(NUMERIC_NULL_VALUES)

        return numeric_col

    except (ValueError, TypeError):
        pass

    # ------------------------------------------------------------------
    # 4. Handle categorical columns
    # ------------------------------------------------------------------
    if categorical_strategy == "category":
        return col_data.astype("category")

    elif categorical_strategy == "label":
        return col_data.astype("category").cat.codes

    elif categorical_strategy == "onehot":
        if (
            max_onehot_categories is not None
            and col_data.nunique() > max_onehot_categories
        ): # Si hay muchas categorías únicas devolvemos la columna tal cual para no crear demasiadas columnas alternativas
            return col_data

        return pd.get_dummies(
            col_data,
            prefix=col_name,
            dtype=bool_type
        )

    elif categorical_strategy == "drop":
        return None
    

# endregion Aux Functions ------------------------------------------------------

# region ML Functions ----------------------------------------------------------

def prepare_dataframe_for_ml(
    df: pd.DataFrame,
    excluded_cols: Collection[str] | None = None,
    # zero_fill_num_cols: Collection[str] | None = None,
    bool_as_int: bool = False,
    bool_null_as_false: bool = False,
    numeric_null_as_zero: bool = False,
    categorical_strategy: Literal["category", "label", "onehot", "drop"] = "category",
    max_onehot_categories: int | None = 20
) -> pd.DataFrame:
    """
    Prepare a DataFrame for Machine Learning models.

    The function converts unsupported data types into ML-friendly
    representations while preserving numeric columns whenever possible.

    The following transformations are applied:

    - Boolean columns are kept as ``bool`` or converted to ``0``/``1``.
    - Object and string columns are inspected to detect boolean-like and
    numeric values.
    - Remaining categorical columns are processed according to
    ``categorical_strategy``.
    - Datetime columns are converted to integer timestamps.
    - Missing values in selected numeric columns can optionally be replaced.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    excluded_cols : Collection[str] or None, default=None
        Columns excluded from every transformation. These columns are
        returned unchanged.

    bool_as_int : bool, default=False
        Whether boolean values should be converted to integers.

        - ``False``:
        Keep boolean values as ``bool``.

        - ``True``:
        Convert boolean values to ``0`` and ``1``.

    bool_null_as_false : bool, default=False
        Whether missing values in boolean columns should be replaced
        with False (or 0 when ``bool_as_int=True``).

        - ``True``:
        Replace missing values with False or 0.

        - ``False``:
        Preserve missing values using Pandas nullable dtypes:
        ``boolean`` when ``bool_as_int=False`` or ``Int64`` when
        ``bool_as_int=True``.

    numeric_null_as_zero : bool, default=False
        Whether missing values in numeric columns should be replaced
        with ``0``.

        This applies to both native numeric columns and numeric values
        inferred from Object/String columns.

        - ``True``:
        Replace missing numeric values with ``0``.

        - ``False``:
        Preserve missing numeric values using the appropriate
        Pandas nullable dtype when applicable.

    categorical_strategy : {"category", "label", "onehot", "drop"}, default="category"
        Strategy used to process categorical columns.

        - ``"category"``:
        Convert columns to the pandas ``category`` dtype.

        - ``"label"``:
        Encode categories as integer labels.

        - ``"onehot"``:
        Replace each categorical column with one-hot encoded columns.

        - ``"drop"``:
        Remove categorical columns from the DataFrame.

    max_onehot_categories : int or None, default=20
        Maximum number of unique categories allowed when applying
        One-Hot Encoding.

        If a column exceeds this limit, it is returned unchanged.

        Set to None to disable the limit.

    Returns
    -------
    pd.DataFrame
        A copy of the input DataFrame prepared for Machine Learning.

    Notes
    -----
    Object and string columns are first inspected for boolean-like and
    numeric values before being treated as categorical variables.

    Missing values in boolean columns are handled according to
    ``bool_null_as_false``.

    Missing values in numeric columns are handled according to
    ``numeric_null_as_zero``.

    Datetime columns preserve missing values as ``pd.NA``.
    """

    # Literal argument validation
    valid_categorical_strategy = ["category", "label", "onehot", "drop"]
    if categorical_strategy not in valid_categorical_strategy:
        raise ValueError(f"Invalid categorical_strategy '{categorical_strategy}'. Allowed values: {valid_categorical_strategy}")

    # Max one-hot categories argument validation
    if max_onehot_categories is not None and max_onehot_categories < 1:
        raise ValueError("max_onehot_categories must be greater than 0 or None")

    # Selected output for boolean
    bool_type = int if bool_as_int else bool

    # Selected excluded columns
    excluded_cols = set(excluded_cols or [])

    # --- CONSTANTS ---

    # Default value used to replace missing values in Pandas dtype 'bool' columns
    BOOL_NULL_VALUES = False

    # Default value used to replace missing values in Pandas dtype 'numeric' columns
    NUMERIC_NULL_VALUES = 0


    df = df.copy()

    for col in list(df.columns):

        # ------------------------------------------------------------------
        # 0. Excluded columns
        # ------------------------------------------------------------------
        if col in excluded_cols:
            continue

        col_data = df[col] # Columna que se mapeara a lo largo de la función

        # ------------------------------------------------------------------
        # 1. Pandas dtype 'Boolean'
        # ------------------------------------------------------------------
        # Mantener bool o convertir a int y poner valores faltantes a False
        if pd.api.types.is_bool_dtype(col_data):
            # df[col] = col_data.astype(bool_type)
            # df[col] = col_data.fillna(BOOL_NULL_VALUES).astype(bool_type)

            if bool_as_int:
                if bool_null_as_false:
                    df[col] = col_data.fillna(BOOL_NULL_VALUES).astype(int) # Rellenamos los nulos con el valor de la constante y lo pasamos a entero sin nulos
                else:
                    df[col] = col_data.astype("Int64") # Devolvemos los enteros con nulos

            else:
                if bool_null_as_false:
                    df[col] = col_data.fillna(BOOL_NULL_VALUES).astype(bool) # Rellenamos los nulos con el valor de la constante y lo pasamos a bool sin nulos
                else:
                    df[col] = col_data.astype("boolean") # Devolvemos los boolean con nulos

        # ------------------------------------------------------------------
        # 2. Pandas dtype 'Datetime'
        # ------------------------------------------------------------------
        # Convertir a formato timestamp de pandas como epoch y poner valores faltantes a pd.NA
        elif pd.api.types.is_datetime64_any_dtype(col_data):
            # df[col] = col_data.view("int64") # Esto peta en versiones modernas
            # df[col] = col_data.astype("int64")

            # df[col] = (
            #     col_data.astype("int64")
            #     .where(col_data.notna(), pd.NA)
            # )

            timestamps = col_data.astype("int64").astype("Int64") # Los nulos pasan a ser el mínimo de entero negativo de 64bit, pero cambiamos el tipo a entero con nulos
            timestamps = timestamps.mask(col_data.isna()) # Convertimos los enteros negativos en pd.NA permitidos en los enteros con nulos
            # timestamps[col_data.isna()] = pd.NA

            df[col] = timestamps

        # ------------------------------------------------------------------
        # 3. Pandas dtype 'Numeric'
        # ------------------------------------------------------------------
        elif pd.api.types.is_numeric_dtype(col_data):
            # continue
            if numeric_null_as_zero:
                df[col] = col_data.fillna(NUMERIC_NULL_VALUES)

        # ------------------------------------------------------------------
        # 4. Pandas dtype 'Category'
        # ------------------------------------------------------------------
        # Convertir el category de pandas en función a la estrategia seleccionada
        elif isinstance(col_data.dtype, pd.CategoricalDtype):
            # continue
            if categorical_strategy == "category":
                continue

            elif categorical_strategy == "label":
                df[col] = col_data.cat.codes

            elif categorical_strategy == "onehot":
                if (
                    max_onehot_categories is not None
                    and col_data.nunique() > max_onehot_categories
                ): # Si hay muchas categorías únicas devolvemos la columna tal cual para no crear demasiadas columnas alternativas
                    continue

                result = pd.get_dummies(
                    col_data,
                    prefix=col,
                    dtype=int if bool_as_int else bool
                )

                df = pd.concat(
                    [df.drop(columns=[col]), result],
                    axis=1
                )

            elif categorical_strategy == "drop":
                df = df.drop(columns=[col])

        # ------------------------------------------------------------------
        # 5. Pandas dtype 'Object' or 'String'
        # ------------------------------------------------------------------
        elif (
            pd.api.types.is_object_dtype(col_data)
            or pd.api.types.is_string_dtype(col_data)
        ):

            result = _process_object_string_column(
                col_data=col_data,
                col_name=col,
                bool_as_int=bool_as_int,
                bool_null_as_false=bool_null_as_false,
                numeric_null_as_zero=numeric_null_as_zero,
                categorical_strategy=categorical_strategy,
                max_onehot_categories=max_onehot_categories
            )

            if result is None: # Es categorical y tenemos seleccionado drop, por tanto eliminamos la columna
                df = df.drop(columns=[col])

            elif isinstance(result, pd.DataFrame): # Es categorical y tenemos seleccionado one-hot, por tanto se concatenan las nuevas columnas
                df = pd.concat(
                    [df.drop(columns=[col]), result],
                    axis=1
                )

            else: # Cualquier otro caso se cambia la columna por la columna resultado
                df[col] = result

        # ------------------------------------------------------------------
        # 6. Pandas others dtype that do not require mapping
        # ------------------------------------------------------------------
        else:
            continue


    return df


def regression_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    decimals: int = 2
) -> dict[str, float]:
    """
    Calculate basic regression evaluation metrics.

    The calculated metrics are:

    - MAE: Mean Absolute Error.
    - MSE: Mean Squared Error.
    - RMSE: Root Mean Squared Error.
    - R²: Coefficient of Determination.

    The function uses only NumPy and has no dependency on scikit-learn.

    Parameters
    ----------
    y_true : ArrayLike
        Observed real values.

    y_pred : ArrayLike
        Predicted values generated by the model.

    decimals : int, default=2
        Number of decimal places used to round the returned metrics.

    Returns
    -------
    dict[str, float]
        Dictionary containing the ``mae``, ``mse``, ``rmse``, and ``r2``
        metrics.

    Raises
    ------
    ValueError
        If `y_true` and `y_pred` have different lengths.

        If `y_true` is constant, since R² is undefined in that case.

    Notes
    -----
    Rounding is applied only to the final results. Intermediate
    calculations retain the full available numerical precision.
    """

    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    if len(y_true) != len(y_pred):
        raise ValueError(
            "y_true and y_pred must have the same length."
        )

    errors = y_true - y_pred

    mae = np.mean(np.abs(errors))
    mse = np.mean(errors ** 2)
    rmse = np.sqrt(mse)

    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0:
        raise ValueError(
            "R² is undefined when y_true is constant."
        )

    r2 = 1 - (ss_res / ss_tot)

    return {
        "mae": round(float(mae), decimals),
        "mse": round(float(mse), decimals),
        "rmse": round(float(rmse), decimals),
        "r2": round(float(r2), decimals),
    }


# endregion ML Functions -------------------------------------------------------

# region Functions with "lazy import" ------------------------------------------

# endregion Functions with "lazy import" ---------------------------------------