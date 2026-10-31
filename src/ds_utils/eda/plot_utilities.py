from ds_utils.preprocessing.preprocessing_config import (
    FEATURES_CONFIG,
    FeatureNamingConfig,
)

import numpy as np
import pandas as pd
from typing import Literal, Protocol
from numpy.typing import ArrayLike
from collections.abc import Sequence
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns


# region Aux Class -------------------------------------------------------------

def bold_matplotlib(text: str) -> str:
    """
    Format text as bold MathText for use in Matplotlib.

    The returned string can be embedded in a larger Matplotlib text
    expression, allowing only the specified portion to be rendered in
    bold. Spaces are explicitly escaped so that they are preserved when
    the text is interpreted as MathText.

    Parameters
    ----------
    text : str
        Text to render in bold.

    Returns
    -------
    str
        MathText expression that renders ``text`` in bold when used by
        Matplotlib text elements such as ``title``, ``xlabel``, ``ylabel``,
        or ``text``.

    Examples
    --------
    >>> bold("Model performance")
    '$\\\\mathbf{Model\\\\  performance}$'
    >>> import matplotlib.pyplot as plt
    >>> plt.title(f"Performance of {bold('Isolation Forest')} model")
    """
    return rf"$\mathbf{{{text.replace(' ', r'\ ')}}}$"

# endregion Aux Class ----------------------------------------------------------

# region Typing Class ----------------------------------------------------------

class Transformer(Protocol):
    """Protocol for objects implementing a fit-transform operation."""

    def fit_transform(self, X):
        """Fit the transformer and transform the input data."""
        ...

# endregion Typing Class -------------------------------------------------------

# region CONSTANTS -------------------------------------------------------------

# endregion CONSTANTS ----------------------------------------------------------

# region Aux Functions ---------------------------------------------------------

# endregion Aux Functions ------------------------------------------------------

# region Plots Functions -------------------------------------------------------

def plot_cyclic_feature_encoding(
    df: pd.DataFrame,
    col_sin: str,
    col_cos: str,
    title: str = "Representación Cíclica"
) -> None:
    """
    Plot a circular feature representation using sine and cosine components.

    This visualization helps verify that a cyclic variable has been correctly
    transformed into sine and cosine components.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the sine and cosine feature columns.

    col_sin : str
        Name of the column containing the sine component.

    col_cos : str
        Name of the column containing the cosine component.

    title : str, default="Representación Cíclica"
        Figure title.
    """
    
    plt.figure(figsize=(6, 6))
    plt.scatter(df[col_cos], df[col_sin], alpha=0.3, color='teal')
    
    # Añadimos líneas de referencia para marcar los cuadrantes
    plt.axhline(0, color='black', linewidth=0.5, ls='--')
    plt.axvline(0, color='black', linewidth=0.5, ls='--')
    
    plt.title(title)
    plt.xlabel(col_cos)
    plt.ylabel(col_sin)
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_sensor_signals(
    df: pd.DataFrame,
    col_time: str,
    tolerances: dict[str, float],
    config: FeatureNamingConfig = FEATURES_CONFIG,
) -> None:
    """
    Plot raw and cleaned sensor signals, highlighting detected noise samples.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the sensor data.

    col_time : str
        Name of the column containing the time values.

    tolerances : dict[str, float]
        Mapping of sensor names to their corresponding noise thresholds.

    config : FeatureNamingConfig, default=FEATURES_CONFIG
        Naming configuration used to identify the cleaned-signal and
        noise-indicator columns.
    """

    if col_time not in df.columns:
        raise ValueError(f"Column '{col_time}' not found in DataFrame.")

    for sensor, threshold in tolerances.items():

        if sensor not in df.columns:
            print(f"Sensor '{sensor}' not found. Skipping.")
            continue

        plt.figure(figsize=(15, 5))

        # Raw signal
        plt.plot(
            df[col_time],
            df[sensor],
            color="darkgray",
            alpha=0.9,
            linewidth=1.2,
            label="Raw",
        )

        # Clean signal
        clean_col = f"{sensor}{config.CLEAN_SUFFIX}"
        if clean_col in df.columns:
            plt.plot(
                df[col_time],
                df[clean_col],
                color="green",
                linewidth=2,
                label="Limpio",
            )

        # Detected noise
        noise_col = f"{sensor}{config.IS_NOISE_SUFFIX}"
        if noise_col in df.columns:
            noise_df = df[df[noise_col]]
            plt.scatter(
                noise_df[col_time],
                noise_df[sensor],
                color="red",
                s=20,
                label="Ruido Detectado",
            )

        plt.title(
            rf"Análisis de Ruido en '{sensor}' "
            rf"$\bf{{(Umbral: >\ {threshold})}}$"
        )
        plt.xlabel("Tiempo")
        plt.ylabel(sensor)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()


def plot_model_anomaly_scores(
    df: pd.DataFrame,
    col_time: str,
    col_score: str,
    anomaly_threshold: float = 0.0,
    title: str | None = None,
    figsize: tuple[int, int] = (15, 5),
) -> None:
    """
    Plot anomaly scores over time highlighting detected anomalies.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing timestamps and anomaly scores.

    col_time : str
        Timestamp column.

    col_score : str
        Column containing anomaly scores.

    anomaly_threshold : float, default=0.0
        Scores below or equal to this threshold are considered anomalies.

    title : str, optional
        Figure title.

    figsize : tuple[int, int], default=(15, 5)
        Figure size.
    """

    anomaly_mask = df[col_score] <= anomaly_threshold

    fig, ax = plt.subplots(figsize=figsize)

    # Complete score signal
    ax.plot(
        df[col_time],
        df[col_score],
        linewidth=0.8,
        label="Score",
    )

    # Detected anomalies
    ax.scatter(
        df.loc[anomaly_mask, col_time],
        df.loc[anomaly_mask, col_score],
        color="red",
        s=15,
        label="Anomalies",
    )

    # Decision threshold
    ax.axhline(
        anomaly_threshold,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold ({anomaly_threshold})",
    )

    locator = mdates.AutoDateLocator()
    formatter = mdates.ConciseDateFormatter(locator)

    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)

    ax.set_xlabel("Time")
    ax.set_ylabel("Anomaly score")
    ax.set_title(title or col_score)

    ax.legend()

    fig.autofmt_xdate()
    fig.tight_layout()

    plt.show()


def plot_model_anomaly_score_distribution(
    df: pd.DataFrame,
    col_score: str,
    anomaly_threshold: float = 0.0,
    bins: int = 30,
    title: str | None = None,
    figsize: tuple[int, int] = (15, 5),
) -> None:
    """
    Plot the anomaly score distribution separating normal and anomalous
    observations.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing anomaly scores.

    col_score : str
        Column containing anomaly scores.

    anomaly_threshold : float, default=0.0
        Scores below or equal to this threshold are considered anomalies.

    bins : int, default=30
        Number of histogram bins.

    title : str, optional
        Figure title.

    figsize : tuple[int, int], default=(15, 5)
        Figure size.
    """

    normal_scores = df.loc[
        df[col_score] > anomaly_threshold,
        col_score,
    ]

    anomaly_scores = df.loc[
        df[col_score] <= anomaly_threshold,
        col_score,
    ]

    fig, ax = plt.subplots(figsize=figsize)

    ax.hist(
        normal_scores,
        bins=bins,
        alpha=0.6,
        label="Normal",
    )

    ax.hist(
        anomaly_scores,
        bins=bins,
        alpha=0.6,
        label="Anomaly",
    )

    ax.axvline(
        anomaly_threshold,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold ({anomaly_threshold})",
    )

    ax.set_xlabel("Anomaly score")
    ax.set_ylabel("Count")
    ax.set_title(title or "Anomaly score distribution")

    ax.legend()

    fig.tight_layout()

    plt.show()


def plot_model_predictions(
    y_real: pd.Series,
    y_pred: ArrayLike,
    title: str = "Rendimiento del modelo",
    steps: int | None = None,
    x_label: str = "Muestra",
    y_label: str = "Valor",
    color_real: str = "black",
    color_pred: str = "green",
) -> None:
    """
    Plots actual values against model predictions.

    The function accepts any structure compatible with ArrayLike
    (lists, NumPy arrays, pandas Series, etc.). If `y_real` has a
    DatetimeIndex, it is automatically used as the X-axis.
    Otherwise, sequential positions are used.

    Parameters
    ----------
    y_real : ArrayLike
        Observed target values. A DatetimeIndex is used for the x-axis when
        available.

    y_pred : ArrayLike
        Predicted target values.

    title : str, default="Rendimiento del modelo"
        Figure title.

    steps : int, optional
        Number of initial observations to plot. If ``None``, all observations
        are plotted.

    x_label : str, default="Muestra"
        X-axis label.

    y_label : str, default="Valor"
        Y-axis label.

    color_real : str, default="black"
        Color used for the observed values.

    color_pred : str, default="green"
        Color used for the predicted values.

    Raises
    ------
    ValueError
        If `y_real` and `y_pred` do not have the same length.

    Notes
    -----
    If `y_real` is a pandas Series with a DatetimeIndex, the dates
    are used as the X-axis. For any other type of input,
    sequential positions are used: 0, 1, 2, ...
    """

    # Preserve the optional pandas index before converting to NumPy.
    index = getattr(y_real, "index", None)

    # Normalize inputs to one-dimensional NumPy arrays.
    y_real_values = np.asarray(y_real).ravel()
    y_pred_values = np.asarray(y_pred).ravel()

    if len(y_real_values) != len(y_pred_values):
        raise ValueError(
            "y_real and y_pred must have the same length."
        )

    # Limit the number of samples if requested.
    if steps is not None:
        y_real_values = y_real_values[:steps]
        y_pred_values = y_pred_values[:steps]

        if isinstance(index, pd.DatetimeIndex):
            index = index[:steps]

    # Use DatetimeIndex when available; otherwise use sequential positions.
    if isinstance(index, pd.DatetimeIndex):
        x_axis = index
    else:
        x_axis = range(len(y_real_values))

    fig, ax = plt.subplots(figsize=(15, 6))

    ax.plot(
        x_axis,
        y_real_values,
        label="Realidad",
        color=color_real,
        alpha=0.7,
    )

    ax.plot(
        x_axis,
        y_pred_values,
        label="Predicción",
        color=color_pred,
        linestyle="--",
        alpha=0.8,
    )

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if isinstance(index, pd.DatetimeIndex):
        fig.autofmt_xdate()

    fig.tight_layout()
    plt.show()


def plot_model_feature_importance(
    model,
    X: pd.DataFrame | ArrayLike,
    top_n: int = 15,
    title: str | None = None,
) -> pd.Series:
    """
    Plot the native feature importance of a fitted model.

    The function extracts feature importance from the final estimator of a
    pipeline when applicable. It supports tree-based models through
    ``feature_importances_``, models exposing ``get_feature_importance()``,
    LightGBM models using gain-based importance, and linear models through
    ``coef_``.

    No additional importance method, such as permutation importance, is
    calculated.

    Parameters
    ----------
    model : object
        Fitted model or pipeline from which to extract feature importance.

    X : pd.DataFrame or array-like
        Feature matrix used to determine the feature names. If ``X`` is a
        DataFrame, its column names are used. Otherwise, generic names in the
        form ``"feature_0"``, ``"feature_1"``, etc. are generated.

    top_n : int, default=15
        Number of most important features to display.

    title : str, optional
        Figure title. If ``None``, the title ``"Top {top_n} Features"`` is
        used.

    Returns
    -------
    pd.Series
        Feature importances for the selected top features, sorted in ascending
        order for horizontal bar plotting.

    Raises
    ------
    NotImplementedError
        If the fitted model does not expose a supported native feature
        importance interface.

    ValueError
        If the number of extracted feature importances does not match the
        number of features in ``X``.

    Notes
    -----
    For linear models with multiple outputs or classes, the importance of
    each feature is calculated as the mean absolute coefficient across
    outputs or classes.

    For LightGBM models, gain-based feature importance is used instead of the
    default split-based importance.

    Examples
    --------
    Tree-based model:

    >>> plot_model_feature_importance(modelo_rf, X_train)

    Linear model:

    >>> plot_model_feature_importance(modelo_lr, X_train)

    Both cases use the native feature importance interface exposed by the
    fitted model.
    """

    # ---------------------------
    # 1. Feature names
    # ---------------------------
    if hasattr(X, "columns"):
        feature_names = X.columns
    else:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]

    # ---------------------------
    # 2. Pipeline support
    # ---------------------------
    if hasattr(model, "named_steps"):
        modelo_final = list(model.named_steps.values())[-1]
    else:
        modelo_final = model

    # ---------------------------
    # 3. Importancias
    # ---------------------------

    # Árboles
    if hasattr(modelo_final, "feature_importances_"):
        importancias = modelo_final.feature_importances_

    # CatBoost
    elif hasattr(modelo_final, "get_feature_importance"):
        importancias = modelo_final.get_feature_importance()

    elif modelo_final.__class__.__name__ in ["LGBMRegressor", "LGBMClassifier"]:
        # importancias = modelo_final.feature_importances_ # por defecto es 'split' en lugar de gain
        importancias = modelo_final.booster_.feature_importance(importance_type="gain")

    # Lineales
    elif hasattr(modelo_final, "coef_"):
        coef = modelo_final.coef_

        if coef.ndim == 1:
            importancias = np.abs(coef)
        else:
            importancias = np.mean(np.abs(coef), axis=0)

    else:
        raise NotImplementedError(
            f"El modelo {type(modelo_final).__name__} no soporta "
            f"importancia de features nativa"
        )

    # ---------------------------
    # 4. Validación
    # ---------------------------
    importancias = np.array(importancias)

    if len(importancias) != len(feature_names):
        raise ValueError(
            f"Mismatch: {len(importancias)} importancias vs {len(feature_names)} features"
        )

    feat_importances = pd.Series(importancias, index=feature_names)

    top_feats = feat_importances.nlargest(top_n).sort_values()

    # ---------------------------
    # 5. Plot
    # ---------------------------
    plt.figure(figsize=(10, 6))
    top_feats.plot(kind="barh")

    plt.title(title if title else f"Top {top_n} Features")
    plt.xlabel("Importancia")
    plt.ylabel("Variable")
    plt.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.show()

    return top_feats



def plot_confusion_matrix(
    cm: ArrayLike | pd.DataFrame,
    labels: Sequence[str] | None = None,
    show_binary_labels: bool = False,
    title: str = "Confusion Matrix",
    cmap: str = "viridis",
    figsize: tuple[int, int] = (6, 5),
) -> None:
    """
    Plot a confusion matrix as a heatmap.

    Parameters
    ----------
    cm : ArrayLike or pd.DataFrame
        Non-empty square confusion matrix. Rows represent true classes
        and columns represent predicted classes. If a DataFrame is
        provided, its column names are used as labels by default.

    labels : Sequence[str], optional
        Class labels displayed on both axes, ordered according to
        the rows and columns of the confusion matrix. If omitted,
        DataFrame column names are used when available; otherwise,
        labels default to "Class 0", "Class 1", etc.

    show_binary_labels : bool, default=False
        Whether to annotate a binary confusion matrix with TN, FP,
        FN and TP labels alongside their corresponding values.
        Only valid for a 2x2 confusion matrix. The first class is
        interpreted as negative and the second as positive.

    title : str, default="Confusion matrix"
        Figure title.

    cmap : {"viridis", "plasma", "inferno", "magma", "cividis", "..."}, default="viridis"
        Colormap used to represent matrix values.
        Accepts any colormap supported by Matplotlib.
        Available colormaps:
        https://matplotlib.org/stable/users/explain/colors/colormaps.html

    figsize : tuple[int, int], default=(6, 5)
        Figure size.
    """
    if labels is None and isinstance(cm, pd.DataFrame):
        labels = cm.columns.tolist()

    cm = np.asarray(cm)

    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or cm.size == 0:
        raise ValueError(
            "The confusion matrix must be a non-empty square matrix."
        )

    if labels is None:
        labels = [f"Class {i}" for i in range(cm.shape[0])]
    elif len(labels) != cm.shape[0]:
        raise ValueError(
            "The number of labels must match the matrix dimensions."
        )

    if show_binary_labels and cm.shape != (2, 2):
        raise ValueError(
            "Binary labels can only be displayed for a 2x2 matrix."
        )

    if show_binary_labels:
        annotations = np.array([
            [
                f"{bold_matplotlib('TN')}\n{cm[0, 0]:g}",
                f"{bold_matplotlib('FP')}\n{cm[0, 1]:g}",
            ],
            [
                f"{bold_matplotlib('FN')}\n{cm[1, 0]:g}",
                f"{bold_matplotlib('TP')}\n{cm[1, 1]:g}",
            ],
        ])
        fmt = ""
    else:
        annotations = True
        fmt = "g"

    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        cm,
        annot=annotations,
        fmt=fmt,
        cmap=cmap,
        xticklabels=labels,
        yticklabels=labels,
        linewidths=1,
        linecolor="white",
        square=True,
        cbar=True,
        annot_kws={"size": 12},
        ax=ax,
    )

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    fig.tight_layout()
    plt.show()


def plot_numerical_distributions(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    kde: bool = True,
    figsize: tuple[int, int] = (12, 4),
) -> None:
    """
    Plot histograms and boxplots for numerical features.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing numerical features.

    columns : list[str], optional
        Numerical columns to plot. If None, all numerical columns are selected.

    kde : bool, default=True
        Whether to display the KDE curve in histograms.

    figsize : tuple[int, int], default=(12, 4)
        Figure dimensions.
    """

    if columns is None:
        columns = df.select_dtypes(include="number").columns.tolist()

    for column in columns:

        x = df[column]

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Histogram
        sns.histplot(x=x, kde=kde, ax=axes[0])
        axes[0].set_title("Histograma")
        axes[0].set_xlabel(column)
        axes[0].set_ylabel("Frecuencia")

        # Boxplot
        sns.boxplot(x=x, ax=axes[1])
        axes[1].set_title("Diagrama de caja")
        axes[1].set_xlabel(column)

        fig.suptitle(f'Análisis de la variable "{column}"')
        fig.tight_layout(rect=[0, 0, 1, 0.93])

        plt.show()


def plot_categorical_distributions(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    stat: str = "proportion",
    figsize: tuple[int, int] = (10, 5),
) -> None:
    """
    Plot horizontal bar charts for categorical features.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing categorical features.

    columns : list[str], optional
        Categorical columns to plot. If None, all categorical columns are selected.

    stat : str, default="proportion"
        Statistic to display on the bars. Accepted values depend on seaborn.countplot.

    figsize : tuple[int, int], default=(10, 5)
        Figure dimensions.
    """

    if columns is None:
        columns = df.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist()

    for column in columns:

        x = df[column]
        order = x.value_counts().index

        fig, ax = plt.subplots(figsize=figsize)

        # Bar plot
        sns.countplot(
            y=x,
            order=order,
            stat=stat,
            ax=ax
        )

        # Add percentage labels
        if stat == "proportion":
            ax.bar_label(
                ax.containers[0],
                labels=[
                    f"{value:.1%}"
                    for value in ax.containers[0].datavalues
                ],
                padding=3
            )
            ax.margins(x=0.15)

        ax.set_title(f'Distribución de la variable "{column}"')
        ax.set_xlabel("Proporción" if stat == "proportion" else stat.capitalize())
        ax.set_ylabel(column)

        fig.tight_layout()
        plt.show()



def plot_missing_values(
    df: pd.DataFrame,
    mapping: dict | None = None,
    cmap: str = "viridis",
    figsize: tuple[int, int] = (12, 6),
) -> None:
    """
    Plot a heatmap showing missing values in a DataFrame.

    This function provides a lightweight alternative to the ``missingno``
    library, using only Pandas, Seaborn and Matplotlib.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to analyze.

    mapping : dict, optional
        Dictionary of values to replace with missing values.
        For example: {"unknown": pd.NA}.

    cmap : {"viridis", "plasma", "inferno", "magma", "cividis", "..."}, default="viridis"
        Colormap used to represent matrix values.
        Accepts any colormap supported by Matplotlib.
        Available colormaps:
        https://matplotlib.org/stable/users/explain/colors/colormaps.html

    figsize : tuple[int, int], default=(12, 6)
        Figure dimensions.
    """

    data = df.copy()

    if mapping is not None:
        data = data.replace(mapping)

    fig, ax = plt.subplots(figsize=figsize)

    # Plot missing values matrix
    sns.heatmap(
        data.isna(),
        cbar=False,
        yticklabels=False,
        cmap=cmap,
        linewidths=0,
        ax=ax
    )

    # Add vertical separators between columns
    for position in range(1, len(data.columns)):
        ax.axvline(position, color="white", linewidth=1.5)

    ax.set_title("Matriz de valores ausentes", pad=15)
    ax.set_xlabel("Variables")
    ax.set_ylabel("Observaciones")

    # Rotate column labels
    ax.set_xticklabels(
        ax.get_xticklabels(),
        rotation=45,
        ha="right"
    )

    fig.tight_layout()
    plt.show()


def plot_discriminative_power_categorical(
    feature: ArrayLike,
    target: pd.Series,
    feature_name: str = "Feature",
    title: str | None = None,
) -> None:
    """
    Plot the distribution of a target variable across categories of a feature.

    The function calculates the proportion of each target class within
    every category of the feature and displays the results using a
    grouped bar chart.

    Parameters
    ----------
    feature : ArrayLike
        Categorical feature used to group the observations.
        Accepts pandas Series, NumPy arrays, lists and other array-like objects.

    target : pd.Series
        Target variable whose class proportions are analyzed.

    feature_name : str, default="Feature"
        Name assigned to the feature when it does not have an existing name.

    title : str, optional
        Custom plot title. If None, a default title is generated
        using the feature and target names.

    Returns
    -------
    None
        Displays a grouped bar chart.
    """

    # Convert feature to a pandas Series
    if isinstance(feature, pd.Series):
        feature_series = feature.copy()

        if not feature_series.index.equals(target.index):
            raise ValueError(
                "The feature and target must have identical indices."
            )

        if feature_series.name is None:
            feature_series.name = feature_name

    else:
        feature_series = pd.Series(
            feature,
            index=target.index,
            name=feature_name
        )

    # Validate feature and target lengths
    if len(feature_series) != len(target):
        raise ValueError(
            "The feature and target must have the same number of observations."
        )

    # Calculate target class proportions within each feature category
    counts = (
        target.groupby(feature_series)
        .value_counts(normalize=True)
        .reset_index(name="Proportion")
    )

    # Generate default title
    if title is None:
        title = (
            f"Discriminative power of {feature_series.name} "
            f"on {target.name}"
        )

    # Plot discriminative power
    sns.catplot(
        data=counts,
        x=feature_series.name,
        y="Proportion",
        hue=target.name,
        kind="bar",
    ).set(title=title)


# endregion Plots Functions ----------------------------------------------------


# region Plots Functions with "lazy import" ------------------------------------

def plot_feature_space_projection(
    features: pd.DataFrame,
    projection: Literal["pca", "tsne", "umap"] = "pca",
    scaler: Transformer | None = None,
    anomaly_scores: ArrayLike | None = None,
    anomaly_threshold: float | None = None,
    random_state: int | None = None,
    title: str | None = None,
    figsize: tuple[int, int] = (10, 8),
) -> None:
    """
    Visualize the feature space using a two-dimensional projection.

    The feature matrix is projected onto two dimensions using PCA, t-SNE or
    UMAP. This visualization is intended for exploratory data analysis to
    inspect the overall geometry of the feature space, such as clusters,
    isolated observations or variations in local density.

    Optionally, anomaly scores can be displayed either as a continuous colour
    gradient or as a binary normal/anomaly classification using a decision
    threshold.

    The projection does not represent the decision boundary or behaviour of
    any anomaly detection model.

    Parameters
    ----------
    features : pd.DataFrame
        Feature matrix.

    projection : {"pca", "tsne", "umap"}, default="pca"
        Dimensionality reduction technique used for the projection.

    scaler : Transformer, optional
        Transformer implementing ``fit_transform()`` such as
        ``StandardScaler`` or ``RobustScaler``.

    anomaly_scores : ArrayLike, optional
        Anomaly scores associated with each observation. When provided
        without an anomaly threshold, the scores are displayed as a
        continuous colour gradient. When an anomaly threshold is also
        provided, observations are classified as normal or anomalous.

    anomaly_threshold : float, optional
        Threshold used to classify observations as anomalies.
        Observations with scores below the threshold are highlighted as
        anomalies.

    random_state : int, optional
        Random state used by the projection algorithm.

    title : str, optional
        Figure title.

    figsize : tuple[int, int], default=(10, 8)
        Figure size.

    Notes
    -----
    The ``"pca"`` and ``"tsne"`` projections require ``scikit-learn``.
    The ``"umap"`` projection requires ``umap-learn``.
    """

    if projection not in ("pca", "tsne", "umap"):
        raise ValueError(
            "projection must be one of {'pca', 'tsne', 'umap'}."
        )

    POINT_SIZE = 25
    ALPHA = 0.7

    X = features

    if scaler is not None:
        X = scaler.fit_transform(X)

    match projection:

        case "pca":

            try:
                from sklearn.decomposition import PCA
            except ImportError as exc:
                raise ImportError(
                    "PCA projection requires the 'scikit-learn' package."
                ) from exc

            reducer = PCA(
                n_components=2,
                random_state=random_state,
            )

        case "tsne":

            try:
                from sklearn.manifold import TSNE
            except ImportError as exc:
                raise ImportError(
                    "t-SNE projection requires the 'scikit-learn' package."
                ) from exc

            reducer = TSNE(
                n_components=2,
                init="pca",
                learning_rate="auto",
                random_state=random_state,
            )

        case "umap":

            try:
                import umap
            except ImportError as exc:
                raise ImportError(
                    "UMAP projection requires the 'umap-learn' package."
                ) from exc

            reducer = umap.UMAP(
                n_components=2,
                random_state=random_state,
            )

    X_proj = reducer.fit_transform(X)

    # ------------------------------------
    # VISUALIZACIÓN
    # ------------------------------------

    fig, ax = plt.subplots(figsize=figsize)

    if anomaly_scores is None:

        ax.scatter(
            X_proj[:, 0],
            X_proj[:, 1],
            s=POINT_SIZE,
            alpha=ALPHA,
        )

    elif anomaly_threshold is None:

        scatter = ax.scatter(
            X_proj[:, 0],
            X_proj[:, 1],
            c=anomaly_scores,
            cmap="inferno", # "viridis", "inferno", "plasma"
            s=POINT_SIZE,
            alpha=ALPHA,
        )

        fig.colorbar(
            scatter,
            ax=ax,
            label="Anomaly score",
        )

    else:

        anomaly_mask = np.asarray(anomaly_scores) <= anomaly_threshold

        ax.scatter(
            X_proj[~anomaly_mask, 0],
            X_proj[~anomaly_mask, 1],
            s=POINT_SIZE,
            alpha=ALPHA,
            label="Normal",
        )

        ax.scatter(
            X_proj[anomaly_mask, 0],
            X_proj[anomaly_mask, 1],
            s=POINT_SIZE,
            alpha=ALPHA,
            color="red",
            label="Anomaly",
        )

        ax.legend()


    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")

    # Oculta los valores de los ejes que no representan una variable real
    ax.set_xticks([])
    ax.set_yticks([])

    if title is None:

        title = f"{projection.upper()} projection"

    if projection == "pca":

        explained = reducer.explained_variance_ratio_.sum()

        title += f" (2D projection retains {explained:.1%} of the original information)"


    ax.set_title(title)

    ax.grid(alpha=0.3)

    fig.tight_layout()

    plt.show()

# endregion Plots Functions with "lazy import" ---------------------------------