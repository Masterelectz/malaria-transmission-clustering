"""Preprocessing pipeline for malaria surveillance & entomological features."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


@dataclass
class PreprocessingResult:
    raw_selected: pd.DataFrame
    cleaned_df: pd.DataFrame
    processed_df: pd.DataFrame
    feature_names: list[str]
    imputation_method: str
    scaler_method: str
    log_transformed_cols: list[str]
    clipped_outliers: bool
    outliers_before: pd.DataFrame
    outliers_after: pd.DataFrame
    derived_features: list[str]
    pca_applied: bool
    pca_variance_ratio: list[float]


def detect_iqr_outliers(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Detect outliers per feature using the 1.5 * IQR rule."""
    rows = []
    for col in feature_cols:
        series = df[col].dropna()
        if series.empty:
            rows.append(
                {
                    "feature": col,
                    "q1": np.nan,
                    "q3": np.nan,
                    "lower_bound": np.nan,
                    "upper_bound": np.nan,
                    "outlier_count": 0,
                    "outlier_pct": 0.0,
                }
            )
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (series < lower) | (series > upper)
        count = int(outlier_mask.sum())
        rows.append(
            {
                "feature": col,
                "q1": round(q1, 3),
                "q3": round(q3, 3),
                "lower_bound": round(lower, 3),
                "upper_bound": round(upper, 3),
                "outlier_count": count,
                "outlier_pct": round((count / len(series)) * 100.0, 2),
            }
        )
    return pd.DataFrame(rows)


def _compute_entomological_risk_index(df: pd.DataFrame) -> pd.Series:
    """Compute a 0-100 composite Entomological Risk Index from available vector indicators."""
    candidates = [
        "anopheles_density",
        "biting_rate",
        "sporozoite_rate",
        "EIR",
        "insecticide_resistance_pct",
    ]
    present = [c for c in candidates if c in df.columns]
    if not present:
        return pd.Series(0.0, index=df.index)
    normed = MinMaxScaler().fit_transform(df[present])
    return pd.Series(normed.mean(axis=1) * 100.0, index=df.index, name="entomological_risk_index")


def run_preprocessing(
    df: pd.DataFrame,
    feature_cols: list[str],
    imputation_method: str = "median",
    scaler_method: str = "standard",
    apply_log1p: bool = True,
    skew_threshold: float = 1.0,
    clip_iqr: bool = False,
    create_eri: bool = False,
    apply_pca: bool = False,
    pca_components: int | None = None,
) -> PreprocessingResult:
    """Impute missing values, optionally cap IQR outliers, derive ERI, scale, and optionally apply PCA."""
    work_df = df[feature_cols].copy()
    outliers_before = detect_iqr_outliers(work_df, feature_cols)

    # 1. Imputation
    if imputation_method == "knn":
        imputer = KNNImputer(n_neighbors=5)
        imputed_arr = imputer.fit_transform(work_df)
    elif imputation_method == "mean":
        imputer = SimpleImputer(strategy="mean")
        imputed_arr = imputer.fit_transform(work_df)
    else:
        imputer = SimpleImputer(strategy="median")
        imputed_arr = imputer.fit_transform(work_df)

    cleaned_df = pd.DataFrame(imputed_arr, columns=feature_cols, index=df.index)

    # 2. Optional IQR outlier capping
    if clip_iqr:
        for col in feature_cols:
            q1 = cleaned_df[col].quantile(0.25)
            q3 = cleaned_df[col].quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                cleaned_df[col] = cleaned_df[col].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)

    outliers_after = detect_iqr_outliers(cleaned_df, feature_cols)

    # 3. Optional derived feature: Entomological Risk Index
    derived_features: list[str] = []
    active_cols = list(feature_cols)
    if create_eri:
        cleaned_df["entomological_risk_index"] = _compute_entomological_risk_index(cleaned_df)
        derived_features.append("entomological_risk_index")
        active_cols.append("entomological_risk_index")

    # 4. Optional log1p transform for right-skewed non-negative variables
    transformed_df = cleaned_df[active_cols].copy()
    log_cols: list[str] = []
    if apply_log1p:
        for col in active_cols:
            if (transformed_df[col] >= 0).all() and transformed_df[col].skew() >= skew_threshold:
                transformed_df[col] = np.log1p(transformed_df[col])
                log_cols.append(col)

    # 5. Feature scaling
    if scaler_method == "robust":
        scaler = RobustScaler()
    elif scaler_method == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()

    scaled_arr = scaler.fit_transform(transformed_df)
    processed_df = pd.DataFrame(scaled_arr, columns=active_cols, index=df.index)

    # 6. Optional PCA dimensionality reduction
    pca_variance_ratio: list[float] = []
    if apply_pca:
        n_comp = min(pca_components or len(active_cols), len(active_cols), len(df))
        pca = PCA(n_components=n_comp, random_state=42)
        pcs = pca.fit_transform(processed_df)
        pca_cols = [f"PC{i + 1}" for i in range(n_comp)]
        processed_df = pd.DataFrame(pcs, columns=pca_cols, index=df.index)
        pca_variance_ratio = [float(v) for v in pca.explained_variance_ratio_]

    return PreprocessingResult(
        raw_selected=work_df,
        cleaned_df=cleaned_df,
        processed_df=processed_df,
        feature_names=active_cols,
        imputation_method=imputation_method,
        scaler_method=scaler_method,
        log_transformed_cols=log_cols,
        clipped_outliers=clip_iqr,
        outliers_before=outliers_before,
        outliers_after=outliers_after,
        derived_features=derived_features,
        pca_applied=apply_pca,
        pca_variance_ratio=pca_variance_ratio,
    )
