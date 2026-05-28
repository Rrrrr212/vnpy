from datetime import datetime

import numpy as np
import polars as pl

from .utility import to_datetime


def _feature_columns(df: pl.DataFrame, names: list[str] | None = None) -> list[str]:
    if names is not None:
        return [name for name in names if name in df.columns]

    if "label" in df.columns:
        return list(df.columns[2:-1])

    return list(df.columns[2:])


def _cast_feature_columns(df: pl.DataFrame, names: list[str]) -> pl.DataFrame:
    if not names:
        return df

    return df.with_columns([
        pl.col(name).cast(pl.Float64, strict=False).fill_nan(None).alias(name)
        for name in names
    ])


def process_replace_inf(
    df: pl.DataFrame,
    names: list[str] | None = None,
    value: float | None = None
) -> pl.DataFrame:
    """Replace positive and negative infinity values."""
    names = _feature_columns(df, names)
    df = _cast_feature_columns(df, names)

    expressions: list[pl.Expr] = []
    for name in names:
        expr = pl.when(pl.col(name).is_infinite()).then(value).otherwise(pl.col(name)).alias(name)
        expressions.append(expr)

    return df.with_columns(expressions) if expressions else df


def process_fill_na(
    df: pl.DataFrame,
    names: list[str] | None = None,
    value: float = 0.0
) -> pl.DataFrame:
    """Fill null and NaN values with a scalar."""
    names = _feature_columns(df, names)
    df = _cast_feature_columns(df, names)

    expressions = [pl.col(name).fill_null(value).alias(name) for name in names]
    return df.with_columns(expressions) if expressions else df


def process_drop_na(df: pl.DataFrame, subset: list[str] | None = None) -> pl.DataFrame:
    """Drop rows that contain null or NaN values on the selected columns."""
    if subset is None:
        subset = ["label"] if "label" in df.columns else _feature_columns(df)

    subset = [name for name in subset if name in df.columns]
    if not subset:
        return df

    df = _cast_feature_columns(df, subset)
    return df.drop_nulls(subset=subset)


def process_drop_feature(df: pl.DataFrame, names: list[str]) -> pl.DataFrame:
    """Drop selected feature columns."""
    names = [name for name in names if name in df.columns]
    if not names:
        return df
    return df.drop(names)


def process_cs_fill_na(df: pl.DataFrame, names: list[str] | None = None) -> pl.DataFrame:
    """Fill missing values with cross-sectional mean, then global median, then zero."""
    names = _feature_columns(df, names)
    df = _cast_feature_columns(df, names)
    if not names:
        return df

    filled_df = df
    medians_df = df.select([
        pl.col(name).median().alias(name)
        for name in names
    ])
    medians = medians_df.row(0, named=True)

    expressions: list[pl.Expr] = []
    for name in names:
        fallback = medians.get(name)
        if fallback is None or not np.isfinite(fallback):
            fallback = 0.0

        expr = (
            pl.col(name)
            .fill_null(pl.col(name).mean().over("datetime"))
            .fill_null(float(fallback))
            .fill_null(0.0)
            .alias(name)
        )
        expressions.append(expr)

    filled_df = filled_df.with_columns(expressions)
    return filled_df


def process_ts_norm(
    df: pl.DataFrame,
    fit_start_time: datetime | str | None = None,
    fit_end_time: datetime | str | None = None,
    names: list[str] | None = None,
    clip_outlier: bool = False,
    clip_value: float = 5.0
) -> pl.DataFrame:
    """Apply time-series z-score normalization using fit-period statistics."""
    names = _feature_columns(df, names)
    df = _cast_feature_columns(df, names)
    if not names:
        return df

    fit_df = df
    if fit_start_time and fit_end_time:
        start = to_datetime(fit_start_time)
        end = to_datetime(fit_end_time)
        fit_df = fit_df.filter((pl.col("datetime") >= start) & (pl.col("datetime") <= end))

    X = fit_df.select(names).to_numpy()
    means = np.nanmean(X, axis=0)
    stds = np.nanstd(X, axis=0)

    means = np.where(np.isfinite(means), means, 0.0)
    stds = np.where(np.isfinite(stds) & (stds > 1e-12), stds, 1.0)

    expressions: list[pl.Expr] = []
    for idx, name in enumerate(names):
        expr = ((pl.col(name) - float(means[idx])) / float(stds[idx])).cast(pl.Float64)
        if clip_outlier:
            expr = expr.clip(-clip_value, clip_value)
        expressions.append(expr.alias(name))

    return df.with_columns(expressions)


def process_robust_zscore_norm(
    df: pl.DataFrame,
    fit_start_time: datetime | str | None = None,
    fit_end_time: datetime | str | None = None,
    names: list[str] | None = None,
    clip_outlier: bool = True,
    clip_value: float = 5.0
) -> pl.DataFrame:
    """Apply robust z-score normalization using median and MAD statistics."""
    names = _feature_columns(df, names)
    df = _cast_feature_columns(df, names)
    if not names:
        return df

    fit_df = df
    if fit_start_time and fit_end_time:
        start = to_datetime(fit_start_time)
        end = to_datetime(fit_end_time)
        fit_df = fit_df.filter((pl.col("datetime") >= start) & (pl.col("datetime") <= end))

    X = fit_df.select(names).to_numpy()
    medians = np.nanmedian(X, axis=0)
    mad = np.nanmedian(np.abs(X - medians), axis=0) * 1.4826

    medians = np.where(np.isfinite(medians), medians, 0.0)
    mad = np.where(np.isfinite(mad) & (mad > 1e-12), mad, 1.0)

    expressions: list[pl.Expr] = []
    for idx, name in enumerate(names):
        expr = ((pl.col(name) - float(medians[idx])) / float(mad[idx])).cast(pl.Float64)
        if clip_outlier:
            expr = expr.clip(-clip_value, clip_value)
        expressions.append(expr.alias(name))

    return df.with_columns(expressions)


def process_cs_norm(df: pl.DataFrame, names: list[str] | None = None) -> pl.DataFrame:
    """Apply cross-sectional z-score normalization for each timestamp."""
    names = _feature_columns(df, names)
    df = _cast_feature_columns(df, names)
    if not names:
        return df

    expressions: list[pl.Expr] = []
    for name in names:
        mean_expr = pl.col(name).mean().over("datetime")
        std_expr = pl.col(name).std().over("datetime")
        safe_std_expr = pl.when(std_expr.abs() > 1e-12).then(std_expr).otherwise(1.0)
        expressions.append(((pl.col(name) - mean_expr) / safe_std_expr).cast(pl.Float64).alias(name))

    return df.with_columns(expressions)


def process_cs_rank_norm(df: pl.DataFrame, names: list[str] | None = None) -> pl.DataFrame:
    """Apply cross-sectional rank normalization to approximately standard scale."""
    names = _feature_columns(df, names)
    df = _cast_feature_columns(df, names)
    if not names:
        return df

    expressions: list[pl.Expr] = []
    count_expr = pl.len().over("datetime")
    for name in names:
        rank_expr = pl.col(name).rank("average").over("datetime")
        expressions.append((((rank_expr / count_expr) - 0.5) * 3.46).cast(pl.Float64).alias(name))

    return df.with_columns(expressions)
