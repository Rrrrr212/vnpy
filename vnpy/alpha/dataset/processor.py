from datetime import datetime

import numpy as np
import polars as pl

from .utility import to_datetime
    """Time-series normalization"""
    _df: pl.DataFrame = df.fill_nan(None)

    if fit_start_time and fit_end_time:
        fit_start_time = to_datetime(fit_start_time)
        fit_end_time = to_datetime(fit_end_time)
        _df = _df.filter((pl.col("datetime") >= fit_start_time) & (pl.col("datetime") <= fit_end_time))
            pl.lit(np.nanmean(_df[name])).alias("mean"),
            pl.lit(np.nanstd(_df[name])).alias("std"),
        )

        df = df.with_columns(
            .alias(name)
        ).drop(["mean", "std"])

    return df

    """Drop feature columns"""
    return df.drop(names)


def process_cs_fill_na(df: pl.DataFrame, names: list[str] | None = None) -> pl.DataFrame:
    """Fill missing values with cross-sectional means"""
    _df: pl.DataFrame = df.fill_nan(None)

    if names is None:
        names = _df.columns[2:-1]

    for col in names:
        df = df.with_columns(
            _df.select(
                pl.col(col).fill_null(pl.col(col).mean().over("datetime")).alias(col)
            )
        )


def process_robust_zscore_norm(
    df: pl.DataFrame,
    fit_start_time: datetime | str | None = None,
    fit_end_time: datetime | str | None = None,
    clip_outlier: bool = True
) -> pl.DataFrame:
    """Robust Z-Score normalization"""
    _df: pl.DataFrame = df.fill_nan(None)

    if fit_start_time and fit_end_time:
        fit_start_time = to_datetime(fit_start_time)
        fit_end_time = to_datetime(fit_end_time)
        _df = _df.filter((pl.col("datetime") >= fit_start_time) & (pl.col("datetime") <= fit_end_time))

    cols = df.columns[2:-1]
    X = _df.select(cols).to_numpy()

    mean_train = np.nanmedian(X, axis=0)
                (pl.col(col) / pl.col("mad") / 1.4826).clip(-3, 3).alias(col)
    for name in cols:
        normalized_col = (
            (pl.col(name) - mean_train[cols.index(name)]) / std_train[cols.index(name)]
        ).cast(pl.Float64)

        if clip_outlier:
            normalized_col = normalized_col.clip(-3, 3)

        df = df.with_columns(normalized_col.alias(name))

    return df

                ((pl.col(col) - pl.col("mean")) / pl.col("std")).alias(col)

    _df = _df.with_columns([
        ((pl.col(col).rank("average").over("datetime") / pl.col("datetime").count().over("datetime")) - 0.5) * 3.46
        for col in names
    ])

    df = df.with_columns([

    return df
