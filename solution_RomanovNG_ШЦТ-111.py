from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DATA_PATH = Path("data_train")
OUTPUT_DIR = Path("output")
PLOTS_DIR = OUTPUT_DIR / "plots"

OUTPUT_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)


def load_data() -> pd.DataFrame:
    parquet_files = list(DATA_PATH.rglob("*.parquet"))

    dataframes = []

    for file in parquet_files:
        dataframes.append(
            pd.read_parquet(file)
        )

    df = pd.concat(
        dataframes,
        ignore_index=True
    )

    return df
def preprocess(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df = df[df["BrandinDelivery"] == 1]

    df = df.dropna(
        subset=[
            "CategoryNameDelivery",
            "Brand",
            "SubjectID",
            "Weight"
        ]
    )

    df["researchdate"] = pd.to_datetime(
        df["researchdate"]
    )

    return df
def preprocess(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df = df[df["BrandinDelivery"] == 1]

    df = df.dropna(
        subset=[
            "CategoryNameDelivery",
            "Brand",
            "SubjectID",
            "Weight"
        ]
    )

    df["researchdate"] = pd.to_datetime(
        df["researchdate"]
    )

    return df
def build_daily_ots(df: pd.DataFrame) -> pd.DataFrame:

    daily_ots = (
        df.groupby(
            [
                "researchdate",
                "Brand",
                "SubjectID",
                "CategoryNameDelivery"
            ]
        )
        .agg(
            daily_ots=("Weight", "sum")
        )
        .reset_index()
    )

    brand_day = (
        daily_ots.groupby(
            [
                "researchdate",
                "Brand"
            ]
        )
        .agg(
            brand_day_ots=("daily_ots", "sum")
        )
        .reset_index()
    )

    daily_ots = daily_ots.merge(
        brand_day,
        on=[
            "researchdate",
            "Brand"
        ],
        how="left"
    )

    daily_ots["daily_ots"] = daily_ots["daily_ots"].astype(float)
    daily_ots["brand_day_ots"] = daily_ots["brand_day_ots"].astype(float)

    daily_ots["share"] = (
        daily_ots["daily_ots"]
        /
        daily_ots["brand_day_ots"]
    )

    return daily_ots
def detect_anomalies(
    daily_ots: pd.DataFrame
):

    ots_threshold = daily_ots[
        "daily_ots"
    ].quantile(0.999)

    peak_threshold = daily_ots[
        "brand_day_ots"
    ].quantile(0.999)

    daily_ots["high_ots"] = (
        daily_ots["daily_ots"]
        >= ots_threshold
    )

    daily_ots["high_share"] = (
        daily_ots["share"]
        >= 0.5
    )

    daily_ots["high_peak"] = (
        daily_ots["brand_day_ots"]
        >= peak_threshold
    )

    daily_ots["is_anomaly"] = (
        daily_ots["high_ots"]
        &
        (
            daily_ots["high_share"]
            |
            daily_ots["high_peak"]
        )
    )

    return daily_ots, peak_threshold
def main():

    df = load_data()

    df = preprocess(df)

    daily_ots = build_daily_ots(df)

    daily_ots, peak_threshold = detect_anomalies(
        daily_ots
    )

    anomalies = daily_ots[
        daily_ots["is_anomaly"]
    ].copy()

    anomalies.to_csv(
        OUTPUT_DIR / "anomalies.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(
        "Всего наблюдений:",
        len(daily_ots)
    )

    print(
        "Аномалий:",
        len(anomalies)
    )

    print(
        "Файл сохранён."
    )


if __name__ == "__main__":
    main()