from pathlib import Path
import pandas as pd


# Путь к папке с данными
DATA_PATH = Path("data_train")


def load_data() -> pd.DataFrame:
    """
    Автоматически ищет все parquet-файлы
    и объединяет их в один DataFrame.
    """

    parquet_files = list(DATA_PATH.rglob("*.parquet"))

    print("=" * 50)
    print(f"Найдено parquet файлов: {len(parquet_files)}")
    print("=" * 50)

    dataframes = []

    for file in parquet_files:
        print(f"Загружается: {file}")

        df = pd.read_parquet(file)

        print(f"Строк: {len(df)}")

        dataframes.append(df)

    result = pd.concat(dataframes, ignore_index=True)

    return result


def main():

    print("\nЗагрузка данных...\n")

    df = load_data()

    print("\n")
    print("=" * 50)
    print("ИНФОРМАЦИЯ О ДАННЫХ")
    print("=" * 50)

    print(f"Количество строк: {len(df)}")
    print(f"Количество столбцов: {len(df.columns)}")

    print("\nСТОЛБЦЫ:\n")

    for column in df.columns:
        print(column)

    print("\nПЕРВЫЕ 5 СТРОК:\n")

    print(df.head())


if __name__ == "__main__":
    main()