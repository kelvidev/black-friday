import re
import pandas as pd
import config


def normalize_name(name):
    name = str(name).strip().lower()
    name = re.sub(r"[^0-9a-z]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name


def normalize_columns(df):
    df = df.copy()
    df.columns = [normalize_name(c) for c in df.columns]
    return df


def drop_id_columns(df):
    keep = []
    for c in df.columns:
        if any(tok == c or c.endswith("_" + tok) or c.startswith(tok + "_") for tok in config.ID_LIKE):
            continue
        keep.append(c)
    return df[keep]


def load_dataset(path=None):
    path = path or config.RAW_CSV
    df = pd.read_csv(path)
    df = normalize_columns(df)
    df = drop_id_columns(df)
    df = df.dropna(axis=0, how="any").reset_index(drop=True)
    return df


if __name__ == "__main__":
    data = load_dataset()
    print("Linhas:", len(data))
    print("Colunas:", list(data.columns))
    print(data.head())
