import numpy as np
import pandas as pd
from pathlib import Path
import zipfile

def load_data(data_path, member=None):
  if str(data_path).endswith(".zip"):
    with zipfile.ZipFile(data_path) as archive:
      return pd.read_csv(archive.open(member))
  return pd.read_csv(data_path)

def check_file_presence(data_path):
  path = Path(data_path)

  return{
    "file_exists" : bool(path.is_file()),
    "file_nonempty" : bool(path.is_file() and path.stat().st_size > 0)
  }

def check_schema(df):
  expected_columns = (
        ["Time"]
        + [f"V{i}" for i in range(1, 29)]
        + ["Amount", "Class"]
    )
  
  return{
    "schema_ok" : bool(df.columns.tolist() == expected_columns),
    "columns" : [str(column) for column in df.columns.tolist()]
  }

def check_types(df):
  num_df = df.apply(pd.to_numeric, errors="coerce")

  return{
    "all_numeric": bool(num_df.notna().all().all()),
    "class_values_valid": bool(pd.to_numeric(df["Class"].isin([0, 1]).all()))
    }

def check_finite(df):
  num_df = df.apply(pd.to_numeric, errors="coerce")

  return{
    "no_nan_inf" : bool(np.isfinite(num_df.to_numpy()).all())
  }

def check_row_count(df):
  return{
    "row_count" : int(len(df))
  }

def check_fraud_rate(df):
  fraud_count = int((df["Class"] == 1).sum())
  fraud_rate = fraud_count / len(df)

  return{
    "fraud_count" : fraud_count,
    "fraud_rate" : fraud_rate,
    "fraud_rate_near_expected" : bool(0.00165 <= fraud_rate <= 0.00175)
  }

def check_time_range_order(df):
  times = df["Time"]

  return{
    "time_nonnegative" : bool((times >= 0).all()),
    "time_max_valid" : bool((times <= 172800).all()),
    "time_sorted" : bool(times.is_monotonic_increasing)
  }

def check_amount_distribution(df):
  amounts = df["Amount"]

  return{
    "amount_nonnegative" : bool((amounts >= 0).all()),
    "mean_gt_median" : bool(amounts.mean() > amounts.median())
  }

def check_temporal_split(df):
  from src.split import temporal_split

  train, test = temporal_split(df)

  train_time_max = train["Time"].max()
  test_time_min = test["Time"].min()

  return {
    "train_rows": int(len(train)),
    "test_rows": int(len(test)),
    "train_time_max": float(train_time_max) if not train.empty else None,
    "test_time_min": float(test_time_min) if not test.empty else None,
    "train_before_test": bool(
      not train.empty
      and not test.empty
      and train_time_max < test_time_min
    ),
    "train_has_fraud": bool((train["Class"] == 1).any()),
    "test_has_fraud": bool((test["Class"] == 1).any())
  }