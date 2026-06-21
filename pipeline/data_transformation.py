import pandas as pd

def iqr_impute_tsdata(df):
  """
  Imputing the data

  Args:
    df: pd.DataFrame
  
  Returns:
    df: pd.DataFrame, with converted value to IQR
  """

  if df is None:
    raise ValueError("DataFrame cannot be None")
  
  if not isinstance(df, pd.DataFrame):
    raise TypeError(f"Expected DataFrame, got {type(df)}")
  
  if df.empty:
    logger.warning("Input DataFrame is empty")
    return df.copy()

  try:
    rolling_window = df.rolling(window = '24h', min_periods= 1)
    Q1 = rolling_window.quantile(0.25)
    Q3 = rolling_window.quantile(0.75)
    IQR = Q3 - Q1

    lower_limit = Q1 - (3 * IQR)
    upper_limit = Q3 + (3 * IQR)

    return df.clip(lower = lower_limit, upper = upper_limit)

  except Exception as e:
    logger.error(f"Error during imputing the Data Frame: {e}", exc_info=True)
    raise

