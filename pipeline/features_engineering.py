import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

def cyclic_datetime(df_merged_notnull, SECONDS_PER_DAY, SECONDS_PER_WEEK, SECONDS_PER_YEAR):
  """
  Create cyclic datetime features untuk ML models
  
  Mengkonversi temporal information (day, week, year) menjadi cyclic features
  menggunakan sine & cosine transformation. Ini mempertahankan circular nature
  dari waktu (e.g., jam ke-23 dekat dengan jam ke-0).
  
  Args:
    df_merged_notnull: pd.DataFrame with DatetimeIndex
    SECONDS_PER_DAY: seconds of a day (integer)
    SECONDS_PER_WEEK: seconds of a week (integer)
    SECONDS_PER_YEAR: seconds of a year (integer)
  
  Returns:
    pd.DataFrame: dengan tambahan 6 cyclic columns:
      - Sin of a Day, Cos of a Day
      - Sin of Week, Cos of Week  
      - Sin of a Year, Cos of a Year
    
  Raises:
    ValueError: jika input invalid
    TypeError: jika input bukan DataFrame
  """

  if df_merged_notnull is None:
    raise ValueError("DataFrame cannot be None")
  
  if not isinstance(df_merged_notnull, pd.DataFrame):
    raise TypeError(f"Expected DataFrame, got {type(df_merged_notnull)}")
  
  if df_merged_notnull.empty:
    logger.warning("Input DataFrame is empty")
    return df_merged_notnull.copy()
  
  if not isinstance(df_merged_notnull.index, pd.DatetimeIndex): # Validate index type
    raise TypeError(
      f"Index must be DatetimeIndex, got {type(df_merged_notnull.index)}"
    )
  
  try:
    df = df_merged_notnull.copy()
    logger.info(f"Creating cyclic datetime features for {len(df)} rows")
    
    try:
      df['Seconds'] = df.index.map(pd.Timestamp.timestamp)

      if df['Seconds'].isna().any():
        raise ValueError("Timestamp conversion resulted in NaN values")
      
      logger.debug(f"Seconds column created (range: {df['Seconds'].min()} to {df['Seconds'].max()})")
      
    except Exception as e:
      logger.error(f"Error converting index to timestamp: {e}")
      raise ValueError(f"Failed to convert index to timestamp: {e}")
    
    # ✅ Create cyclic features untuk Day
    try:
      df['Sin of a Day'] = np.sin(df['Seconds'] * (2 * np.pi / SECONDS_PER_DAY))
      df['Cos of a Day'] = np.cos(df['Seconds'] * (2 * np.pi / SECONDS_PER_DAY))
      logger.debug("Day cyclic features created")
      
    except Exception as e:
      logger.error(f"Error creating Day cyclic features: {e}")
      raise ValueError(f"Failed to create Day features: {e}")
    
    # ✅ Create cyclic features untuk Week
    try:
      df['Sin of Week'] = np.sin(df['Seconds'] * (2 * np.pi / SECONDS_PER_WEEK))
      df['Cos of Week'] = np.cos(df['Seconds'] * (2 * np.pi / SECONDS_PER_WEEK))
      logger.debug("Week cyclic features created")
      
    except Exception as e:
      logger.error(f"Error creating Week cyclic features: {e}")
      raise ValueError(f"Failed to create Week features: {e}")
    
    # ✅ Create cyclic features untuk Year
    try:
      df['Sin of a Year'] = np.sin(df['Seconds'] * (2 * np.pi / SECONDS_PER_YEAR))
      df['Cos of a Year'] = np.cos(df['Seconds'] * (2 * np.pi / SECONDS_PER_YEAR))
      logger.debug("Year cyclic features created")
      
    except Exception as e:
      logger.error(f"Error creating Year cyclic features: {e}")
      raise ValueError(f"Failed to create Year features: {e}")
    
    try:
      df = df.drop(['Seconds'], axis=1) # Buang si Seconds krna dh gk kepake
      logger.debug("Seconds column dropped")

    except KeyError as e:
      logger.error(f"Seconds column not found: {e}")
      raise
    
    # ✅ Validate output (check no NaN introduced)
    new_cols = ['Sin of a Day', 'Cos of a Day', 'Sin of Week', 
                'Cos of Week', 'Sin of a Year', 'Cos of a Year']
    
    nan_check = df[new_cols].isna().sum().sum()
    if nan_check > 0:
      logger.warning(f"Created {nan_check} NaN values in cyclic features")
    
    # ✅ Validate values are in expected range (-1 to 1)
    for col in new_cols:
      min_val = df[col].min()
      max_val = df[col].max()
      
      if min_val < -1.1 or max_val > 1.1:  # Small tolerance for floating point
        logger.warning(
          f"Column '{col}': values outside [-1, 1] range "
          f"(min: {min_val:.4f}, max: {max_val:.4f})"
        )
    
    logger.info(
      f"Processing complete: {len(new_cols)} cyclic features added, "
      f"DataFrame shape: {df.shape}"
    )
    
    return df
    
  except Exception as e:
    logger.error(f"Error during cyclic datetime processing: {e}", exc_info=True)
    raise

def add_performance_ratio(df_merged_notnull):
  """
  Create performance_ratio of each pv.

  Args:
    df_merged_notnull: pd.DataFrame with DateTimeIndex

  Returns:
    pd.DataFrame with additional 4 columns:
      - Performance Ratio PV1
      - Performance Ratio PV2
      - Performance Ratio PV3
      - Performance Ratio PV4
  """

  if df_merged_notnull is None:
    raise ValueError("DataFrame cannot be None")
  
  if not isinstance(df_merged_notnull, pd.DataFrame):
    raise TypeError(f"Expected DataFrame, got {type(df_merged_notnull)}")
  
  if df_merged_notnull.empty:
    logger.warning("Input DataFrame is empty")
    return df_merged_notnull.copy()
  
  if not isinstance(df_merged_notnull.index, pd.DatetimeIndex): # Validate index type
    raise TypeError(
      f"Index must be DatetimeIndex, got {type(df_merged_notnull.index)}"
    )

  try:
    df_merged_notnull["Performance Ratio PV1"] = df_merged_notnull["DC Voltage PV1(V)"] / (df_merged_notnull["clearsky_gti"] + 1e-5)
    df_merged_notnull["Performance Ratio PV2"] = df_merged_notnull["DC Voltage PV2(V)"] / (df_merged_notnull["clearsky_gti"] + 1e-5)
    df_merged_notnull["Performance Ratio PV3"] = df_merged_notnull["DC Voltage PV3(V)"] / (df_merged_notnull["clearsky_gti"] + 1e-5)
    df_merged_notnull["Performance Ratio PV4"] = df_merged_notnull["DC Voltage PV4(V)"] / (df_merged_notnull["clearsky_gti"] + 1e-5)

    for i in range(1, 5):
      df_merged_notnull[f'Performance Ratio PV{i}'] = np.where(
        df_merged_notnull['clearsky_gti'] > 0.05,
        df_merged_notnull[f'Performance Ratio PV{i}'],
        0
    )

    return df_merged_notnull
  
  except Exception as e:
    logger.error(f"Error during performance ratio processing: {e}", exc_info=True)
    raise



