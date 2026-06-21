import pandas as pd
import logging

logger = logging.getLogger(__name__)

def solarman_preprocess(data, start_string, end_string, timezone='UTC'):

  """
  Preprocess Solarman API data
  
  Args:
    data: dict dari API response
    timezone: timezone untuk index (default: 'UTC')
  
  Returns:
    pd.DataFrame: processed data
    
  Raises:
    ValueError: jika data invalid
    KeyError: jika required keys hilang
  """
  
  # Validasi input
  if data is None:
    raise ValueError("Data cannot be None")
  
  if not isinstance(data, dict):
    raise ValueError(f"Expected dict, got {type(data)}")
  
  if 'paramDataList' not in data:
    raise KeyError("Missing 'paramDataList' in data")

  mapping_fitur = {
    'DCI_R': 'R-phase DCI(mA)(mA)',
    'B_MAX_V': 'battery cell maximum voltage(mV)',
    'B_left_cap1': 'SoC(%)',
    'AV1': 'AC Voltage R/U/A(V)',
    'Clk1': 'Leak Current(mA)',
    'DV1': 'DC Voltage PV1(V)',
    'DV2': 'DC Voltage PV2(V)',
    'DV3': 'DC Voltage PV3(V)',
    'DV4': 'DC Voltage PV4(V)',
    'B_P1': 'Battery Power(W)',
    '_PBT': 'Battery Power(W).1',
    'B_C1': 'Battery Current(A)',
    'V_BUSneg1': 'NBUS Voltage(V)',
    'EPAP': 'EPSR phase active power(W)',
    'UPS_P': 'UPS Load Power(W)',
    'E_Puse_t1': 'Total Consumption Power(W)',
    'B_V1': 'Battery Voltage(V)',
    'B_MIN_V': 'Minimum voltage of battery cell(mV)',
    'B_MIN_T': 'Minimum temperature of battery cell(℃)',
    'B_MAX_T': 'battery cell maximum temperature(℃)',
    'INV_MDU_T1': 'Inverter R phase Module Temp(℃)',
    'T_RDT1': 'Radiator Temperature(℃)',
    'RPEV': 'R phase EPS voltage(V)',
    'B_ST1': 'Battery Status'
  }

  try:
    # Normalize data
    df_long = pd.json_normalize(
      data["paramDataList"],
      record_path="dataList",
      meta=["collectTime"]
    )
    
    logger.info(f"Data normalized: {len(df_long)} rows")
    
    # Cek kolom yang diperlukan
    required_cols = ['key', 'value', 'collectTime']
    missing_cols = [col for col in required_cols if col not in df_long.columns]
    if missing_cols:
      raise KeyError(f"Missing columns: {missing_cols}")
    
    # Filter & deduplicate
    df_long_filtered = df_long[df_long['key'].isin(mapping_fitur.keys())].copy()
    
    if df_long_filtered.empty:
      logger.warning("No matching keys found after filtering")
      return pd.DataFrame()
    
    df_long_filtered.drop_duplicates(
      subset=['collectTime', 'key'], 
      keep='first', 
      inplace=True
    )
    
    # Pivot to wide format
    df_wide = df_long_filtered.pivot(
      index='collectTime', 
      columns='key', 
      values='value'
    )
    
    # timezone conversion
    try:
      df_wide.index = pd.to_datetime(df_wide.index.astype(int), unit='s')
      df_wide.index = df_wide.index.tz_localize(timezone)
    except Exception as e:
      logger.error(f"Error converting timestamp: {e}")
      raise ValueError(f"Invalid timestamp format: {e}")
    
    df_wide.index.name = 'Timestamp'
    df_wide.sort_index(inplace=True)
    df_wide.rename(columns=mapping_fitur, inplace=True)
    
    # One hote encoding
    kolom_numerik = [c for c in df_wide.columns if c != 'Battery Status']
    
    for col in kolom_numerik:
      failed_conversions = pd.to_numeric(
        df_wide[col], 
        errors='coerce'
      ).isna().sum()
      
      if failed_conversions > 0:
        logger.warning(
          f"Column '{col}': {failed_conversions} values couldn't convert to numeric"
        )
      
      df_wide[col] = pd.to_numeric(df_wide[col], errors='coerce')
    
    # Check jika 'Battery Status' ada sebelum get_dummies
    if 'Battery Status' not in df_wide.columns:
      logger.warning("'Battery Status' column not found, skipping encoding")
      df_final_solarman = df_wide.copy()
    else:
      df_final_solarman = pd.get_dummies(
        df_wide, 
        columns=['Battery Status'], 
        dtype='float64', 
        drop_first=True
      )
    
    # Safely check and create/drop columns
    if 'Battery Status_Static' not in df_final_solarman.columns:
      df_final_solarman['Battery Status_Static'] = 0.0
      logger.info("Created 'Battery Status_Static' column")
    
    if 'Battery Status_Charging' in df_final_solarman.columns:
      df_final_solarman = df_final_solarman.drop(
        ['Battery Status_Charging'], 
        axis=1
      )
      logger.info("Dropped 'Battery Status_Charging' column")

    try:
      df_final_solarman.index = df_final_solarman.index.astype('datetime64[us, UTC]')
      
    except Exception as e:
      logger.error(f"Error setting timezone/resolution to microsecond: {e}")
      raise ValueError(f"Failed to set timezone/resolution: {e}")
    
    logger.info(f"Processing complete: {len(df_final_solarman)} rows, {len(df_final_solarman.columns)} columns")
    return df_final_solarman
    
  except Exception as e:
    logger.error(f"Error during preprocessing: {e}", exc_info=True)
    raise

def solcast_preprocess(data, start_string, end_string):
  """
  Preprocess Solcast API data
  
  Args:
    data: dict dari Solcast API response
    start_string: start date string (e.g., '2024-01-01' atau '2024-01-01 12:00:00')
    end_string: end date string (e.g., '2024-01-31' atau '2024-01-31 23:59:59')
  
  Returns:
    pd.DataFrame: processed data dengan period_end sebagai index
    
  Raises:
    ValueError: jika data/parameter invalid
    KeyError: jika required keys hilang
  """
  
  if data is None:
    raise ValueError("Data cannot be None")
  
  if not isinstance(data, dict):
    raise ValueError(f"Expected dict, got {type(data)}")
  
  if 'estimated_actuals' not in data:
    raise KeyError("Missing 'estimated_actuals' in data")
  
  if not isinstance(data['estimated_actuals'], list):
    raise ValueError("'estimated_actuals' must be a list")
  
  if len(data['estimated_actuals']) == 0:
    logger.warning("'estimated_actuals' is empty")
    return pd.DataFrame()
  
  # Validasi parame date
  if not isinstance(start_string, str) or not isinstance(end_string, str):
    raise ValueError("start_string dan end_string harus berupa string")
  
  try:
    start_dt = pd.to_datetime(start_string)
    end_dt = pd.to_datetime(end_string)

  except Exception as e:
    raise ValueError(f"Invalid date format: {e}")
  
  if start_dt >= end_dt:
    raise ValueError(f"start_string ({start_dt}) harus lebih awal dari end_string ({end_dt})")
  
  try:
    df_long_solcast = pd.json_normalize(
      data['estimated_actuals'],
      meta=["period_end"]
    )
    
    logger.info(f"Data normalized: {len(df_long_solcast)} rows")
    
    # Check kolom yang diperlukan
    if 'period_end' not in df_long_solcast.columns:
      raise KeyError("Missing 'period_end' column in normalized data")
    
    try:
      df_long_solcast['period_end'] = pd.to_datetime(df_long_solcast['period_end'])

    except Exception as e:
      logger.error(f"Error converting period_end to datetime: {e}")
      raise ValueError(f"Invalid period_end format: {e}")
    
    # Sort, reset index, dan set period_end sebagai index
    df_final_solcast = (
      df_long_solcast
      .sort_values(by='period_end', ascending=True)
      .reset_index(drop=True)
      .copy()
    )
    
    df_final_solcast = df_final_solcast.set_index('period_end')
    
    # Convert parameter ke string format untuk loc filtering
    start_string_dbformat = str(start_dt)
    end_string_dbformat = str(end_dt)
    
    # Filter data berdasarkan date range
    try:
      df_final_solcast = df_final_solcast.loc[start_string_dbformat:end_string_dbformat]
    except KeyError:
      logger.warning(f"No data found between {start_string_dbformat} and {end_string_dbformat}")
      return df_final_solcast  # Return empty atau data yang ada
    
    if df_final_solcast.empty:
      logger.warning(f"No data found in range {start_string_dbformat} to {end_string_dbformat}")
    
    # timezone conversion to UTC
    try:
      df_final_solcast.index = df_final_solcast.index.astype('datetime64[us, UTC]')

    except Exception as e:
      logger.error(f"Error setting timezone: {e}")
      raise ValueError(f"Failed to set timezone: {e}")
    
    logger.info(
      f"Processing complete: {len(df_final_solcast)} rows, "
      f"date range {df_final_solcast.index.min()} to {df_final_solcast.index.max()}"
    )
    
    return df_final_solcast
    
  except Exception as e:
    logger.error(f"Error during solcast preprocessing: {e}", exc_info=True)
    raise

def merge_data_preprocess(data_final_solarman, data_final_solcast):
  """
  Merge Solarman dan Solcast data dengan linear interpolation untuk NaN values
  
  Args:
    data_final_solarman: pd.DataFrame dari solarman_preprocess()
    data_final_solcast: pd.DataFrame dari solcast_preprocess()
  
  Returns:
    pd.DataFrame: merged data dengan NaN values yang sudah diinterpolasi
    
  Raises:
    ValueError: jika input data invalid
    KeyError: jika required columns hilang
  """

  if data_final_solarman is None or data_final_solcast is None:
    raise ValueError("Input DataFrames cannot be None")
  
  if not isinstance(data_final_solarman, pd.DataFrame):
    raise ValueError(f"data_final_solarman harus DataFrame, got {type(data_final_solarman)}")
  
  if not isinstance(data_final_solcast, pd.DataFrame):
    raise ValueError(f"data_final_solcast harus DataFrame, got {type(data_final_solcast)}")
  
  if data_final_solarman.empty:
    raise ValueError("data_final_solarman is empty")
  
  if data_final_solcast.empty:
    raise ValueError("data_final_solcast is empty")
  
  # Validasi index (harus datetime)
  if not isinstance(data_final_solcast.index, pd.DatetimeIndex):
    raise ValueError("data_final_solcast index harus DatetimeIndex")
  
  if not isinstance(data_final_solarman.index, pd.DatetimeIndex):
    raise ValueError("data_final_solarman index harus DatetimeIndex")
  
  try:
    logger.info(
      f"Merging data: {len(data_final_solcast)} solcast rows + "
      f"{len(data_final_solarman)} solarman rows"
    )
    
    df_merged = pd.merge_asof(
      data_final_solcast,
      data_final_solarman,
      left_index=True,
      right_index=True,
      tolerance=pd.Timedelta(minutes=3),
      direction='nearest'
    )
    
    logger.info(f"Merge successful: {len(df_merged)} rows")
    
    # Safe column dropping - 'period'
    if 'period' in df_merged.columns:
      df_merged = df_merged.drop(['period'], axis=1)
      logger.info("Dropped 'period' column (static value)")
    else:
      logger.warning("Column 'period' not found, skipping drop")
    
    # ✅ Efficient NaN detection dan handling
    nan_count_before = df_merged.isna().sum().sum()
    
    if nan_count_before > 0:
      logger.warning(
        f"Detected {nan_count_before} NaN values. "
        f"Applying linear interpolation..."
      )
      
      try:
        df_merged_notnull = df_merged.interpolate(
          method='linear',
          limit_direction='both'
        )
        
        nan_count_after = df_merged_notnull.isna().sum().sum()
        logger.info(
          f"Interpolation complete. NaN values: {nan_count_before} → {nan_count_after}"
        )
        
        # Check jika masih ada NaN setelah interpolasi
        if nan_count_after > 0:
          logger.warning(
            f"Still {nan_count_after} NaN values after interpolation. "
            f"Consider using fillna() method."
          )
      
      except Exception as e:
        logger.error(f"Error during interpolation: {e}")
        raise ValueError(f"Interpolation failed: {e}")
    
    else:
      logger.info("No NaN values detected. Skipping interpolation.")
      df_merged_notnull = df_merged.copy()
    
    if 'zenith' in df_merged_notnull.columns:
      df_merged_notnull = df_merged_notnull.drop(['zenith'], axis=1)
      logger.info("Dropped 'zenith' column (not used in ML training)")
    else:
      logger.warning("Column 'zenith' not found, skipping drop")
    
    logger.info(
      f"Processing complete: {len(df_merged_notnull)} rows, "
      f"{len(df_merged_notnull.columns)} columns"
    )
    
    return df_merged_notnull
  
  except Exception as e:
    logger.error(f"Error during merge preprocessing: {e}", exc_info=True)
    raise



