import pandas as pd

original_columns = [
  'relative_humidity', 'R-phase DCI(mA)(mA)',
  'battery cell maximum voltage(mV)', 'SoC(%)', 'AC Voltage R/U/A(V)',
  'Leak Current(mA)', 'dhi', 'air_temp', 'Battery Status_Discharging',
  'cloud_opacity', 'Battery Status_Static', 'DC Voltage PV4(V)',
  'DC Voltage PV1(V)', 'DC Voltage PV3(V)', 'DC Voltage PV2(V)',
  'Battery Power(W)', 'Battery Power(W).1', 'Battery Current(A)',
  'NBUS Voltage(V)', 'EPSR phase active power(W)', 'UPS Load Power(W)',
  'Total Consumption Power(W)', 'Battery Voltage(V)',
  'Minimum voltage of battery cell(mV)',
  'Minimum temperature of battery cell(℃)',
  'battery cell maximum temperature(℃)',
  'Inverter R phase Module Temp(℃)', 'Radiator Temperature(℃)',
  'R phase EPS voltage(V)', 'clearsky_gti', 'ghi', 'gti', 'dni',
  'Sin of a Day', 'Cos of a Day', 'Sin of Week', 'Cos of Week',
  'Sin of a Year', 'Cos of a Year', 'Performance Ratio PV1',
  'Performance Ratio PV2', 'Performance Ratio PV3',
  'Performance Ratio PV4'
  ]

def reordering_the_data(df_pv, df_inv, df_bat, target_cols_pv, target_cols_inv, target_cols_bat):

  df_dummy_pv = pd.DataFrame(
    0,
    index=range(df_pv.shape[0] * df_pv.shape[1]),
    columns=original_columns
  )

  df_dummy_inv = pd.DataFrame(
    0,
    index=range(df_inv.shape[0] * df_inv.shape[1]),
    columns=original_columns
  )

  df_dummy_bat = pd.DataFrame(
    0,
    index=range(df_bat.shape[0] * df_bat.shape[1]),
    columns=original_columns
  )

  df_dummy_pv[target_cols_pv] = df_pv.reshape(-1, df_pv.shape[-1])
  df_dummy_inv[target_cols_inv] = df_inv.reshape(-1, df_inv.shape[-1])
  df_dummy_bat[target_cols_bat] = df_bat.reshape(-1, df_bat.shape[-1])

  return df_dummy_pv, df_dummy_inv, df_dummy_bat



