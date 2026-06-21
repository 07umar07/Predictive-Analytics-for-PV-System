import os
import requests
import request_data
import preprocess_data
import features_engineering
import data_transformation
from dotenv import load_dotenv
from time_fetcher import time_fetcher_wit
load_dotenv()

### -------------------------------------------------------- ### 
# 1. Fetch Time
### -------------------------------------------------------- ### 

start_utc, end_utc = time_fetcher_wit()


### -------------------------------------------------------- ### 
# 2. Fetch Solarman Data
### -------------------------------------------------------- ### 

start_unix = int(start_utc.timestamp())
end_unix = int(end_utc.timestamp())
api_token_solarman = os.getenv('api_token_solarman')
data_solarman = request_data.request_data_solarman(api_token_solarman, start_unix, end_unix)


### -------------------------------------------------------- ### 
# 3. Fetch Solcast Data
### -------------------------------------------------------- ### 

start_string = start_utc.strftime("%Y%m%dT%H:%M:%SZ")
end_string = end_utc.strftime("%Y%m%dT%H:%M:%SZ")
api_token_solcast = os.getenv("api_token_solcast")
latitude_pv = os.getenv("latitude_pv")
longitude_pv = os.getenv("longitude_pv")
data_solcast = request_data.request_data_solcast(api_token_solcast, latitude_pv, longitude_pv, start_string)


### -------------------------------------------------------- ### 
# 4. Pre Process Solarman Data
### -------------------------------------------------------- ### 

df_final_solarman = preprocess_data.solarman_preprocess(data_solarman, start_unix, end_unix)

### -------------------------------------------------------- ### 
# 5. Pre Process Solcast Data
### -------------------------------------------------------- ### 

df_final_solcast = preprocess_data.solcast_preprocess(data_solcast, start_string, end_string)

### -------------------------------------------------------- ### 
# 6. Pre Process Solcast Data
### -------------------------------------------------------- ### 

df_merged_notnull = preprocess_data.merge_data_preprocess(df_final_solarman, df_final_solcast)


### -------------------------------------------------------- ### 
# 7. Features Engineering (Adding Sin Cos for Datetime)
### -------------------------------------------------------- ### 

day = 60 * 60 * 24
week = day * 7
year = 365.2422 * day # https://www.grc.nasa.gov/www/k-12/Numbers/Math/Mathematical_Thinking/calendar_calculations.htm

df_merged_notnull = features_engineering.cyclic_datetime(df_merged_notnull, day, week, year)
# print(df_merged_notnull.columns)


### -------------------------------------------------------- ### 
# 8. Features Engineering (Adding Performance Ratio) - UNTESTED
### -------------------------------------------------------- ### 

df_merged_notnull = features_engineering.add_performance_ratio(df_merged_notnull)
print(df_merged_notnull.head())
print(df_merged_notnull.columns)


### -------------------------------------------------------- ### 
# 9. Data Transformation
### -------------------------------------------------------- ### 

# 9.1 IQR - UNTESTED

target_columns_IQR = [
  "Battery Voltage(V)",
  "battery cell maximum voltage(mV)",
  "Minimum voltage of battery cell(mV)"
]

df_merged_iqr = df_merged_notnull.copy()
df_merged_iqr[target_columns_IQR] = data_transformation.iqr_impute_tsdata(df_merged_iqr[target_columns_IQR])

print(df_merged_iqr.head())

# 9.2. Reordering Columns (menyesuaikan dengan template saat melatih ML) - UNTESTED
df_merged_reordered = df_merged_iqr[[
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
  ]].copy()

# 9.3. Robust Scaling Transformation
config_path = os.getenv('config')
robust_scaler = joblib.load(config_path + 'robust_scaler.joblib')
urutan_yang_benar = robust_scaler.feature_names_in_ # Urutan kolom yg bnr
df_merged_reordered[urutan_yang_benar] = robust_scaler.transform(df_merged_reordered[urutan_yang_benar])

print(df_merged_reordered.head())

# 9.4. Min Max Scaling Transformation - UNTESTED
# Cek Nilai infinite
print("Apakah ada nilai INF:", np.isinf(df_merged_reordered).values.any())
inf_columns = np.isinf(df_merged_reordered).sum()
print("\nJumlah nilai INF per kolom:")
print(inf_columns[inf_columns > 0])

# Min Max Process
min_max_scaler = joblib.load(config_path + 'min_max_scaler.joblib')
urutan_yang_benar_minmax = min_max_scaler.feature_names_in_ # Urutan kolom yg bnr
df_merged_reordered[df_merged_reordered.columns] = min_max_scaler.transform(df_merged_reordered)
print(df_merged_reordered.head())


