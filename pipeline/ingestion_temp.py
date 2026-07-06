import os
import requests
import joblib
import numpy as np
import influxdb_client
# -- Modul bikin sndiri --
import request_data
import preprocess_data
import features_engineering
import data_transformation
from ingestion_from_prediction import query_api_nih
from time_fetcher import time_fetcher_wit
# ------------------------
from dotenv import load_dotenv
from influxdb_client.client.write_api import SYNCHRONOUS
load_dotenv()

bucket = os.getenv('bucket_name')
org = os.getenv('org_name')
token = os.getenv('token_value')
url = os.getenv('url_path')

client = influxdb_client.InfluxDBClient(
  url= url,
  token= token,
  org= org
)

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
df_final_solarman_for_inference = df_final_solarman.copy()
# Retrieve prediction data from previous day
prediction_df = query_api_nih(bucket, client)

mapping = {
    "DC Voltage PV1(V)": "DC Voltage PV1(V)(prediction)",
    "DC Voltage PV2(V)": "DC Voltage PV2(V)(prediction)",
    "DC Voltage PV3(V)": "DC Voltage PV3(V)(prediction)",
    "DC Voltage PV4(V)": "DC Voltage PV4(V)(prediction)",
    # "Battery Voltage(V)": "Battery Voltage(V)(prediction)",
    # "Battery Current(A)": "Battery Current(A)(prediction)",
    # "Battery Power(W)": "Battery Power(W)(prediction)",
    # "Leak Current(mA)": "Leak Current(mA)(prediction)",
    # "Radiator Temperature(℃)": "Radiator Temperature(℃)(prediction)",
}

for actual_col, pred_col in mapping.items():
    if pred_col not in prediction_df.columns:
        raise ValueError(f"Column '{pred_col}' not found in prediction data.")

    if len(df_final_solarman_for_inference) != len(prediction_df[pred_col]):
        raise ValueError(
            f"Length mismatch for {actual_col}: "
            f"df_final_solarman={len(df_final_solarman_for_inference)}, "
            f"prediction={len(prediction_df[pred_col])}"
        )

    df_final_solarman_for_inference[actual_col] = prediction_df[pred_col].to_numpy()

### -------------------------------------------------------- ### 
# 5. Pre Process Solcast Data
### -------------------------------------------------------- ### 

df_final_solcast = preprocess_data.solcast_preprocess(data_solcast, start_string, end_string)

### -------------------------------------------------------- ### 
# 6. Pre Process Solcast Data
### -------------------------------------------------------- ### 

df_merged_notnull = preprocess_data.merge_data_preprocess(df_final_solarman, df_final_solcast)
df_merged_notnull_for_inference = preprocess_data.merge_data_preprocess(df_final_solarman_for_inference, df_final_solcast)


### -------------------------------------------------------- ### 
# 7. Features Engineering (Adding Sin Cos for Datetime)
### -------------------------------------------------------- ### 

day = 60 * 60 * 24
week = day * 7
year = 365.2422 * day # https://www.grc.nasa.gov/www/k-12/Numbers/Math/Mathematical_Thinking/calendar_calculations.htm

df_merged_notnull = features_engineering.cyclic_datetime(df_merged_notnull, day, week, year)
df_merged_notnull_for_inference = features_engineering.cyclic_datetime(df_merged_notnull_for_inference, day, week, year)


### -------------------------------------------------------- ### 
# 8. Features Engineering (Adding Performance Ratio)
### -------------------------------------------------------- ### 

df_merged_notnull = features_engineering.add_performance_ratio(df_merged_notnull)
df_merged_notnull_for_inference = features_engineering.add_performance_ratio(df_merged_notnull_for_inference)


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

df_merged_iqr_for_inference = df_merged_notnull_for_inference.copy()
df_merged_iqr_for_inference[target_columns_IQR] = data_transformation.iqr_impute_tsdata(df_merged_iqr_for_inference[target_columns_IQR])

# 9.2. Reordering Columns (menyesuaikan dengan template saat melatih ML)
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
df_merged_reordered_for_inference = df_merged_iqr_for_inference[[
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
df_merged_reordered_for_inference[urutan_yang_benar] = robust_scaler.transform(df_merged_reordered_for_inference[urutan_yang_benar])


# 9.4. Min Max Scaling Transformation
# Cek Nilai infinite

print("Apakah ada nilai INF:", np.isinf(df_merged_reordered).values.any())
inf_columns = np.isinf(df_merged_reordered).sum()
print("\nJumlah nilai INF per kolom:")
print(inf_columns[inf_columns > 0])

# Min Max Process

min_max_scaler = joblib.load(config_path + 'min_max_scaler.joblib')
urutan_yang_benar_minmax = min_max_scaler.feature_names_in_ # Urutan kolom yg bnr
df_merged_reordered[urutan_yang_benar_minmax] = min_max_scaler.transform(df_merged_reordered[urutan_yang_benar_minmax])
df_merged_reordered_for_inference[urutan_yang_benar_minmax] = min_max_scaler.transform(df_merged_reordered_for_inference[urutan_yang_benar_minmax])
# print(df_merged_reordered.head())

# 9.5 Get rid of the last row so it could continue to the next one without create duplication

df_inference = df_merged_reordered_for_inference.iloc[:-1].copy()
df_dashboard = df_merged_iqr.iloc[:-1].copy()

### -------------------------------------------------------- ### 
# 10. Data Load 
### -------------------------------------------------------- ### 

# Columns yang harus INT
columns_to_int = ['air_temp', 'clearsky_gti', 'dhi', 'ghi', 'gti', 'dni']

# Convert ke INT
for col in columns_to_int:
    if col in df_dashboard.columns:
        df_dashboard[col] = df_dashboard[col].astype('int64')

# Semua kolom lain jadi FLOAT
numeric_columns = df_dashboard.select_dtypes(include=['int64', 'int32', 'int', 'float64']).columns
float_columns = [col for col in numeric_columns if col not in columns_to_int]
df_dashboard[float_columns] = df_dashboard[float_columns].astype('float64')

# Verify
print("Data types setelah conversion:")
print(df_dashboard.dtypes)

# 10.1 Load to InfluxDB for Dashboard in Grafana

write_api = client.write_api(write_options= SYNCHRONOUS)
write_api.write(
  bucket=bucket, 
  org=org, 
  record=df_dashboard, 
  data_frame_measurement_name= "plts_predictive_analytics_NM" # NM: North Maluku
  )
print("successfully write data to API")

# 10.2 Load to CSV for ML Inference Later
pipeline_path = os.getenv('pipeline_path')
end_unix = int(end_utc.timestamp())
df_inference.to_csv(pipeline_path + f'data_{end_unix}.csv')

