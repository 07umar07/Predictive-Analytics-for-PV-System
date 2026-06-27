import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import joblib
import sklearn
import time_fetcher
import predictions_plot
import inverse_transforming_data
import gc
import influxdb_client
import write_influx
from influxdb_client.client.write_api import SYNCHRONOUS
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error
from dotenv import load_dotenv
load_dotenv()

ml_model_path = os.getenv('ml_model_path')

model_pv_nonTD = load_model(ml_model_path + 'lstmseq2seq_NonTD_PV.keras')
model_inv_nonTD = load_model(ml_model_path + 'lstmseq2seq_NonTD_INV.keras')
model_bat_nonTD = load_model(ml_model_path + 'lstmseq2seq_NonTD_BAT.keras')


# 1. RETRIEVE THE DATA

working_folder = os.getenv('pipeline_path')
csv_files = []
for file in os.listdir(working_folder):
  if file.endswith(".csv"):
    full_path = os.path.join(working_folder, file)
    csv_files.append(full_path)

csv_files_sorted = sorted(csv_files, key=os.path.getmtime, reverse=True)
top_2_csv = csv_files_sorted[:2]
df1 = pd.read_csv(top_2_csv[0], parse_dates= ['period_end'])
df2 = pd.read_csv(top_2_csv[1], parse_dates= ['period_end'])
df = pd.concat([df1, df2])
df = df.set_index('period_end')
df = df.sort_index(ascending=True)

# 2. PARSING DATA

target_cols_pv = [
  'DC Voltage PV1(V)', 'DC Voltage PV2(V)', 'DC Voltage PV3(V)', 'DC Voltage PV4(V)',
  'Performance Ratio PV1', 'Performance Ratio PV2', 'Performance Ratio PV3', 'Performance Ratio PV4',
]

target_cols_inv = [
  'Radiator Temperature(℃)', 'Leak Current(mA)',
]

target_cols_bat = [
  'Battery Voltage(V)', 'Battery Current(A)', 'Battery Power(W)',
]

other_columns_pv = [col for col in df.columns if col not in target_cols_pv]
other_columns_inv = [col for col in df.columns if col not in target_cols_inv]
other_columns_bat = [col for col in df.columns if col not in target_cols_bat]

df_reordered_pv = df[target_cols_pv + other_columns_pv].copy()
df_reordered_bat = df[target_cols_bat + other_columns_bat].copy()
df_reordered_inv = df[target_cols_inv + other_columns_inv].copy()

input_pv = df_reordered_pv.values.reshape(1, df_reordered_pv.shape[0], df_reordered_pv.shape[1])
input_inv = df_reordered_inv.values.reshape(1, df_reordered_inv.shape[0], df_reordered_inv.shape[1])
input_bat = df_reordered_bat.values.reshape(1, df_reordered_bat.shape[0], df_reordered_bat.shape[1])

# 3. INFERENCE

predictions_pv_NonTD = model_pv_nonTD.predict(input_pv)
predictions_inv_NonTD = model_inv_nonTD.predict(input_inv)
predictions_bat_NonTD = model_bat_nonTD.predict(input_bat)
print(predictions_pv_NonTD.shape)

# 4. INVERSE TRANSFORM THE DATA

df_dummy_pv, df_dummy_inv, df_dummy_bat = inverse_transforming_data.reordering_the_data(
  predictions_pv_NonTD, 
  predictions_inv_NonTD, 
  predictions_bat_NonTD,
  target_cols_pv,
  target_cols_inv,
  target_cols_bat
  )

original_columns = inverse_transforming_data.original_columns

# 4.1. Min Max Transform

config_path = os.getenv('config')
min_max_scaler = joblib.load(config_path + 'min_max_scaler.joblib')
urutan_min_max = min_max_scaler.feature_names_in_

min_max_inversed_pv = min_max_scaler.inverse_transform(df_dummy_pv)
min_max_inversed_inv = min_max_scaler.inverse_transform(df_dummy_inv)
min_max_inversed_bat = min_max_scaler.inverse_transform(df_dummy_bat)

df_semifinal_pv = pd.DataFrame(min_max_inversed_pv, columns = original_columns)
df_semifinal_inv = pd.DataFrame(min_max_inversed_inv, columns = original_columns)
df_semifinal_bat = pd.DataFrame(min_max_inversed_bat, columns = original_columns)

# 4.2. Robust Scaler

robust_scaler = joblib.load(config_path + 'robust_scaler.joblib')
urutan_yang_benar = robust_scaler.feature_names_in_ 
df_semifinal_pv[urutan_yang_benar] = robust_scaler.inverse_transform(df_semifinal_pv[urutan_yang_benar])
df_semifinal_inv[urutan_yang_benar] = robust_scaler.inverse_transform(df_semifinal_inv[urutan_yang_benar])
df_semifinal_bat[urutan_yang_benar] = robust_scaler.inverse_transform(df_semifinal_bat[urutan_yang_benar])

# 4.3. Hapus Sampah yang Tidak Perlu
del df_dummy_pv
del df_dummy_inv
del df_dummy_bat
del min_max_inversed_bat
del min_max_inversed_inv
del min_max_inversed_pv

gc.collect()

# 4.4. Ambil Kolom Yang Perlu Aja, yang Dummy Dibuang

df_final_pv = df_semifinal_pv[target_cols_pv]
df_final_inv = df_semifinal_inv[target_cols_inv]
df_final_bat = df_semifinal_bat[target_cols_bat]
print(f"PV Final: {df_final_pv.shape}")
# print(f"INV Final: {df_final_inv.head()}")
# print(f"BAT Final: {df_final_bat.head()}")


# 5. ADD TIME INDEX TO DATA, AND ADD "(prediction)" to every column 

_, waktu_start_inference = time_fetcher.time_fetcher_wit()
indeks_prediksi = pd.date_range(start=f"{waktu_start_inference}", periods=288, freq="5min", tz="UTC")

df_final_pv.index = indeks_prediksi
df_final_inv.index = indeks_prediksi
df_final_bat.index = indeks_prediksi

df_final_pv = df_final_pv.rename(
  columns={col : f"{col}(prediction)" for col in target_cols_pv}
)

df_final_inv = df_final_inv.rename(
  columns={col : f"{col}(prediction)" for col in target_cols_inv}
)

df_final_bat = df_final_bat.rename(
  columns={col : f"{col}(prediction)" for col in target_cols_bat}
)


# 6. LOAD THE DATA TO INFLUXDB

bucket = os.getenv('bucket_name')
org = os.getenv('org_name')
token = os.getenv('token_value')
url = os.getenv('url_path')
write_influx.write_to_influx(df_final_pv, bucket, org, token, url)
write_influx.write_to_influx(df_final_inv, bucket, org, token, url)
write_influx.write_to_influx(df_final_bat, bucket, org, token, url)


# # 6.1. Load to CSV for ML Inference Later
# pipeline_path = os.getenv('pipeline_path')
# waktu_start_inference_unix = int(waktu_start_inference.timestamp())
# df_inference.to_csv(pipeline_path + f'inference_data_{waktu_start_inference_unix}.csv')










