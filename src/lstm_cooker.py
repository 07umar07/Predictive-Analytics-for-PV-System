import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error as mse

def make_seq2seq_dataset(df, input_window=576, output_window=288, batch_size=32, target_cols = 0):
  """
  df = Dataset in Pandas,
  input_window = window size of time series,
  output_window = window size of output prediction or targeting,
  batch_sze = Size of batch for parsing the data,
  target_cols = column which model would predict the output.
  """

  dataset = tf.keras.preprocessing.timeseries_dataset_from_array(
    data=df,
    targets=None,
    sequence_length=input_window + output_window,
    sequence_stride=1,
    shuffle= False, # Klo val dan test false aja
    batch_size=batch_size
  )

  # Map untuk memisahkan input dan target sesuai kebutuhan Seq2Seq
  dataset = dataset.map(
    lambda window: (
      window[:, :input_window, :],              # X: (batch, 576, 48)
      window[:, input_window:, 0:target_cols]   # y: (batch, 288, 1)
  ))

  return dataset

def plot_seq2seq_prediction(model, X_batch, y_batch, sample_index=0):
    """
    Memplot prediksi Seq2Seq untuk SATU sampel tertentu dari dalam batch.
    
    X_batch: Tensor/Array Input dengan shape (batch_size, input_window, features)
    y_batch: Tensor/Array Target dengan shape (batch_size, output_window, target_cols)
    sample_index: Indeks data dalam batch yang ingin di-plot (0 sampai batch_size-1)
    """
    # 1. Ambil satu sampel dari batch untuk input X, lalu tambah dimensi batch (1, 576, features) 
    # karena model.predict() selalu mengekspektasikan format batch.
    single_X = X_batch[sample_index:sample_index+1] 
    
    # 2. Lakukan prediksi. Output model akan berbentuk (1, 288, target_cols)
    pred_batch = model.predict(single_X)
    
    # 3. Ambil hasil prediksi dan aktual untuk sampel ini, lalu ratakan (.flatten) 
    # agar menjadi array 1 dimensi (288,) yang siap di-plot.
    pred = pred_batch[0].flatten()
    actual = y_batch[sample_index].numpy().flatten() # .numpy() digunakan jika y_batch berbentuk EagerTensor

    # 4. Proses Visualisasi
    plt.figure(figsize=(10,4))
    plt.plot(pred, label='Prediction', color='red')
    plt.plot(actual, label='Actual', color='blue')
    plt.title(f'Seq2Seq Forecast 24 Hours Ahead (Sample #{sample_index})')
    plt.xlabel('Hour Ahead')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    
    # Hitung MSE untuk sampel ini saja
    mse_24h = mse(actual, pred)
    print(f"MSE untuk Sample #{sample_index}: {mse_24h}")
    plt.show()

    return pred, actual

