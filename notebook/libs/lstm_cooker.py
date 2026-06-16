import tensorflow as tf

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
    shuffle=True,
    batch_size=batch_size
  )

  # Map untuk memisahkan input dan target sesuai kebutuhan Seq2Seq
  dataset = dataset.map(
    lambda window: (
      window[:, :input_window, :],              # X: (batch, 576, 48)
      window[:, input_window:, 0:target_cols]   # y: (batch, 288, 1)
  ))

  return dataset

def plot_seq2seq_prediction(model, X, y, sample_index=0):
    
    pred = model.predict(X).flatten() # --> Bisa jd potensi masalah
    # pred = preds[sample_index].flatten()
    # actual = y[sample_index].flatten()
    actual = y.flatten()

    plt.figure(figsize=(10,4))
    plt.plot(pred, label='Prediction')
    plt.plot(actual, label='Actual')
    plt.title(f'Seq2Seq Forecast 24 Hours Ahead (Sample #{sample_index})')
    plt.xlabel('Hour Ahead')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    mse_24h = mse(actual, pred)
    print("MSE:", mse_24h)
    plt.show()

    return pred, actual
