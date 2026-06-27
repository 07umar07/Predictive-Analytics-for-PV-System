import pandas as pd


def plot_multivariate_predictions(predictions, column_names, indeks_prediksi):
    """
    Fungsi untuk membuat grafik subplot dari prediksi multi-variate.

    Parameter:
    - predictions: Array numpy prediksi dari model dengan shape (1, time_steps, features)
    - column_names: List berisi nama-nama kolom target
    - component_name: String nama komponen (contoh: "Inverter") untuk judul
    """

    data_predicted = pd.DataFrame(
        predictions,
        index = indeks_prediksi,
        columns= column_names
    )

    return data_predicted