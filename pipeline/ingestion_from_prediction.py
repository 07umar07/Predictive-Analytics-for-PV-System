def query_api_nih(bucket, client, start, stop):
    query_api = client.query_api()
    query = f'''
    from(bucket:"{bucket}")
    |> range(start: {start.isoformat()}, stop: {stop.isoformat()})
    |> filter(fn:(r) => r._measurement == "plts_predictive_analytics_NM")
    |> filter(fn:(r) =>
        r._field == "DC Voltage PV1(V)(prediction)" or
        r._field == "DC Voltage PV2(V)(prediction)" or
        r._field == "DC Voltage PV3(V)(prediction)" or
        r._field == "DC Voltage PV4(V)(prediction)" or
        r._field == "Battery Voltage(V)(prediction)" or
        r._field == "Battery Current(A)(prediction)" or
        r._field == "Battery Power(W)(prediction)" or
        r._field == "Leak Current(mA)(prediction)" or
        r._field == "Radiator Temperature(℃)(prediction)"
    )
    |> pivot(
        rowKey: ["_time"],
        columnKey: ["_field"],
        valueColumn: "_value"
    )
    '''
    result = query_api.query_data_frame(query=query)
    return result

# Panggil dengan start/stop dari time_fetcher_wit
# start, stop = time_fetcher_wit()
# df = query_api_nih("nama_bucket", client, start, stop)
# print(df.head())
