def query_api_nih(bucket, client):
    query_api = client.query_api()
    query = f'\
    import "date"\
    \
    t_local_zero = date.truncate(\
        t: date.sub(d: 9h, from: now()),\
        unit: 1d,\
    )\
    start = date.add(d: -9h, to: t_local_zero)\
    stop = date.add(d: 24h, to: start)\
    from(bucket:"{bucket}")\
    |> range(start: start, stop: stop)\
    |> filter(fn:(r) => r._measurement == "plts_predictive_analytics_NM")\
    |> filter(fn:(r) => \
        r._field == "DC Voltage PV1(V)(prediction)" or\
        r._field == "DC Voltage PV2(V)(prediction)" or\
        r._field == "DC Voltage PV3(V)(prediction)" or\
        r._field == "DC Voltage PV4(V)(prediction)" or\
        r._field == "Battery Voltage(V)(prediction)" or\
        r._field == "Battery Current(A)(prediction)" or\
        r._field == "Battery Power(W)(prediction)" or\
        r._field == "Leak Current(mA)(prediction)" or\
        r._field == "Radiator Temperature(℃)(prediction)"\
    )\
    |> pivot(\
        rowKey: ["_time"],\
        columnKey: ["_field"],\
        valueColumn: "_value"\
    )'

    result = query_api.query_data_frame(query=query)

    return result