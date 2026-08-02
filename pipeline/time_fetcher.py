from datetime import datetime, timedelta, timezone

def time_fetcher_wit():
  WIT = timezone(timedelta(hours=9)) # UTC+9 Format (Waktu Indonesia Timur)
  now_WIT = datetime.now(WIT) # Now Time in WIT

  today_WIT = now_WIT.replace(
    hour = 0,
    minute = 0,
    second = 0,
    microsecond = 0
  ) # Ambil waktu hari ini jam 00:00:00 in WIT

  yesterday_WIT = today_WIT - timedelta(days = 1) # Yesterday in WIT

  start_utc = yesterday_WIT.astimezone(timezone.utc) # Convert to UTC
  end_utc = today_WIT.astimezone(timezone.utc) # Convert to UTC

  return start_utc, end_utc

start, stop = time_fetcher_wit()
print(f"Start: {start}")
print(f"Stop: {stop}")
