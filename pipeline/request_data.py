import requests
import logging

logger = logging.getLogger(__name__)

def request_data_solarman(api_token_solarman, start_unix, end_unix):

  headers = {
    'Authorization': f'bearer {api_token_solarman}',
    'Content-Type': 'application/json',
  }

  params = {
      'appId': '3024071725661824',
      'language': 'en',
      '': '',
  }

  json_data = {
      'deviceSn': 'F01257000590',
      'startTime': f'{start_unix}',
      'endTime': f'{end_unix}',
      'timeType': 5,
  }

  try:
    response_solarman = requests.post('https://globalapi.solarmanpv.com/device/v1.0/historical', params=params, headers=headers, json=json_data)
    data = response_solarman.json()
    logger.info("Data retrieved successfully")
    return data
  
  except requests.exceptions.RequestException as e:
    logger.error(f"Request failed: {e}")
    raise

def request_data_solcast(api_token_solcast, latitude_pv, longitude_pv, start_string):

  headers = {
    'Authorization': f'Bearer {api_token_solcast}',
  }
  output_parameters = 'air_temp,clearsky_gti,cloud_opacity,dhi,dni,ghi,gti,relative_humidity,zenith'

  response_solcast = requests.get(
      f'https://api.solcast.com.au/data/live/radiation_and_weather?latitude={latitude_pv}&longitude={longitude_pv}&start={start_string}&duration=P1D&period=PT5M&format=json&time_zone=utc&output_parameters={output_parameters}&tilt=0&array_type=horizontal_single_axis',
      headers=headers,
  )

  try:
    data_solcast = response_solcast.json()
    return data_solcast
  
  except:
    logger.error(f"Request failed: {e}")
    raise
