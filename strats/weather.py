import requests
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta
import time
from sklearn.model_selection import train_test_split, GridSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer
import joblib
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
import warnings
warnings.filterwarnings('ignore')

# File paths
DATA_DIR = "weather_data"
MODEL_PATH = os.path.join(DATA_DIR, "weather_model.pkl")
PIPELINE_PATH = os.path.join(DATA_DIR, "preprocessing_pipeline.pkl")
HISTORICAL_DATA_PATH = os.path.join(DATA_DIR, "historical_weather.csv")
PREDICTION_LOG_PATH = os.path.join(DATA_DIR, "prediction_log.csv")
EXTERNAL_FORECAST_PATH = os.path.join(DATA_DIR, "external_forecasts.csv")
DAILY_NORMALS_PATH = os.path.join(DATA_DIR, "daily_normals.csv")

# API Keys (loaded from environment variables)
NOAA_API_KEY = os.environ.get("NOAA_API_KEY")
OWM_API_KEY = os.environ.get("OWM_API_KEY")

# Ensure data directory exists
os.makedirs(DATA_DIR, exist_ok=True)

def fetch_noaa_data(start_date, end_date, station_id="GHCND:USW00094728", dataset="GHCND", datatype="TMAX"):
    """Fetch temperature data from NOAA API with more parameter options"""
    print(f"DEBUG: Attempting to fetch NOAA data from {start_date} to {end_date}")
    
    # List of backup stations in case primary fails
    backup_stations = [
        "GHCND:USW00094789",  # Central Park
        "GHCND:USW00014732",  # LaGuardia Airport
        "GHCND:USW00094741"   # JFK Airport
    ]
    
    # IMPORTANT: NOAA API expects dates in THEIR timezone (UTC)
    # First, get today's date in UTC
    # For safety, we'll consider "today" to be "yesterday" in terms of UTC time
    today_utc = (datetime.utcnow() - timedelta(days=1)).date()
    
    print(f"DEBUG: Today in UTC-adjusted time (yesterday): {today_utc}")
    
    # Ensure we're not requesting future data in NOAA's view
    if end_date > today_utc:
        original_end_date = end_date
        end_date = today_utc
        print(f"DEBUG: Adjusted end_date from {original_end_date} to {end_date} for NOAA API")
    
    if start_date > today_utc:
        print(f"WARNING: Start date {start_date} is after available data cutoff {today_utc}")
        return pd.DataFrame(columns=['date', 'temperature_fahrenheit'])
    
    if start_date > end_date:
        print(f"ERROR: Invalid date range: start_date {start_date} is after end_date {end_date}")
        return pd.DataFrame(columns=['date', 'temperature_fahrenheit'])
    
    # Try primary station first
    stations_to_try = [station_id] + backup_stations
    
    for current_station in stations_to_try:
        print(f"Trying station: {current_station}")
        
        noaa_url = "https://www.ncdc.noaa.gov/cdo-web/api/v2/data"
        
        noaa_params = {
            'datasetid': dataset,
            'stationid': current_station,
            'startdate': start_date.strftime('%Y-%m-%d'),
            'enddate': end_date.strftime('%Y-%m-%d'),
            'datatypeid': datatype,
            'limit': 1000,
            'units': 'standard'  # Use standard units (Fahrenheit for temperature)
        }
        
        noaa_headers = {
            'token': NOAA_API_KEY
        }
        
        try:
            # Add a sleep to respect rate limits
            time.sleep(1.0)  # Sleep for 1 second between API calls
            
            response = requests.get(noaa_url, params=noaa_params, headers=noaa_headers)
            
            print(f"DEBUG: NOAA API response status: {response.status_code}")
            
            if response.status_code == 200:
                data = response.json()
                
                # Check if results exist
                if 'results' in data and len(data['results']) > 0:
                    df = pd.json_normalize(data['results'])
                    
                    # Convert temperature from tenths of degrees C to F if needed
                    if datatype == "TMAX" or datatype == "TMIN" or datatype == "TAVG":
                        if 'value' in df.columns:
                            # If value is already in tenth of degrees C, convert to F
                            df['temperature_fahrenheit'] = (df['value'] / 10 * 9/5) + 32
                        else:
                            print(f"Warning: 'value' column not found in NOAA data from {current_station}")
                            print(f"DEBUG: Available columns: {df.columns.tolist()}")
                            # Try next station
                            continue
                    
                    df['date'] = pd.to_datetime(df['date']).dt.date
                    print(f"DEBUG: Successfully fetched {len(df)} records from NOAA using station {current_station}")
                    print(f"DEBUG: Date range in data: {df['date'].min()} to {df['date'].max()}")
                    return df[['date', 'temperature_fahrenheit']]
                else:
                    print(f"No data found for station {current_station}, date range {start_date} to {end_date}")
                    # Try next station
                    continue
            elif response.status_code == 429:
                print(f"Rate limit exceeded for station {current_station}. Waiting before retry...")
                time.sleep(2.0)  # Sleep for 2 seconds on rate limit error
                continue
            else:
                print(f"NOAA API Error for station {current_station}: {response.status_code}")
                print(f"Error details: {response.text}")
                # Try next station
                continue
        except Exception as e:
            print(f"Error fetching NOAA data from station {current_station}: {e}")
            # Try next station
            continue
    
    # If we get here, all stations failed
    print("All NOAA stations failed to provide data")
    return pd.DataFrame(columns=['date', 'temperature_fahrenheit'])

def fetch_daily_normals():
    """Fetch or create daily temperature normals for NYC
    In a production system, this would fetch actual NCDC daily normals data
    Here we're creating a more precise version using a combination of monthly averages
    and a more sophisticated smoothing algorithm
    """
    # Check if we already have the daily normals file
    if os.path.exists(DAILY_NORMALS_PATH):
        return pd.read_csv(DAILY_NORMALS_PATH)
    
    # Monthly average high temperatures for New York City (°F)
    monthly_normals = {
        1: 39.2,  # January
        2: 42.2,  # February
        3: 50.1,  # March
        4: 61.6,  # April
        5: 71.8,  # May
        6: 80.3,  # June
        7: 85.3,  # July
        8: 83.6,  # August
        9: 76.5,  # September
        10: 65.0, # October
        11: 54.4, # November
        12: 43.9  # December
    }
    
    # Create a more precise daily normal dataset using spline interpolation
    # Start by creating a DataFrame with mid-month values
    months = list(monthly_normals.keys())
    temps = [monthly_normals[m] for m in months]
    
    # Create mid-month dates for a non-leap year
    mid_month_dates = [f"2021-{m:02d}-15" for m in months]
    
    # Create DataFrame with mid-month values
    mid_month_df = pd.DataFrame({
        'date': pd.to_datetime(mid_month_dates),
        'temperature': temps
    })
    
    # Add December and January points across the year boundary for continuity
    # Previous December
    mid_month_df = pd.concat([
        pd.DataFrame({
            'date': [pd.to_datetime("2020-12-15")],
            'temperature': [monthly_normals[12]]
        }),
        mid_month_df
    ])
    
    # Next January
    mid_month_df = pd.concat([
        mid_month_df,
        pd.DataFrame({
            'date': [pd.to_datetime("2022-01-15")],
            'temperature': [monthly_normals[1]]
        })
    ])
    
    # Sort by date
    mid_month_df = mid_month_df.sort_values('date')
    
    # Create a continuous date range for a year
    daily_dates = pd.date_range(start="2021-01-01", end="2021-12-31")
    
    # Use cubic spline interpolation to create smooth daily values
    from scipy.interpolate import CubicSpline
    cs = CubicSpline(
        x=mid_month_df['date'].astype(np.int64) // 10**9,  # Convert to Unix timestamps
        y=mid_month_df['temperature']
    )
    
    # Create daily normals with interpolated values
    daily_normals = pd.DataFrame({
        'date': daily_dates,
        'day_of_year': daily_dates.dayofyear,
        'month': daily_dates.month,
        'day': daily_dates.day,
        'temperature_normal': cs(daily_dates.astype(np.int64) // 10**9)
    })
    
    # Handle leap year February 29 - interpolate between Feb 28 and Mar 1
    feb29_normal = (
        daily_normals[(daily_normals['month'] == 2) & (daily_normals['day'] == 28)]['temperature_normal'].values[0] +
        daily_normals[(daily_normals['month'] == 3) & (daily_normals['day'] == 1)]['temperature_normal'].values[0]
    ) / 2
    
    # Add February 29
    feb29 = pd.DataFrame({
        'date': [pd.Timestamp("2020-02-29")],  # Use leap year
        'day_of_year': [60],  # Day of year for Feb 29 in leap year
        'month': [2],
        'day': [29],
        'temperature_normal': [feb29_normal]
    })
    
    # Add Feb 29 to daily_normals
    daily_normals = pd.concat([daily_normals, feb29])
    
    # Sort by month and day for consistency
    daily_normals = daily_normals.sort_values(['month', 'day'])
    
    # Keep only the columns we need
    daily_normals = daily_normals[['month', 'day', 'temperature_normal']]
    
    # Save to CSV for future use
    daily_normals.to_csv(DAILY_NORMALS_PATH, index=False)
    
    return daily_normals

def get_daily_normal(month, day):
    """Get the daily normal temperature for a specific day"""
    # Load daily normals data
    daily_normals = fetch_daily_normals()
    
    # Find the normal for the specific day
    normal = daily_normals[(daily_normals['month'] == month) & (daily_normals['day'] == day)]
    
    if normal.empty:
        # If day not found (shouldn't happen, but just in case)
        if month == 2 and day == 29:
            # For leap day, get Feb 28 instead
            normal = daily_normals[(daily_normals['month'] == 2) & (daily_normals['day'] == 28)]
        else:
            # Default to monthly average as fallback
            monthly_averages = daily_normals.groupby('month')['temperature_normal'].mean()
            return monthly_averages.get(month, 50.0)  # Default to 50°F if all else fails
    
    return normal['temperature_normal'].values[0]

def fetch_noaa_data_iteratively(end_date, days_to_fetch=30, data_types=None):
    """Fetch NOAA data in smaller chunks to handle API limitations with multiple data types"""
    all_data = pd.DataFrame()
    
    # Default to just TMAX if no data types specified
    if data_types is None:
        data_types = ["TMAX"]
    
    # Fetch data in 7-day chunks to avoid API limitations
    for i in range(0, days_to_fetch, 7):
        chunk_end = end_date - timedelta(days=i)
        chunk_start = chunk_end - timedelta(days=min(7, days_to_fetch - i))
        
        print(f"Fetching data chunk from {chunk_start} to {chunk_end}...")
        
        # Fetch each data type
        for data_type in data_types:
            chunk_data = fetch_noaa_data(chunk_start, chunk_end, datatype=data_type)
            
            if not chunk_data.empty:
                # Rename the temperature column to reflect the data type
                if data_type == "TMAX":
                    column_name = "max_temperature_fahrenheit"
                elif data_type == "TMIN":
                    column_name = "min_temperature_fahrenheit"
                elif data_type == "TAVG":
                    column_name = "avg_temperature_fahrenheit"
                else:
                    column_name = f"{data_type.lower()}_fahrenheit"
                
                chunk_data = chunk_data.rename(columns={"temperature_fahrenheit": column_name})
                
                # Merge with existing data
                if all_data.empty:
                    all_data = chunk_data
                else:
                    # Merge on date with explicit suffixes to prevent duplicate columns
                    all_data = pd.merge(
                        all_data, 
                        chunk_data, 
                        on="date", 
                        how="outer",
                        suffixes=('', '_new')  # Use empty string for left columns and _new for right columns
                    )
                    
                    # If there are any _new columns, they are duplicates and should be handled
                    new_columns = [col for col in all_data.columns if col.endswith('_new')]
                    for col in new_columns:
                        base_col = col[:-4]  # Remove the _new suffix
                        # Use the non-NaN values from the new column to fill NaNs in the base column
                        mask = all_data[base_col].isna() & ~all_data[col].isna()
                        all_data.loc[mask, base_col] = all_data.loc[mask, col]
                        # Drop the duplicate column
                        all_data = all_data.drop(columns=[col])
            
            # Brief pause to avoid overwhelming the API
            time.sleep(0.5)
    
    return all_data

def fetch_current_weather():
    """Fetch current weather data from OpenWeatherMap"""
    owm_url = "https://api.openweathermap.org/data/2.5/weather"
    
    owm_params = {
        'q': 'New York',
        'appid': OWM_API_KEY,
        'units': 'imperial'  # Get in Fahrenheit directly
    }
    
    try:
        response = requests.get(owm_url, params=owm_params)
        
        if response.status_code == 200:
            data = response.json()
            
            # Add more detailed weather information
            weather_data = {
                'date': datetime.now().date(),
                'cloud_cover': data["clouds"]["all"],
                'humidity': data["main"]["humidity"],
                'wind_speed_mph': data["wind"]["speed"],
                'pressure': data["main"]["pressure"],
                'current_temp_f': data["main"]["temp"],
                'feels_like_f': data["main"]["feels_like"],
                'visibility': data.get("visibility", 10000) / 1000,  # Convert to km
                'weather_condition': data["weather"][0]["main"],
                'weather_description': data["weather"][0]["description"]
            }
            
            # Add wind direction if available
            if "wind" in data and "deg" in data["wind"]:
                weather_data["wind_direction"] = data["wind"]["deg"]
            
            # Add precipitation if available
            if "rain" in data and "1h" in data["rain"]:
                weather_data["precipitation_1h"] = data["rain"]["1h"]
            
            return weather_data
        else:
            print(f"OpenWeatherMap API Error: {response.status_code}")
            print(response.text)
            return None
    except Exception as e:
        print(f"Error fetching current weather: {e}")
        return None

def fetch_owm_historical(date):
    """Fetch historical weather data from OpenWeatherMap"""
    # New York coordinates
    lat = 40.7128
    lon = -74.0060
    
    # The OWM historical API requires Unix timestamp
    dt = int(datetime.combine(date, datetime.min.time()).timestamp())
    
    url = "https://api.openweathermap.org/data/3.0/onecall/timemachine"
    params = {
        'lat': lat,
        'lon': lon,
        'dt': dt,
        'appid': OWM_API_KEY,
        'units': 'imperial'
    }
    
    try:
        response = requests.get(url, params=params)
        if response.status_code == 200:
            data = response.json()
            
            # Find max temperature from hourly data
            if 'hourly' in data and len(data['hourly']) > 0:
                max_temp = max([hour_data['temp'] for hour_data in data['hourly']])
                
                print(f"Successfully fetched OWM historical data for {date}: {max_temp}°F")
                
                return pd.DataFrame({
                    'date': [date],
                    'temperature_fahrenheit': [max_temp]
                })
            else:
                print("No hourly data found in OWM response")
                return pd.DataFrame()
        else:
            print(f"OWM Historical API error: {response.status_code}")
            print(f"Error details: {response.text}")
            return pd.DataFrame()
    except Exception as e:
        print(f"Error fetching OWM historical data: {e}")
        return pd.DataFrame()

def fetch_multiple_forecasts():
    """Fetch weather forecasts from multiple sources and blend them"""
    forecasts = []
    
    # 1. Fetch OpenWeatherMap forecast
    owm_forecast = fetch_owm_forecast()
    if not owm_forecast.empty:
        owm_forecast['source'] = 'openweathermap'
        forecasts.append(owm_forecast)
        print(f"Successfully fetched OWM forecast with {len(owm_forecast)} days of data")
    else:
        print("Warning: Failed to fetch OpenWeatherMap forecast")
    
    # Note: In a real system, you would add more forecast sources here
    # For example:
    # - Weather.gov API (National Weather Service)
    # - AccuWeather API
    # - weatherapi.com
    # - etc.
    
    # If no forecasts are available, return empty DataFrame
    if not forecasts:
        print("No forecast data available from any source")
        return pd.DataFrame()
    
    # Combine all forecasts
    all_forecasts = pd.concat(forecasts)
    
    # Group by date and source, then aggregate
    # First make sure date is a proper datetime
    all_forecasts['date'] = pd.to_datetime(all_forecasts['date'])
    
    # Group and aggregate
    try:
        grouped = all_forecasts.groupby(['date', 'source']).agg({
            'temp_f': 'max',
            'humidity': 'mean',
            'wind_speed_mph': 'mean',
            'cloud_cover': 'mean',
            'pressure': 'mean'
        }).reset_index()
        
        # If we have multiple sources, create a blended forecast
        if len(forecasts) > 1:
            # Group by date to average across sources
            blended = grouped.groupby('date').agg({
                'temp_f': 'mean',
                'humidity': 'mean',
                'wind_speed_mph': 'mean',
                'cloud_cover': 'mean',
                'pressure': 'mean'
            }).reset_index()
            blended['source'] = 'blended'
            
            # Add the blended forecast back to the grouped data
            grouped = pd.concat([grouped, blended])
        
        return grouped
    except Exception as e:
        print(f"Error processing forecasts: {e}")
        # Return the raw forecasts as a fallback
        return all_forecasts

def fetch_owm_forecast():
    """Fetch detailed weather forecast from OpenWeatherMap"""
    forecast_url = "https://api.openweathermap.org/data/2.5/forecast"
    
    forecast_params = {
        'q': 'New York',
        'appid': OWM_API_KEY,
        'units': 'imperial'  # Get in Fahrenheit directly
    }
    
    try:
        response = requests.get(forecast_url, params=forecast_params)
        
        if response.status_code == 200:
            data = response.json()
            forecasts = []
            
            for item in data['list']:
                dt = datetime.fromtimestamp(item['dt'])
                forecast = {
                    'date': dt.date(),
                    'time': dt.time(),
                    'temp_f': item['main']['temp'],
                    'feels_like_f': item['main']['feels_like'],
                    'humidity': item['main']['humidity'],
                    'pressure': item['main']['pressure'],
                    'wind_speed_mph': item['wind']['speed'],
                    'wind_direction': item['wind'].get('deg', None),
                    'cloud_cover': item['clouds']['all'],
                    'weather_condition': item['weather'][0]['main'],
                    'weather_description': item['weather'][0]['description'],
                    'pop': item.get('pop', 0) * 100  # Probability of precipitation (%)
                }
                
                # Add precipitation if available
                if 'rain' in item and '3h' in item['rain']:
                    forecast['precipitation_3h'] = item['rain']['3h']
                
                forecasts.append(forecast)
            
            # Convert to DataFrame
            forecast_df = pd.DataFrame(forecasts)
            
            # Get daily max temps and aggregate other features
            daily_forecast = forecast_df.groupby('date').agg({
                'temp_f': 'max',  # Max temp for the day
                'humidity': 'mean',
                'pressure': 'mean',
                'wind_speed_mph': 'mean',
                'cloud_cover': 'mean',
                'pop': 'max'  # Max probability of precipitation
            }).reset_index()
            
            # Add a debug print to see what we're returning
            print(f"Fetched OWM forecast for {len(daily_forecast)} days")
            if not daily_forecast.empty:
                for _, row in daily_forecast.iterrows():
                    print(f"  {row['date']}: {row['temp_f']:.1f}°F")
            
            return daily_forecast
        else:
            print(f"OpenWeatherMap Forecast API Error: {response.status_code}")
            print(response.text)
            return pd.DataFrame()
    except Exception as e:
        print(f"Error fetching forecast: {e}")
        return pd.DataFrame()

def get_todays_actual_high():
    """Get today's actual high temperature directly from NOAA using a simplified approach"""
    print("Attempting to get today's actual high temperature from NOAA...")
    
    # NOAA API endpoint
    url = "https://www.ncdc.noaa.gov/cdo-web/api/v2/data"
    
    # Get today's date
    today = datetime.now().strftime("%Y-%m-%d")
    
    # Your existing NOAA API Key
    headers = {"token": NOAA_API_KEY}
    
    # Try multiple location IDs for better coverage
    location_ids = [
        "CITY:US360019",  # New York City
        "FIPS:36061",     # New York County (Manhattan)
        "ZIP:10001"       # Manhattan ZIP code
    ]
    
    for location_id in location_ids:
        print(f"Trying location ID: {location_id}")
        
        # Query parameters - simplified approach
        params = {
            "datasetid": "GHCND",
            "datatypeid": "TMAX",
            "locationid": location_id,
            "startdate": today,
            "enddate": today,
            "limit": 10,
            "includemetadata": "false",
            "units": "standard"  # Fahrenheit
        }
        
        # Make request with a small delay to respect rate limits
        time.sleep(0.5)
        response = requests.get(url, headers=headers, params=params)
        
        # Process response
        if response.status_code == 200:
            data = response.json()
            print(f"NOAA API Response: {data}")
            
            if "results" in data and data["results"]:
                # NOAA returns temperature in tenths of degrees Celsius
                # Convert to Fahrenheit
                high_temp = data["results"][0]["value"] / 10.0 * 9/5 + 32
                
                print(f"SUCCESS: Got today's high temperature from NOAA: {high_temp:.1f}°F")
                return {
                    'temperature': high_temp,
                    'source': 'NOAA Direct',
                    'date': datetime.now().date()
                }
            else:
                print(f"No data available for location {location_id}.")
        else:
            print(f"Error: {response.status_code}, {response.text}")
    
    # If all location IDs failed, try the backup methods
    print("All NOAA direct queries failed. Trying backup methods...")
    
    # Backup method 1: Use today's forecast
    owm_forecast = fetch_owm_forecast()
    if not owm_forecast.empty:
        today_date = datetime.now().date()
        owm_forecast['date'] = pd.to_datetime(owm_forecast['date']).dt.date
        today_forecast = owm_forecast[owm_forecast['date'] == today_date]
        
        if not today_forecast.empty:
            today_temp = today_forecast['temp_f'].iloc[0]
            print(f"Using today's forecast as today's high: {today_temp:.1f}°F")
            return {
                'temperature': today_temp,
                'source': 'OWM Forecast',
                'date': today_date
            }
    
    # Backup method 2: Use current temperature (if after 3pm, likely close to day's high)
    current_hour = datetime.now().hour
    if current_hour >= 15:  # After 3pm
        current_weather = fetch_current_weather()
        if current_weather and 'current_temp_f' in current_weather:
            current_temp = current_weather['current_temp_f']
            # Very minor adjustment if needed
            adjustment = 0.0 if current_hour >= 20 else 1.0
            high_temp = current_temp + adjustment
            
            print(f"Using current temperature ({current_temp:.1f}°F) with {adjustment:.1f}°F adjustment = {high_temp:.1f}°F")
            return {
                'temperature': high_temp,
                'source': 'Current Temperature',
                'date': today_date
            }
    
    print("Failed to determine today's high temperature from any source.")
    return None

def get_todays_high_temperature():
    """Special function to get today's high temperature using multiple methods"""
    today = datetime.now().date()
    current_hour = datetime.now().hour
    
    print(f"Attempting to get high temperature for today ({today}) at {current_hour}:00")
    
    # If it's after 8 PM, we should be able to get today's actual high
    if current_hour >= 20:
        # Try the new direct method first
        direct_result = get_todays_actual_high()
        if direct_result:
            return direct_result
        
        methods = [
            "OpenWeatherMap Forecast", 
            "OpenWeatherMap Historical",
            "NOAA Direct (note: typically delayed by 1-2 days)",
            "Current Temperature (conservative adjustment)"
        ]
        
        print(f"It's after 8 PM, trying multiple methods: {', '.join(methods)}")
        
        # Method 1: Use forecast for today - this is our most reliable source after 8 PM
        # The forecast for "today" is still valid and likely more accurate than our estimates
        print("Using OpenWeatherMap forecast for today...")
        owm_forecast = fetch_owm_forecast()
        if not owm_forecast.empty:
            owm_forecast['date'] = pd.to_datetime(owm_forecast['date']).dt.date
            today_forecast = owm_forecast[owm_forecast['date'] == today]
            if not today_forecast.empty:
                today_temp = today_forecast['temp_f'].iloc[0]
                print(f"SUCCESS: Using today's forecast as today's high: {today_temp}°F")
                return {
                    'temperature': today_temp,
                    'source': 'OWM Forecast',
                    'date': today
                }
        
        # Method 2: Try OpenWeatherMap historical (more likely to have today's data)
        print("Trying OpenWeatherMap historical data...")
        try:
            owm_hist = fetch_owm_historical(today)
            if not owm_hist.empty:
                today_temp = owm_hist['temperature_fahrenheit'].iloc[0]
                print(f"SUCCESS: Got today's high from OWM historical: {today_temp}°F")
                return {
                    'temperature': today_temp,
                    'source': 'OWM Historical',
                    'date': today
                }
        except Exception as e:
            print(f"Error with OWM historical data: {e}")
            
        # Method 3: Try to get NOAA data for today - though this usually has a 1-2 day delay
        # We try two days back in UTC time now to account for NOAA's delay
        for days_back in [1, 2]:
            try_date = (datetime.utcnow() - timedelta(days=days_back)).date()
            print(f"DEBUG: Trying NOAA data for {try_date} (might correspond to today in local time)")
            
            try:
                noaa_df = fetch_noaa_data(try_date, try_date, datatype="TMAX")
                if not noaa_df.empty:
                    # This might be today's data in local time
                    today_temp = noaa_df['temperature_fahrenheit'].iloc[0]
                    print(f"SUCCESS: Got high temperature from NOAA: {today_temp}°F")
                    return {
                        'temperature': today_temp,
                        'source': f'NOAA ({try_date})',
                        'date': today
                    }
            except Exception as e:
                print(f"Error fetching NOAA data for {try_date}: {e}")
        
        # Method 4: Use current temperature with CONSERVATIVE adjustment
        # This is a last resort that looks at current temp
        print("Trying current temperature with conservative adjustment...")
        current_weather = fetch_current_weather()
        if current_weather and 'current_temp_f' in current_weather:
            # Use a MUCH more conservative adjustment - max 2°F
            current_temp = current_weather['current_temp_f']
            
            # Very small adjustment - after 8pm the day's high has already passed
            # For most days, the forecast high is more accurate than this estimate
            adjustment = min(2.0, max(0, (24 - current_hour) * 0.2))  
            
            estimated_high = current_temp + adjustment
            
            print(f"SUCCESS: Current temp ({current_temp}°F) + adjustment ({adjustment:.1f}°F) = {estimated_high:.1f}°F")
            
            # Additional safeguard: Check if estimated high is > 5°F above the forecast
            # If so, cap it at forecast + 1°F
            if owm_forecast is not None and not owm_forecast.empty:
                today_forecast = owm_forecast[owm_forecast['date'].dt.date == today]
                if not today_forecast.empty:
                    forecast_high = today_forecast['temp_f'].iloc[0]
                    if estimated_high > forecast_high + 5:
                        print(f"WARNING: Estimated high is significantly above forecast ({forecast_high}°F)")
                        estimated_high = forecast_high + 1
                        print(f"ADJUSTED: Capping estimate at {estimated_high:.1f}°F (forecast + 1°F)")
            
            return {
                'temperature': estimated_high,
                'source': 'Current + Conservative Adjustment',
                'date': today
            }
    
    # If it's earlier in the day or all methods failed
    print("ERROR: Could not determine today's high temperature from any source")
    return None


def determine_regional_climate_pattern(location="New York", date=None):
    """Determine the appropriate climate pattern based on location and time of year"""
    if date is None:
        date = datetime.now().date()
    
    month = date.month
    day = date.day
    
    # Get daily normal for the current date using precise daily data
    base_temp = get_daily_normal(month, day)
    
    # Adjust for location (simplified - in a real system this would be more comprehensive)
    location_adjustments = {
        "New York": 0,  # Reference location
        "Boston": -2,   # Cooler than NY
        "Miami": +18,   # Warmer than NY
        "Chicago": -5,  # Cooler than NY
        "Los Angeles": +8,  # Warmer than NY
        "Seattle": -3,  # Cooler than NY
        "Phoenix": +15  # Warmer than NY
    }
    
    location_adj = location_adjustments.get(location, 0)
    
    # Calculate seasonal variance (higher in winter, lower in summer)
    # This reflects the fact that day-to-day temperature variations are typically 
    # larger in winter months than summer months
    if month in [12, 1, 2]:  # Winter
        daily_variance = 8.0
    elif month in [3, 4, 5]:  # Spring
        daily_variance = 7.0
    elif month in [6, 7, 8]:  # Summer
        daily_variance = 5.0
    else:  # Fall
        daily_variance = 6.0
    
    return {
        'base_temp': base_temp + location_adj,
        'daily_variance': daily_variance,
        'location': location,
        'month': month,
        'day': day
    }

def create_adaptive_bootstrap_data(end_date, days=30, location="New York"):
    """Create synthetic historical data for bootstrapping the model using adaptive climate patterns"""
    print("Generating adaptive bootstrap historical weather data...")
    
    # Generate dates (past 30 days up to yesterday)
    dates = pd.date_range(end=end_date - timedelta(days=1), periods=days)
    
    # Initialize lists to store data
    temps_max = []
    temps_min = []
    humidities = []
    wind_speeds = []
    cloud_covers = []
    pressures = []
    
    # Generate synthetic weather patterns with realistic correlations
    # Start with a random seed value for the simulation
    temp_seed = np.random.normal(0, 1)
    
    for i, date in enumerate(dates):
        # Get adaptive climate pattern for this date
        climate = determine_regional_climate_pattern(location, date.date())
        base_temp = climate['base_temp']
        daily_variance = climate['daily_variance']
        
        # Create autocorrelated temperature variations (temperature tomorrow is related to today)
        # Using a damped random walk around the climate normal
        temp_seed = 0.8 * temp_seed + 0.2 * np.random.normal(0, 1)
        
        # Max temperature with seasonal appropriate variation
        max_temp = base_temp + (temp_seed * daily_variance)
        
        # Min temperature typically 10-15 degrees lower than max with some variation
        min_temp = max_temp - (10 + 5 * np.random.random())
        
        # Store temperatures
        temps_max.append(max_temp)
        temps_min.append(min_temp)
        
        # Humidity - inversely correlated with temperature but with substantial variation
        # Humidity is typically higher when it's cooler
        rel_temp = (max_temp - base_temp) / daily_variance  # Normalized temperature anomaly
        humidity = 70 - (15 * rel_temp) + np.random.normal(0, 10)
        humidities.append(min(max(humidity, 30), 95))  # Keep in realistic range
        
        # Wind speed - partially correlated with temperature gradient
        # Stronger winds often occur with larger temperature changes
        if i > 0:
            temp_change = abs(max_temp - temps_max[i-1])
            wind_factor = min(temp_change / 3, 3)  # Cap the effect
        else:
            wind_factor = 1
            
        wind_speed = 5 + (wind_factor * 2) + np.random.normal(0, 3)
        wind_speeds.append(max(wind_speed, 0))  # No negative wind speeds
        
        # Cloud cover - correlated with humidity
        # Higher humidity typically means more clouds
        humidity_factor = (humidities[i] - 50) / 50  # Normalize around 50%
        cloud_cover = 40 + (humidity_factor * 50) + np.random.normal(0, 20)
        cloud_covers.append(min(max(cloud_cover, 0), 100))  # Keep in range 0-100
        
        # Pressure - inversely correlated with clouds and precip
        # Lower pressure typically means more clouds and precipitation
        cloud_factor = (cloud_covers[i] - 50) / 50  # Normalize around 50%
        pressure = 1013 - (cloud_factor * 10) + np.random.normal(0, 3)
        pressures.append(pressure)
    
    # Create a DataFrame with all the synthetic weather data
    synthetic_data = pd.DataFrame({
        'date': dates,
        'max_temperature_fahrenheit': temps_max,
        'min_temperature_fahrenheit': temps_min,
        'avg_temperature_fahrenheit': [(max+min)/2 for max, min in zip(temps_max, temps_min)],
        'humidity': humidities,
        'wind_speed_mph': wind_speeds,
        'cloud_cover': cloud_covers,
        'pressure': pressures
    })
    
    # Convert date to datetime.date objects for consistency
    synthetic_data['date'] = synthetic_data['date'].dt.date
    
    # Calculate derived features
    synthetic_data['temp_range'] = synthetic_data['max_temperature_fahrenheit'] - synthetic_data['min_temperature_fahrenheit']
    
    # Add "previous day" features
    for feature in ['max_temperature_fahrenheit', 'min_temperature_fahrenheit', 'humidity', 'cloud_cover']:
        synthetic_data[f'previous_{feature}'] = synthetic_data[feature].shift(1)
    
    # Simulate external forecasts that are reasonably close to actual temperatures
    # (using realistic forecast errors that increase with lead time)
    synthetic_data['owm_forecast'] = synthetic_data['max_temperature_fahrenheit'] + np.random.normal(0, 2, len(synthetic_data))
    synthetic_data['nws_forecast'] = synthetic_data['max_temperature_fahrenheit'] + np.random.normal(0, 2.5, len(synthetic_data))
    
    # Drop the first row which will have NaN for previous_ features
    synthetic_data = synthetic_data.dropna()
    
    print(f"Generated {len(synthetic_data)} days of synthetic weather data")
    return synthetic_data

def load_or_create_historical_data():
    """Load historical data or create if it doesn't exist"""
    if os.path.exists(HISTORICAL_DATA_PATH):
        return pd.read_csv(HISTORICAL_DATA_PATH)
    else:
        # If no historical data, create empty DataFrame with correct columns
        return pd.DataFrame(columns=[
            'date', 'max_temperature_fahrenheit', 'min_temperature_fahrenheit',
            'avg_temperature_fahrenheit', 'previous_max_temperature_fahrenheit',
            'humidity', 'wind_speed_mph', 'cloud_cover', 'pressure',
            'owm_forecast', 'nws_forecast'
        ])

def load_or_create_prediction_log():
    """Load prediction log or create if it doesn't exist"""
    if os.path.exists(PREDICTION_LOG_PATH):
        return pd.read_csv(PREDICTION_LOG_PATH)
    else:
        return pd.DataFrame(columns=[
            'date', 'prediction_date', 'predicted_temp', 
            'owm_forecast', 'nws_forecast', 'actual_high',
            'model_error', 'owm_error', 'nws_error'
        ])

def update_historical_data(historical_df, new_temp_data, current_weather, forecast_df):
    """Update historical data with new observations and forecasts"""
    # Convert date columns to datetime for consistent handling
    historical_df['date'] = pd.to_datetime(historical_df['date'])
    
    # Process new temperature data
    if not new_temp_data.empty:
        new_temp_data['date'] = pd.to_datetime(new_temp_data['date'])
        
        # Merge with existing data, replacing old values with new ones
        if 'max_temperature_fahrenheit' in new_temp_data.columns:
            # Data already has correct column names
            merged_temps = new_temp_data
        elif 'temperature_fahrenheit' in new_temp_data.columns:
            # Convert single temperature to max_temperature_fahrenheit
            new_temp_data = new_temp_data.rename(columns={'temperature_fahrenheit': 'max_temperature_fahrenheit'})
            merged_temps = new_temp_data
        else:
            print("Warning: Temperature data has unexpected column format")
            merged_temps = pd.DataFrame()
        
        if not merged_temps.empty:
            # Remove existing rows for the same dates
            historical_df = historical_df[~historical_df['date'].isin(merged_temps['date'])]
            
            # Append new data
            historical_df = pd.concat([historical_df, merged_temps])
    
    # Add current weather if available
    if current_weather:
        current_date = pd.to_datetime(current_weather['date'])
        
        # Check if we have this date in our data
        if current_date in historical_df['date'].values:
            idx = historical_df[historical_df['date'] == current_date].index
            
            # Update current weather features
            for feature in ['humidity', 'wind_speed_mph', 'cloud_cover', 'pressure']:
                if feature in current_weather:
                    historical_df.loc[idx, feature] = current_weather[feature]
            
            # Add current temperature as a reference (but don't overwrite actual high temp)
            if 'current_temp_f' in current_weather and 'max_temperature_fahrenheit' not in new_temp_data.columns:
                # Only add current temp if we don't have max temp from official source
                date_data = historical_df.loc[idx]
                if pd.isna(date_data['max_temperature_fahrenheit']).all():
                    historical_df.loc[idx, 'current_temperature'] = current_weather['current_temp_f']
    
    # Process forecast data
    if not forecast_df.empty:
        forecast_df['date'] = pd.to_datetime(forecast_df['date'])
        
        # Group by date and source
        for (date, source), group in forecast_df.groupby(['date', 'source']):
            # Convert source to forecast column name
            if source == 'openweathermap':
                forecast_col = 'owm_forecast'
            elif source == 'nws':
                forecast_col = 'nws_forecast'
            elif source == 'blended':
                forecast_col = 'blended_forecast'
            else:
                forecast_col = f'{source}_forecast'
            
            # Add forecast to historical data
            if date in historical_df['date'].values:
                idx = historical_df[historical_df['date'] == date].index
                historical_df.loc[idx, forecast_col] = group['temp_f'].iloc[0]
                
                # Also update other weather features if they're missing
                for feature in ['humidity', 'wind_speed_mph', 'cloud_cover', 'pressure']:
                    if feature in group.columns:
                        # Only update if current value is missing
                        mask = idx & historical_df[feature].isna()
                        if mask.any():
                            historical_df.loc[mask, feature] = group[feature].iloc[0]
            else:
                # Add new row for future date
                new_row = pd.DataFrame({
                    'date': [date],
                    forecast_col: [group['temp_f'].iloc[0]]
                })
                
                # Add other weather features
                for feature in ['humidity', 'wind_speed_mph', 'cloud_cover', 'pressure']:
                    if feature in group.columns:
                        new_row[feature] = group[feature].iloc[0]
                
                historical_df = pd.concat([historical_df, new_row])
    
    # Sort by date for time-series consistency
    historical_df = historical_df.sort_values('date')
    
    # Calculate derived features and previous day's values
    for feature in ['max_temperature_fahrenheit', 'min_temperature_fahrenheit', 'humidity', 'cloud_cover']:
        if feature in historical_df.columns:
            historical_df[f'previous_{feature}'] = historical_df[feature].shift(1)
    
    # Calculate temperature range if we have both max and min
    if 'max_temperature_fahrenheit' in historical_df.columns and 'min_temperature_fahrenheit' in historical_df.columns:
        has_both = ~historical_df['max_temperature_fahrenheit'].isna() & ~historical_df['min_temperature_fahrenheit'].isna()
    historical_df.loc[has_both, 'temp_range'] = (
        historical_df.loc[has_both, 'max_temperature_fahrenheit'] - 
        historical_df.loc[has_both, 'min_temperature_fahrenheit']
    )
    
    # Calculate average temperature if needed
    if 'avg_temperature_fahrenheit' not in historical_df.columns:
        has_both = ~historical_df['max_temperature_fahrenheit'].isna() & ~historical_df['min_temperature_fahrenheit'].isna()
        historical_df.loc[has_both, 'avg_temperature_fahrenheit'] = (
            (historical_df.loc[has_both, 'max_temperature_fahrenheit'] + 
             historical_df.loc[has_both, 'min_temperature_fahrenheit']) / 2
        )
    
    return historical_df

def analyze_weather_patterns(df):
    """Analyze historical weather patterns for feature engineering and model insights"""
    if len(df) < 14:  # Need at least two weeks of data
        return None
    
    results = {}
    
    # Ensure date is datetime
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    
    # Add day of week, day of year for pattern analysis
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_year'] = df['date'].dt.dayofyear
    df['month'] = df['date'].dt.month
    
    # 1. Analyze temperature autocorrelation
    if 'max_temperature_fahrenheit' in df.columns and not df['max_temperature_fahrenheit'].isna().all():
        temp_series = df['max_temperature_fahrenheit'].dropna()
        if len(temp_series) >= 7:
            # Simple lag-1 correlation
            lag1_corr = temp_series.autocorr(lag=1)
            results['temp_autocorr_lag1'] = lag1_corr
            
            # Try seasonal decomposition if enough data
            if len(temp_series) >= 14:
                try:
                    # Set date as index for time series analysis
                    temp_df = df[['date', 'max_temperature_fahrenheit']].dropna()
                    temp_df = temp_df.set_index('date')
                    
                    # Decompose time series (assumes daily data)
                    decomposition = seasonal_decompose(temp_df['max_temperature_fahrenheit'], period=7)
                    
                    # Store the trend and seasonal components
                    results['seasonal_strength'] = decomposition.seasonal.std() / decomposition.resid.std()
                    results['has_trend'] = decomposition.trend.std() > 0.5 * temp_series.std()
                except Exception as e:
                    print(f"Error in seasonal decomposition: {e}")
    
    # 2. Feature correlations with temperature
    corr_features = ['humidity', 'wind_speed_mph', 'cloud_cover', 'pressure']
    corr_results = {}
    
    for feature in corr_features:
        if feature in df.columns and not df[feature].isna().all():
            if 'max_temperature_fahrenheit' in df.columns and not df['max_temperature_fahrenheit'].isna().all():
                valid_data = df.dropna(subset=[feature, 'max_temperature_fahrenheit'])
                if len(valid_data) >= 5:
                    corr = valid_data[feature].corr(valid_data['max_temperature_fahrenheit'])
                    corr_results[f'{feature}_temp_corr'] = corr
    
    results['feature_correlations'] = corr_results
    
    # 3. Check if there's a day-of-week effect (e.g., weekends tend to be reported differently)
    if 'max_temperature_fahrenheit' in df.columns and not df['max_temperature_fahrenheit'].isna().all():
        try:
            # Group by day of week and calculate mean temperature
            dow_temp = df.groupby('day_of_week')['max_temperature_fahrenheit'].mean()
            
            # Calculate standard deviation of these means
            dow_std = dow_temp.std()
            
            # Compare to overall standard deviation
            overall_std = df['max_temperature_fahrenheit'].std()
            
            # If day-of-week variation is substantial compared to overall variation
            results['day_of_week_effect'] = dow_std > 0.2 * overall_std
        except Exception as e:
            print(f"Error checking day-of-week effect: {e}")
    
    return results

def create_feature_engineering_pipeline(df, pattern_analysis):
    """Create a feature engineering pipeline based on historical data analysis"""
    # Define the numeric features we'll always use
    base_numeric_features = ['previous_max_temperature_fahrenheit']
    
    # Additional numeric features if available
    additional_numeric_features = [
        'humidity', 'wind_speed_mph', 'cloud_cover', 'pressure', 
        'temp_range', 'previous_humidity', 'previous_cloud_cover'
    ]
    
    # Check which additional features are actually in our data
    numeric_features = base_numeric_features + [
        f for f in additional_numeric_features if f in df.columns and not df[f].isna().all()
    ]
    
    # Check if we have external forecast data
    for forecast in ['owm_forecast', 'nws_forecast', 'blended_forecast']:
        if forecast in df.columns and not df[forecast].isna().all():
            numeric_features.append(forecast)
    
    # Create a preprocessing pipeline for numeric features
    numeric_transformer = Pipeline(steps=[
        ('imputer', KNNImputer(n_neighbors=3)),
        ('scaler', StandardScaler())
    ])
    
    # Combine the preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features)
        ],
        remainder='drop'  # Drop any columns not specified
    )
    
    # Return the pipeline and the list of features being used
    return preprocessor, numeric_features

def train_model(df, feature_engineering=None):
    """Train advanced weather prediction model on historical data"""
    # Filter to rows with all required features
    model_df = df.copy()
    
    # We need at least previous day's temperature and the actual temperature
    model_df = model_df.dropna(subset=['previous_max_temperature_fahrenheit', 'max_temperature_fahrenheit'])
    
    if len(model_df) < 10:
        print("Not enough data to train a reliable model yet.")
        return None, None, None
    
    # Analyze weather patterns for insights
    pattern_analysis = analyze_weather_patterns(model_df)
    
    # Create feature engineering pipeline if not provided
    if feature_engineering is None:
        feature_engineering, used_features = create_feature_engineering_pipeline(model_df, pattern_analysis)
    else:
        # Extract the list of features from the existing pipeline
        used_features = feature_engineering.transformers_[0][2]
    
    # Print information about the data being used
    print(f"\nTraining with {len(model_df)} samples and {len(used_features)} features:")
    print(f"Features: {used_features}")
    print(f"Date range: {model_df['date'].min()} to {model_df['date'].max()}")
    
    # Check for sufficient data
    if len(model_df) < 14:  # Need at least two weeks for reliable training
        print("WARNING: Limited training data may affect model performance")
    
    # Prepare features and target
    X = model_df[used_features]
    y = model_df['max_temperature_fahrenheit']
    
    # Check feature correlation with target for feature selection
    print("\nFeature correlation with target:")
    for feature in used_features:
        if feature in X.columns:
            corr = X[feature].corr(y)
            print(f"  {feature}: {corr:.4f}")
    
    # Split data with time series consideration
    # Sort by date first
    model_df = model_df.sort_values('date')
    train_size = int(len(model_df) * 0.8)
    
    X_train = X.iloc[:train_size]
    y_train = y.iloc[:train_size]
    X_test = X.iloc[train_size:]
    y_test = y.iloc[train_size:]
    
    # Create various models to try with better tuning
    models = {
        'ridge': RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0], cv=3),
        'gbr': GradientBoostingRegressor(
            n_estimators=100, 
            learning_rate=0.05,  # Lower learning rate for better generalization
            max_depth=3,         # Limit tree depth to avoid overfitting
            min_samples_split=3, # More samples required to split nodes
            random_state=42
        ),
        'rf': RandomForestRegressor(
            n_estimators=100,
            max_depth=5,          # Limit depth to prevent overfitting
            min_samples_leaf=2,   # Require at least 2 samples in each leaf
            random_state=42
        )
    }
    
    # Time series cross-validation - determine number of splits based on data size
    n_splits = min(5, max(2, len(X_train) // 3))  # At least 2 splits, at most 5, and each split has at least 3 samples
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    # Train and evaluate each model
    best_model = None
    best_score = float('inf')  # Using MSE, lower is better
    
    print("\n=== Model Training ===")
    print(f"Using {n_splits}-fold time series cross-validation")
    
    for name, model in models.items():
        # Create a pipeline with preprocessing and the model
        pipeline = Pipeline([
            ('preprocessing', feature_engineering),
            ('model', model)
        ])
        
        # Fit the pipeline
        pipeline.fit(X_train, y_train)
        
        # Cross-validation score using time series split
        cv_scores = []
        for train_idx, test_idx in tscv.split(X_train):
            if len(test_idx) == 0:  # Skip empty test sets
                continue
                
            X_cv_train, X_cv_test = X_train.iloc[train_idx], X_train.iloc[test_idx]
            y_cv_train, y_cv_test = y_train.iloc[train_idx], y_train.iloc[test_idx]
            
            # Only proceed if we have enough data
            if len(X_cv_train) < 3 or len(X_cv_test) < 2:
                continue
                
            pipeline.fit(X_cv_train, y_cv_train)
            y_cv_pred = pipeline.predict(X_cv_test)
            cv_scores.append(mean_squared_error(y_cv_test, y_cv_pred))
        
        if cv_scores:
            cv_mse = np.mean(cv_scores)
            cv_rmse = np.sqrt(cv_mse)
        else:
            cv_rmse = float('inf')
        
        # Test score
        if len(X_test) > 0:
            y_pred = pipeline.predict(X_test)
            test_mse = mean_squared_error(y_test, y_pred)
            test_rmse = np.sqrt(test_mse)
            test_mae = mean_absolute_error(y_test, y_pred)
            test_r2 = r2_score(y_test, y_pred)
            
            print(f"\nModel: {name}")
            print(f"  CV RMSE: {cv_rmse:.2f}°F")
            print(f"  Test RMSE: {test_rmse:.2f}°F")
            print(f"  Test MAE: {test_mae:.2f}°F")
            print(f"  Test R²: {test_r2:.4f}")
            
            # Detailed error analysis
            if len(y_test) > 0:
                print("\n  Test set predictions:")
                for true, pred in zip(y_test, y_pred):
                    print(f"    True: {true:.2f}°F, Predicted: {pred:.2f}°F, Error: {true-pred:.2f}°F")
            
            # Track the best model - consider both CV and test RMSE
            # Use CV score for selection if test set is very small
            combined_score = cv_rmse if len(X_test) < 3 else (0.3 * cv_rmse + 0.7 * test_rmse)
            if combined_score < best_score:
                best_score = combined_score
                best_model = pipeline
        else:
            # If we don't have test data, use CV score
            print(f"\nModel: {name}")
            print(f"  CV RMSE: {cv_rmse:.2f}°F")
            
            # Track the best model
            if cv_rmse < best_score:
                best_score = cv_rmse
                best_model = pipeline
    
    # If we have a best model, show feature importance if possible
    if best_model is not None:
        model_type = best_model.named_steps['model'].__class__.__name__
        
        if model_type == 'RandomForestRegressor' or model_type == 'GradientBoostingRegressor':
            # Extract feature names from the pipeline
            feature_names = used_features
            
            # Get feature importances
            importances = best_model.named_steps['model'].feature_importances_
            
            # Sort and print
            indices = np.argsort(importances)[::-1]
            
            print("\nFeature importance:")
            for i, idx in enumerate(indices):
                if i < len(feature_names):
                    print(f"  {feature_names[idx]}: {importances[idx]:.4f}")
    
    return best_model, feature_engineering, used_features

# 4. Fix for update_prediction_log function to properly evaluate predictions
def evaluate_previous_predictions(prediction_log, new_temp_data):
    """Evaluate previous predictions against actual temperature data"""
    print("\n=== Evaluating Previous Predictions ===")
    
    if prediction_log.empty or new_temp_data.empty:
        print("No data available for evaluation")
        return prediction_log
    
    # Convert date columns to datetime for consistent comparison
    prediction_log['prediction_date'] = pd.to_datetime(prediction_log['prediction_date'], errors='coerce')
    new_temp_data['date'] = pd.to_datetime(new_temp_data['date'])
    
    # Debug information
    print("\nPrediction log dates:")
    for date in prediction_log['prediction_date']:
        if pd.notna(date):
            print(f"  {date.date() if hasattr(date, 'date') else date}")
        else:
            print("  NaT (Not a Time)")
    
    print("\nNew temperature data dates:")
    for date in new_temp_data['date']:
        print(f"  {date.date() if hasattr(date, 'date') else date}")
    
    # Also check past predictions in historical data
    # Check if any dates from prediction_log match with new_temp_data
    valid_dates = set()
    for pred_date in prediction_log['prediction_date']:
        if pd.isna(pred_date):
            continue
            
        pred_date = pred_date.date() if hasattr(pred_date, 'date') else pred_date
        
        for temp_date in new_temp_data['date']:
            temp_date = temp_date.date() if hasattr(temp_date, 'date') else temp_date
            
            if pred_date == temp_date:
                valid_dates.add(pred_date)
    
    print(f"\nFound {len(valid_dates)} matching dates between predictions and actual data:")
    for date in valid_dates:
        print(f"  {date}")
    
    # Check for past predictions that need to be evaluated
    evaluations_made = False
    
    for idx, row in prediction_log.iterrows():
        if pd.isna(row['prediction_date']):
            continue
            
        pred_date = row['prediction_date'].date() if hasattr(row['prediction_date'], 'date') else row['prediction_date']
        
        # Find actual data for this prediction date
        actual_data = new_temp_data[new_temp_data['date'].dt.date == pred_date]
        
        # Check if we have actual data and haven't already evaluated
        if not actual_data.empty and pd.isna(row.get('actual_high')):
            # Get the actual high temperature
            if 'max_temperature_fahrenheit' in actual_data.columns:
                actual_temp = actual_data['max_temperature_fahrenheit'].iloc[0]
            else:
                # If only 'temperature_fahrenheit' is available
                actual_temp = actual_data['temperature_fahrenheit'].iloc[0]
            
            # Update prediction log with actual temperature and error
            prediction_log.loc[idx, 'actual_high'] = actual_temp
            prediction_log.loc[idx, 'model_error'] = actual_temp - row['predicted_temp']
            
            print(f"Prediction for {pred_date}:")
            print(f"  Predicted: {row['predicted_temp']:.2f}°F")
            print(f"  Actual: {actual_temp:.2f}°F")
            print(f"  Error: {prediction_log.loc[idx, 'model_error']:.2f}°F")
            
            # Calculate errors for forecasts
            for forecast in ['owm_forecast', 'nws_forecast']:
                if forecast in row and not pd.isna(row[forecast]):
                    error = actual_temp - row[forecast]
                    prediction_log.loc[idx, f'{forecast}_error'] = error
                    source_name = forecast.replace('_forecast', '').upper()
                    print(f"  {source_name} Error: {error:.2f}°F")
            
            evaluations_made = True
    
    if not evaluations_made:
        print("\nNo new predictions to evaluate. This could be because:")
        print("  1. No previous predictions match the dates in the new temperature data")
        print("  2. Previous predictions have already been evaluated")
        print("  3. No actual temperature data is available for prediction dates")
        
        # Look for future-dated predictions
        future_preds = prediction_log[prediction_log['prediction_date'] > new_temp_data['date'].max()]
        if not future_preds.empty:
            print("\nThere are predictions for future dates waiting for data:")
            for _, row in future_preds.iterrows():
                pred_date = row['prediction_date'].date() if hasattr(row['prediction_date'], 'date') else row['prediction_date']
                print(f"  {pred_date}: Predicted {row['predicted_temp']:.2f}°F")
    
    return prediction_log
def predict_next_day(df, model, feature_engineering, used_features):
    """Predict temperature for the next day using the trained model"""
    if model is None:
        print("No trained model available for prediction.")
        return None
    
    # Get the latest date in our ACTUAL data (not forecast data)
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    
    # Filter to only rows with actual temperature data
    actual_data = df.dropna(subset=['max_temperature_fahrenheit'])
    if actual_data.empty:
        print("Error: No actual temperature data found")
        return None
    
    # Get the most recent date with actual temperature data
    latest_date = actual_data['date'].max()
    next_date = latest_date + timedelta(days=1)
    
    print(f"Latest date with temperature data: {latest_date}")
    print(f"Preparing prediction for next day: {next_date}")
    
    # Get the latest actual temperature data
    latest_data = actual_data[actual_data['date'] == latest_date].iloc[0].copy()
    
    # Create a new row for the next day
    next_day_data = pd.Series({
        'date': next_date,
        # Copy previous day's temperature as previous_max_temperature
        'previous_max_temperature_fahrenheit': float(latest_data['max_temperature_fahrenheit'])
    })
    
    print(f"Using previous day temperature: {next_day_data['previous_max_temperature_fahrenheit']}°F")
    
    # Copy other previous_* features if available
    for feature in ['humidity', 'cloud_cover', 'wind_speed_mph', 'pressure']:
        prev_feature = f'previous_{feature}'
        if feature in latest_data and not pd.isna(latest_data[feature]):
            next_day_data[prev_feature] = float(latest_data[feature])
    
    # Get current weather data for weather features
    print("Fetching current weather for features...")
    current_weather = fetch_current_weather()
    if current_weather:
        for feature in ['humidity', 'wind_speed_mph', 'cloud_cover', 'pressure']:
            if feature in used_features and feature in current_weather:
                next_day_data[feature] = current_weather[feature]
                print(f"  Using current {feature}: {current_weather[feature]}")
    
    # Calculate temp_range if we have min and max temperatures
    if 'min_temperature_fahrenheit' in latest_data and not pd.isna(latest_data['min_temperature_fahrenheit']):
        temp_range = float(latest_data['max_temperature_fahrenheit']) - float(latest_data['min_temperature_fahrenheit'])
        next_day_data['temp_range'] = temp_range
        print(f"  Using yesterday's temp_range: {temp_range}°F")
    
    # Get forecast directly if needed
    if 'owm_forecast' in used_features:
        print("  Fetching OWM forecast...")
        try:
            forecast_df = fetch_owm_forecast()
            if not forecast_df.empty:
                forecast_df['date'] = pd.to_datetime(forecast_df['date']).dt.date  # Convert to date objects
                next_date_as_date = next_date
                if isinstance(next_date, pd.Timestamp):
                    next_date_as_date = next_date.date()
                
                # Debug print
                print(f"  Looking for forecast for {next_date_as_date}")
                print(f"  Available forecast dates: {forecast_df['date'].tolist()}")
                
                forecast_for_date = forecast_df[forecast_df['date'] == next_date_as_date]
                if not forecast_for_date.empty:
                    next_day_data['owm_forecast'] = forecast_for_date['temp_f'].iloc[0]
                    print(f"  Got OWM forecast: {next_day_data['owm_forecast']}°F")
                else:
                    # If we don't have an exact match, look for the closest date
                    print("  No exact forecast date match. Looking for closest date...")
                    closest_date = min(forecast_df['date'], key=lambda x: abs((x - next_date_as_date).days))
                    forecast_for_closest = forecast_df[forecast_df['date'] == closest_date]
                    if not forecast_for_closest.empty:
                        next_day_data['owm_forecast'] = forecast_for_closest['temp_f'].iloc[0]
                        print(f"  Using forecast for closest date {closest_date}: {next_day_data['owm_forecast']}°F")
            else:
                print("  No forecast data available")
        except Exception as e:
            print(f"  Error fetching forecast: {e}")
    
    # Final check - ensure all columns exist (will be imputed by pipeline)
    missing_features = []
    for feature in used_features:
        if feature not in next_day_data:
            next_day_data[feature] = None
            missing_features.append(feature)
    
    if missing_features:
        print(f"Warning: The following features are missing and will be imputed: {missing_features}")
    
    # Create a DataFrame with just the next day's data
    X_pred = pd.DataFrame([next_day_data])
    
    # Make prediction
    try:
        prediction = model.predict(X_pred)[0]
        print(f"Successfully predicted temperature: {prediction:.2f}°F")
        
        # Pack up the prediction and features used
        return {
            'date': datetime.now().date(),
            'prediction_date': next_date,
            'predicted_temp': prediction,
            'features_used': {k: float(X_pred[k].iloc[0]) if k in X_pred.columns and not pd.isna(X_pred[k].iloc[0]) else None for k in used_features}
        }
    except Exception as e:
        print(f"Error making prediction: {e}")
        print("Detailed feature information for debugging:")
        for feature in used_features:
            if feature in X_pred.columns:
                value = X_pred[feature].iloc[0]
                value_type = type(value).__name__
                print(f"  {feature}: {value} (Type: {value_type})")
            else:
                print(f"  {feature}: MISSING")
        return None


def update_prediction_log(prediction_log, prediction, actual_temp=None):
    """Update prediction log with new prediction and actual temperature if available"""
    if prediction is None:
        return prediction_log
    
    # Ensure prediction_log is a DataFrame
    if prediction_log is None or len(prediction_log) == 0:
        prediction_log = pd.DataFrame(columns=[
            'date', 'prediction_date', 'predicted_temp', 
            'owm_forecast', 'nws_forecast', 'actual_high',
            'model_error', 'owm_error', 'nws_error'
        ])
    
    # Check if prediction_date is already datetime
    # If not a column yet, we don't need to convert
    if 'prediction_date' in prediction_log.columns and len(prediction_log) > 0:
        # Handle case where prediction_date might be a mix of datetime and string
        try:
            # First try a safer approach without automatic conversion
            if not pd.api.types.is_datetime64_any_dtype(prediction_log['prediction_date']):
                # Only convert if not already datetime
                prediction_log['prediction_date'] = pd.to_datetime(prediction_log['prediction_date'], errors='coerce')
        except Exception as e:
            print(f"Warning: Error converting prediction dates: {e}")
            # Try a more careful approach with each value
            new_dates = []
            for date in prediction_log['prediction_date']:
                try:
                    if isinstance(date, str):
                        new_dates.append(pd.to_datetime(date))
                    else:
                        new_dates.append(date)
                except:
                    new_dates.append(pd.NaT)
            prediction_log['prediction_date'] = new_dates
    
    # Convert prediction date to proper format
    prediction_date = prediction['prediction_date']
    if isinstance(prediction_date, str):
        prediction_date = pd.to_datetime(prediction_date)
    
    # Check if this prediction date already exists (convert to date objects for comparison)
    existing_prediction = None
    if 'prediction_date' in prediction_log.columns and len(prediction_log) > 0:
        # Convert to date objects for comparison
        pred_date = prediction_date.date() if hasattr(prediction_date, 'date') else prediction_date
        
        for idx, row in prediction_log.iterrows():
            row_date = row['prediction_date']
            if hasattr(row_date, 'date'):
                row_date = row_date.date()
            elif isinstance(row_date, str):
                try:
                    row_date = pd.to_datetime(row_date).date()
                except:
                    continue
                    
            if row_date == pred_date:
                existing_prediction = idx
                break
    
    # Create new row for prediction log
    new_row = {
        'date': prediction['date'],
        'prediction_date': prediction_date,
        'predicted_temp': prediction['predicted_temp'],
    }
    
    # Add forecast values if available
    for forecast in ['owm_forecast', 'nws_forecast', 'blended_forecast']:
        if forecast in prediction['features_used'] and prediction['features_used'][forecast] is not None:
            new_row[forecast] = prediction['features_used'][forecast]
    
    # If actual temperature is available, add it and calculate errors
    if actual_temp is not None:
        new_row['actual_high'] = actual_temp
        new_row['model_error'] = actual_temp - prediction['predicted_temp']
        
        # Calculate errors for each forecast if available
        for forecast in ['owm_forecast', 'nws_forecast', 'blended_forecast']:
            if forecast in new_row and not pd.isna(new_row[forecast]):
                new_row[f'{forecast}_error'] = actual_temp - new_row[forecast]
    
    # Update existing row or add new row
    if existing_prediction is not None:
        # Update existing prediction
        for key, value in new_row.items():
            prediction_log.loc[existing_prediction, key] = value
    else:
        # Add to prediction log
        new_df = pd.DataFrame([new_row])
        prediction_log = pd.concat([prediction_log, new_df], ignore_index=True)
    
    return prediction_log


def calculate_prediction_accuracy(prediction_log):
    """Calculate and summarize prediction accuracy from the prediction log"""
    if prediction_log.empty:
        return None
    
    # Filter to rows with actual temperatures
    evaluated = prediction_log.dropna(subset=['actual_high'])
    
    if evaluated.empty:
        return None
    
    # Calculate model accuracy metrics
    model_mae = evaluated['model_error'].abs().mean()
    model_rmse = np.sqrt((evaluated['model_error'] ** 2).mean())
    
    results = {
        'model_mae': model_mae,
        'model_rmse': model_rmse,
        'num_predictions': len(evaluated)
    }
    
    # Compare with external forecasts
    for forecast in ['owm_forecast', 'nws_forecast', 'blended_forecast']:
        error_col = f'{forecast}_error'
        if error_col in evaluated.columns and not evaluated[error_col].isna().all():
            forecast_mae = evaluated[error_col].abs().mean()
            forecast_rmse = np.sqrt((evaluated[error_col] ** 2).mean())
            
            results[f'{forecast}_mae'] = forecast_mae
            results[f'{forecast}_rmse'] = forecast_rmse
            
            # Calculate model improvement percentage
            improvement = (forecast_mae - model_mae) / forecast_mae * 100
            results[f'improvement_over_{forecast}'] = improvement
    
    return results
def create_trend_features(historical_df):
    """Create trend-based features focusing on recent changes and patterns"""
    # Make a copy to avoid modifying the original
    df = historical_df.copy()
    
    # Ensure date is in datetime format
    df['date'] = pd.to_datetime(df['date'])
    
    # Sort by date
    df = df.sort_values('date')
    
    # Only keep the last 30 days of data
    recent_cutoff = df['date'].max() - pd.Timedelta(days=30)
    df = df[df['date'] >= recent_cutoff]
    
    print(f"Using recent data from {df['date'].min().date()} to {df['date'].max().date()} ({len(df)} days)")
    
    # Calculate day-to-day changes for important features
    for feature in ['max_temperature_fahrenheit', 'humidity', 'cloud_cover', 'pressure']:
        if feature in df.columns:
            # Day-to-day change
            df[f'{feature}_change'] = df[feature].diff()
            
            # 3-day trend (slope)
            df[f'{feature}_trend'] = df[feature].rolling(window=3, min_periods=1).apply(
                lambda x: np.nan if len(x) < 2 else np.polyfit(range(len(x)), x, 1)[0]
            )
    
    # Calculate how accurate previous forecasts were (forecast error pattern)
    if 'owm_forecast' in df.columns and 'max_temperature_fahrenheit' in df.columns:
        df['owm_forecast_error'] = df['max_temperature_fahrenheit'] - df['owm_forecast']
        # Smoothed forecast error (7-day rolling average)
        df['owm_error_pattern'] = df['owm_forecast_error'].rolling(window=7, min_periods=1).mean()
    
    # Create "day of week" features using sine and cosine transforms (cyclical features)
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_sin'] = np.sin(df['day_of_week'] * (2 * np.pi / 7))
    df['day_cos'] = np.cos(df['day_of_week'] * (2 * np.pi / 7))
    
    # Create month/season features
    df['month'] = df['date'].dt.month
    df['month_sin'] = np.sin(df['month'] * (2 * np.pi / 12))
    df['month_cos'] = np.cos(df['month'] * (2 * np.pi / 12))
    
    # Calculate temperature volatility (standard deviation of last 7 days)
    df['temp_volatility'] = df['max_temperature_fahrenheit'].rolling(window=7, min_periods=1).std()
    
    # Create "days since significant weather change" features
    # Define a significant change as more than 5°F
    df['significant_change'] = abs(df['max_temperature_fahrenheit'].diff()) > 5
    df['days_since_change'] = 0
    count = 0
    for i in range(len(df)):
        if df.iloc[i]['significant_change']:
            count = 0
        else:
            count += 1
        df.iloc[i, df.columns.get_loc('days_since_change')] = count
    
    # Drop rows with NaN from our calculations but only for necessary columns
    cols_to_check = [col for col in df.columns if '_change' in col or '_trend' in col]
    if cols_to_check:
        df = df.dropna(subset=cols_to_check)
    
    return df

def predict_with_trend_model(df, model, feature_engineering, features):
    """Make prediction using trend-aware model"""
    # Create trend features for the most recent data
    trend_df = create_trend_features(df)
    
    # Get today's date and prepare for tomorrow's prediction
    current_datetime = datetime.now()
    current_hour = current_datetime.hour
    today = current_datetime.date()
    tomorrow = today + timedelta(days=1)
    
    # Determine target date for "previous" temperature based on time of day
    if current_hour >= 20:  # After 8pm
        target_date = today  # Today's high temp
        print(f"Current time is {current_hour}:00, after 8 PM. Using today's high temperature.")
    else:
        target_date = today - timedelta(days=1)  # Yesterday's high temp
        print(f"Current time is {current_hour}:00, before 8 PM. Using yesterday's high temperature.")
    
    print(f"Current date: {today}")
    print(f"Preparing trend-based prediction for tomorrow: {tomorrow}")
    print(f"Using temperature data from: {target_date}")
    
    # Make a direct query to find the temperature for our target date
    historical_df_copy = df.copy()
    historical_df_copy['date'] = pd.to_datetime(historical_df_copy['date'])
    
    # Get the temperature for our target date (today or yesterday)
    target_data = historical_df_copy[historical_df_copy['date'].dt.date == target_date]
    
    if target_data.empty or (not target_data.empty and pd.isna(target_data['max_temperature_fahrenheit'].iloc[0])):
        print(f"WARNING: No valid temperature data found for target date {target_date}")
        
        # Try to get today's high temperature through various means
        if target_date == today:
            # Use our specialized function for getting today's temperature
            todays_high = get_todays_high_temperature()
            if todays_high:
                target_temp = todays_high['temperature']
                print(f"Using today's high temperature from {todays_high['source']}: {target_temp}°F")
            else:
                # Fallbacks if get_todays_high_temperature failed
                current_weather = fetch_current_weather()
                if current_weather and 'current_temp_f' in current_weather:
                    # Since it's evening, we need to estimate the day's high
                    adjustment = 3.0  # Conservative adjustment
                    target_temp = current_weather['current_temp_f'] + adjustment
                    print(f"Using current temperature ({current_weather['current_temp_f']}°F) +{adjustment}°F adjustment: {target_temp}°F")
                else:
                    # Last resort - use yesterday's temperature
                    yesterday = today - timedelta(days=1)
                    yesterday_data = historical_df_copy[historical_df_copy['date'].dt.date == yesterday]
                    if not yesterday_data.empty and not pd.isna(yesterday_data['max_temperature_fahrenheit'].iloc[0]):
                        target_temp = yesterday_data['max_temperature_fahrenheit'].iloc[0]
                        print(f"Using yesterday's high temperature as fallback: {target_temp}°F")
                    else:
                        # Absolute last resort - most recent data
                        actual_data = historical_df_copy.dropna(subset=['max_temperature_fahrenheit'])
                        if actual_data.empty:
                            print("ERROR: No temperature data available in historical records")
                            return None
                        latest_date = actual_data['date'].max()
                        target_data = actual_data[actual_data['date'] == latest_date]
                        target_temp = target_data['max_temperature_fahrenheit'].iloc[0]
                        print(f"Falling back to most recent available data ({latest_date.date()}): {target_temp}°F")
        else:
            # For non-today dates without data, fall back to most recent
            actual_data = historical_df_copy.dropna(subset=['max_temperature_fahrenheit'])
            if actual_data.empty:
                print("ERROR: No temperature data available in historical records")
                return None
                
            latest_date = actual_data['date'].max()
            target_data = actual_data[target_data['date'] == latest_date]
            target_temp = target_data['max_temperature_fahrenheit'].iloc[0]
            print(f"Falling back to most recent available data ({latest_date.date()}): {target_temp}°F")
    else:
        # Extract the temperature from the historical data
        target_temp = target_data['max_temperature_fahrenheit'].iloc[0]
    
    print(f"Using temperature: {target_temp:.2f}°F from {target_date}")
    
    # Create prediction data with the correct temperature
    next_day_data = pd.Series({
        'date': tomorrow,
        'previous_max_temperature_fahrenheit': target_temp
    })
    
    # Get trend features if available
    trend_target_data = trend_df[trend_df['date'] == pd.to_datetime(target_date)]
    if not trend_target_data.empty:
        trend_features = trend_target_data.iloc[0]
        # Copy relevant trend features
        for feature in features:
            if feature != 'previous_max_temperature_fahrenheit' and feature in trend_features and not pd.isna(trend_features[feature]):
                next_day_data[feature] = trend_features[feature]
    
    # Get current weather for additional features
    current_weather = fetch_current_weather()
    if current_weather:
        print(f"Using current weather from today ({today}):")
        for feature in ['humidity', 'wind_speed_mph', 'cloud_cover', 'pressure']:
            if feature in features and feature in current_weather:
                next_day_data[feature] = current_weather[feature]
                print(f"  Current {feature}: {current_weather[feature]}")
    
    # Fetch forecast if needed
    if 'owm_forecast' in features:
        forecast_df = fetch_owm_forecast()
        if not forecast_df.empty:
            forecast_df['date'] = pd.to_datetime(forecast_df['date'])
            
            # Look specifically for tomorrow's forecast
            forecast_for_tomorrow = forecast_df[forecast_df['date'].dt.date == tomorrow]
            if not forecast_for_tomorrow.empty:
                next_day_data['owm_forecast'] = forecast_for_tomorrow['temp_f'].iloc[0]
                print(f"  Using OWM forecast for tomorrow: {next_day_data['owm_forecast']}°F")
            else:
                # Look for closest forecast date if tomorrow not available
                closest_date = min(forecast_df['date'].dt.date, key=lambda x: abs((x - tomorrow).days))
                forecast_for_closest = forecast_df[forecast_df['date'].dt.date == closest_date]
                if not forecast_for_closest.empty:
                    next_day_data['owm_forecast'] = forecast_for_closest['temp_f'].iloc[0]
                    print(f"  Using forecast for closest date {closest_date}: {next_day_data['owm_forecast']}°F")
    
    # Fill any missing features
    for feature in features:
        if feature not in next_day_data:
            next_day_data[feature] = None
    
    # Create DataFrame for prediction
    X_pred = pd.DataFrame([next_day_data])
    
    # VERIFICATION: Print the exact value being used
    print(f"VERIFICATION: Using previous_max_temperature_fahrenheit: {X_pred['previous_max_temperature_fahrenheit'].iloc[0]}°F for prediction")
    
    # Make prediction
    try:
        prediction = model.predict(X_pred)[0]
        print(f"Successfully predicted temperature for tomorrow: {prediction:.2f}°F")
        
        # Get climate normal for comparison
        climate = determine_regional_climate_pattern("New York", tomorrow)
        base_temp = climate['base_temp']
        
        # Output additional insights
        if 'owm_forecast' in next_day_data and not pd.isna(next_day_data['owm_forecast']):
            model_diff = prediction - next_day_data['owm_forecast']
            print(f"Model differs from OWM forecast by {model_diff:.2f}°F")
        
        # Get the features directly from X_pred to ensure consistency
        features_used = {}
        for feature in features:
            if feature in X_pred.columns:
                val = X_pred[feature].iloc[0]
                if not pd.isna(val):
                    features_used[feature] = float(val)
        
        # Double-check previous_max_temperature_fahrenheit is correct
        features_used['previous_max_temperature_fahrenheit'] = float(target_temp)
        
        # Return prediction with metadata
        return {
            'date': today,
            'prediction_date': tomorrow,
            'predicted_temp': prediction,
            'climate_normal': base_temp,
            'features_used': features_used
        }
    except Exception as e:
        print(f"Error predicting with trend model: {e}")
        import traceback
        traceback.print_exc()
        return None

def backtest_model(historical_df, model, feature_engineering, features, days_to_test=30):
    """Backtest the model by predicting past dates and comparing to actual temperatures"""
    print("\n=== Model Backtesting ===")
    
    # Create a copy of data
    df = historical_df.copy()
    df['date'] = pd.to_datetime(df['date'])
    
    # Sort by date
    df = df.sort_values('date')
    
    # Get dates with actual temperature data
    actual_data = df.dropna(subset=['max_temperature_fahrenheit'])
    
    if len(actual_data) < days_to_test + 5:  # Need enough data for features + testing
        print(f"Not enough data for backtesting. Need at least {days_to_test + 5} days.")
        return None
    
    # Limit to the most recent portion that has actual data
    actual_data = actual_data.tail(days_to_test + 5)
    
    # Create results storage
    backtest_results = []
    
    # For each day in the test period
    for i in range(len(actual_data) - 5):  # Skip the last 5 days for features
        # Get the date to predict
        target_date = actual_data.iloc[i+5]['date'].date()
        
        # Get data up to the day before the target date
        train_data = df[df['date'] < pd.Timestamp(target_date)]
        
        # Create trend features
        trend_df = create_trend_features(train_data)
        
        # Get the day before the target as the most recent data point
        prev_date = target_date - timedelta(days=1)
        latest_data = trend_df[trend_df['date'].dt.date == prev_date]
        
        if latest_data.empty:
            print(f"Missing data for day before {target_date}, skipping")
            continue
            
        latest_data = latest_data.iloc[0].copy()
        
        # Create prediction data
        next_day_data = pd.Series({
            'date': target_date,
            'previous_max_temperature_fahrenheit': latest_data['max_temperature_fahrenheit']
        })
        
        # Copy trend features if available
        for feature in features:
            if feature in latest_data and not pd.isna(latest_data[feature]):
                next_day_data[feature] = latest_data[feature]
        
        # Create DataFrame for prediction
        X_pred = pd.DataFrame([next_day_data])
        
        # Make prediction
        try:
            prediction = model.predict(X_pred)[0]
            
            # Get actual temperature for this date
            actual_temp = actual_data[actual_data['date'].dt.date == target_date]['max_temperature_fahrenheit'].iloc[0]
            
            # Record result
            backtest_results.append({
                'date': target_date,
                'predicted': prediction,
                'actual': actual_temp,
                'error': actual_temp - prediction,
                'abs_error': abs(actual_temp - prediction)
            })
            
        except Exception as e:
            print(f"Error predicting for {target_date}: {e}")
    
    # Convert results to DataFrame
    if not backtest_results:
        print("No valid backtest results generated")
        return None
        
    results_df = pd.DataFrame(backtest_results)
    
    # Calculate summary statistics
    mae = results_df['abs_error'].mean()
    rmse = np.sqrt((results_df['error'] ** 2).mean())
    
    print(f"Backtest Results ({len(results_df)} days):")
    print(f"Mean Absolute Error: {mae:.2f}°F")
    print(f"Root Mean Square Error: {rmse:.2f}°F")
    
    # Print most recent 5 days of backtesting
    print("\nMost recent backtest predictions:")
    recent = results_df.tail(5)
    for _, row in recent.iterrows():
        print(f"  {row['date']}: Predicted {row['predicted']:.2f}°F, Actual {row['actual']:.2f}°F, Error {row['error']:.2f}°F")
    
    # Use these backtest results to improve the model
    if len(results_df) > 10:
        print("\nAnalyzing error patterns to improve future predictions...")
        # Look for systematic biases
        avg_error = results_df['error'].mean()
        std_error = results_df['error'].std()
        
        if abs(avg_error) > 1.0:
            print(f"Systematic bias detected: model predictions are consistently {avg_error:.2f}°F {'too low' if avg_error > 0 else 'too high'}")
            
        # Look for correlations between errors and other factors
        temp_error_corr = np.corrcoef(results_df['actual'], results_df['error'])[0,1]
        if abs(temp_error_corr) > 0.3:
            print(f"Error correlation with temperature: {temp_error_corr:.2f} - Model {'underestimates high temps and overestimates low temps' if temp_error_corr > 0 else 'overestimates high temps and underestimates low temps'}")
        
        # Add seasonality check
        if 'month' not in results_df.columns and len(results_df) >= 28:
            results_df['month'] = pd.to_datetime(results_df['date']).dt.month
            monthly_errors = results_df.groupby('month')['error'].mean()
            if monthly_errors.std() > 1.0:
                print("Seasonal bias detected - errors vary by month")
    
    return results_df

def main():
    """Main function to run trend-aware weather prediction system"""
    # Load historical data
    historical_df = load_or_create_historical_data()
    prediction_log = load_or_create_prediction_log()
    
    print(f"Loaded {len(historical_df)} historical data points")
    
    # Get the current time to check if it's past 8 PM
    current_datetime = datetime.now()
    current_hour = current_datetime.hour
    current_date = current_datetime.date()

    # If it's past 8 PM, we can use today's data since high temp has likely been reached
    if current_hour >= 20:  # 8 PM in 24-hour format
        end_date = current_date  # Use today
        print(f"Current time is {current_hour}:00, after 8 PM. Including today's data.")
        
        # Special handling for today's high temperature
        todays_high = get_todays_high_temperature()
        if todays_high:
            # Create a dataframe with today's temperature
            new_temp_data = pd.DataFrame({
                'date': [todays_high['date']],
                'max_temperature_fahrenheit': [todays_high['temperature']]
            })
            print(f"Successfully obtained today's high temperature: {todays_high['temperature']}°F (source: {todays_high['source']})")
        else:
            # Fall back to normal data fetching
            print("WARNING: Could not get today's high temperature through special methods.")
            new_temp_data = fetch_noaa_data_iteratively(
                end_date=end_date - timedelta(days=1),  # Use yesterday to be safe
                days_to_fetch=10, 
                data_types=["TMAX", "TMIN"]
            )
    else:
        end_date = current_date - timedelta(days=1)  # Use yesterday
        print(f"Current time is {current_hour}:00, before 8 PM. Using data through yesterday.")
        new_temp_data = fetch_noaa_data_iteratively(
            end_date=end_date,
            days_to_fetch=10, 
            data_types=["TMAX", "TMIN"]
        )
    
    print(f"Fetched {len(new_temp_data)} new temperature data points")
    
    # Fetch current weather
    print("Fetching current weather...")
    current_weather = fetch_current_weather()
    
    # Fetch forecast for upcoming days
    print("Fetching weather forecasts...")
    forecast_df = fetch_owm_forecast()  # Get directly from OWM
    if not forecast_df.empty:
        forecast_df['date'] = pd.to_datetime(forecast_df['date'])
        # Add the missing 'source' column that update_historical_data expects
        forecast_df['source'] = 'openweathermap'
        print(f"Fetched OWM forecast for {len(forecast_df)} days")
        for _, row in forecast_df.iterrows():
            print(f"  {row['date'].date()}: {row['temp_f']:.1f}°F")
    
    # Update historical data with new observations
    historical_df = update_historical_data(historical_df, new_temp_data, current_weather, forecast_df)
    
    # Fill in any missing recent dates
    historical_df['date'] = pd.to_datetime(historical_df['date'])
    actual_data = historical_df.dropna(subset=['max_temperature_fahrenheit'])
    
    if not actual_data.empty:
        latest_actual_date = actual_data['date'].max()
        today = current_date
        
        # Check for missing dates between latest actual data and end_date
        missing_date_range = pd.date_range(
            start=latest_actual_date + timedelta(days=1),
            end=end_date
        )
        
        if len(missing_date_range) > 0:
            print(f"Attempting to fill {len(missing_date_range)} missing recent dates with forecast data")
            
            for missing_date in missing_date_range:
                # Use available forecast data for missing dates
                if missing_date not in historical_df['date'].values:
                    # Check if we have a forecast for this date
                    if not forecast_df.empty:
                        forecast_df['date'] = pd.to_datetime(forecast_df['date'])
                        forecast_for_date = forecast_df[forecast_df['date'] == missing_date]
                        
                        if not forecast_for_date.empty:
                            # Get forecast temperature from OpenWeatherMap
                            owm_forecast_row = forecast_for_date[forecast_for_date['source'] == 'openweathermap']
                            if not owm_forecast_row.empty:
                                forecast_temp = owm_forecast_row['temp_f'].iloc[0]
                                
                                print(f"Using forecast for {missing_date.date()}: {forecast_temp}°F")
                                
                                # Create a new row with the forecast temperature as the actual temperature
                                new_row = pd.DataFrame({
                                    'date': [missing_date],
                                    'max_temperature_fahrenheit': [forecast_temp],
                                    'owm_forecast': [forecast_temp]
                                })
                                
                                # Add to historical data
                                historical_df = pd.concat([historical_df, new_row])
    
    # Save updated historical data
    historical_df = historical_df.sort_values('date')
    historical_df.to_csv(HISTORICAL_DATA_PATH, index=False)
    print(f"Saved {len(historical_df)} records to historical data")
    
    # Examine data distribution for debugging
    print("\nData distribution for key columns:")
    for col in ['max_temperature_fahrenheit', 'previous_max_temperature_fahrenheit', 'humidity']:
        if col in historical_df.columns:
            print(f"{col} - min: {historical_df[col].min()}, max: {historical_df[col].max()}, mean: {historical_df[col].mean():.2f}")
    
    # Load existing model and preprocessing pipeline if available
    model = None
    feature_engineering = None
    features = None
    model_type = "trend"  # Use trend-aware model by default
    
    if os.path.exists(MODEL_PATH) and os.path.exists(PIPELINE_PATH):
        print("Loading existing model...")
        try:
            model = joblib.load(MODEL_PATH)
            feature_engineering = joblib.load(PIPELINE_PATH)
            
            # Load features from a separate file if possible
            features_path = os.path.join(DATA_DIR, "model_features.txt")
            if os.path.exists(features_path):
                with open(features_path, 'r') as f:
                    features = [line.strip() for line in f.readlines()]
                print(f"Loaded model with {len(features)} features")
            else:
                # Extract features from the pipeline if available
                try:
                    features = feature_engineering.transformers_[0][2]
                    print(f"Extracted {len(features)} features from pipeline")
                except:
                    print("Warning: Could not determine feature list from existing model")
                    # Will trigger retraining
                    model = None
                    feature_engineering = None
        except Exception as e:
            print(f"Error loading model: {e}")
            model = None
            feature_engineering = None
    
    # Train model if we don't have one or want to retrain
    if model is None or feature_engineering is None or len(new_temp_data) > 0:
        print("Training new trend-aware weather prediction model...")
        
        # Use your existing train function with the updated features
        model, feature_engineering, features = train_model(historical_df)
        
        # Save model if training was successful
        if model is not None and feature_engineering is not None:
            joblib.dump(model, MODEL_PATH)
            joblib.dump(feature_engineering, PIPELINE_PATH)
            
            # Save feature list separately for easier loading
            features_path = os.path.join(DATA_DIR, "model_features.txt")
            with open(features_path, 'w') as f:
                for feature in features:
                    f.write(f"{feature}\n")
                    
            print("Saved new trend-aware model")
    
    # Run backtesting if we have a model
    correction_factor = 0.0
    if model is not None:
        try:
            backtest_results = backtest_model(historical_df, model, feature_engineering, features)
            
            # Adjust prediction based on backtest insights
            if backtest_results is not None and len(backtest_results) > 0:
                # Use recent errors (last 7 days) to correct prediction bias
                recent_errors = backtest_results.tail(7)
                if len(recent_errors) > 3:  # Only if we have enough recent errors
                    avg_recent_error = recent_errors['error'].mean()
                    if abs(avg_recent_error) > 0.5:  # Only correct significant biases
                        correction_factor = -avg_recent_error  # Apply opposite of error
                        print(f"Using correction factor of {correction_factor:.2f}°F based on recent prediction errors")
        except Exception as e:
            print(f"Error during backtesting: {e}")
    
    # Display latest historical data
    if not historical_df.empty:
        print("\nLatest historical temperature data:")
        last_records = historical_df.sort_values('date', ascending=False).head(5)
        for _, row in last_records.iterrows():
            date_str = pd.to_datetime(row['date']).strftime('%Y-%m-%d')
            max_temp = row.get('max_temperature_fahrenheit')
            if pd.notna(max_temp):
                print(f"  {date_str}: {max_temp:.2f}°F")
    
    # Predict temperature for next day (tomorrow)
    tomorrow = current_date + timedelta(days=1)
    print(f"\nPredicting temperature for tomorrow: {tomorrow}")
    
    if model_type == "trend":
        prediction = predict_with_trend_model(historical_df, model, feature_engineering, features)
    else:
        # Fallback to regular prediction
        prediction = predict_next_day(historical_df, model, feature_engineering, features)
    
    if prediction:
        # Apply correction factor if available
        if correction_factor != 0:
            original_prediction = prediction['predicted_temp']
            prediction['predicted_temp'] += correction_factor
            print(f"Applied correction: {original_prediction:.2f}°F → {prediction['predicted_temp']:.2f}°F")
        
        print("\n=== Temperature Prediction ===")
        prediction_date = prediction['prediction_date']
        if isinstance(prediction_date, pd.Timestamp):
            prediction_date = prediction_date.date()
        print(f"Date: {prediction_date}")
        print(f"Predicted High Temperature: {prediction['predicted_temp']:.2f}°F")
        
        # Show climate normal if available
        if 'climate_normal' in prediction:
            print(f"Climate Normal: {prediction['climate_normal']:.2f}°F")
            anomaly = prediction['predicted_temp'] - prediction['climate_normal']
            print(f"Predicted Anomaly: {anomaly:.2f}°F " + 
                  ("(warmer than normal)" if anomaly > 0 else "(cooler than normal)" if anomaly < 0 else "(near normal)"))
        
        # Show forecasts from other sources if available
        for forecast in ['owm_forecast', 'nws_forecast', 'blended_forecast']:
            if forecast in prediction['features_used'] and prediction['features_used'][forecast] is not None:
                source_name = forecast.replace('_forecast', '').upper()
                print(f"{source_name} Forecast: {prediction['features_used'][forecast]:.2f}°F")
        
        print("\nKey Features Used:")
        # Show the most important features if we have them
        important_features = []
        
        # Basic features
        basic_features = ['previous_max_temperature_fahrenheit', 'humidity', 'wind_speed_mph', 'cloud_cover']
        for feature in basic_features:
            if feature in prediction['features_used'] and prediction['features_used'][feature] is not None:
                important_features.append(feature)
        
        # Trend features
        trend_features = [f for f in prediction['features_used'].keys() if '_trend' in f or '_change' in f]
        important_features.extend(trend_features)
        
        # Print features
        for feature in important_features:
            value = prediction['features_used'].get(feature)
            if value is not None:
                print(f"  {feature}: {value:.2f}")
        
        # Update prediction log
        prediction_log = update_prediction_log(prediction_log, prediction)
        prediction_log.to_csv(PREDICTION_LOG_PATH, index=False)
    
    # Evaluate previous predictions
    if not new_temp_data.empty and not prediction_log.empty:
        # Use our enhanced evaluation function
        prediction_log = evaluate_previous_predictions(prediction_log, new_temp_data)
        prediction_log.to_csv(PREDICTION_LOG_PATH, index=False)
        
        # Calculate overall accuracy statistics
        accuracy = calculate_prediction_accuracy(prediction_log)
        if accuracy:
            print("\n=== Overall Prediction Accuracy ===")
            print(f"Model MAE: {accuracy['model_mae']:.2f}°F ({accuracy['num_predictions']} predictions)")
            print(f"Model RMSE: {accuracy['model_rmse']:.2f}°F")
            
            # Compare with external forecasts
            for forecast in ['owm_forecast', 'nws_forecast']:
                if f'{forecast}_mae' in accuracy:
                    source_name = forecast.replace('_forecast', '').upper()
                    print(f"{source_name} MAE: {accuracy[f'{forecast}_mae']:.2f}°F")
                    print(f"{source_name} RMSE: {accuracy[f'{forecast}_rmse']:.2f}°F")
                    
                    # Show improvement
                    if f'improvement_over_{forecast}' in accuracy:
                        improvement = accuracy[f'improvement_over_{forecast}']
                        if improvement > 0:
                            print(f"Model outperforms {source_name} by {improvement:.1f}%")
                        else:
                            print(f"{source_name} outperforms model by {-improvement:.1f}%")

if __name__ == "__main__":
    main()