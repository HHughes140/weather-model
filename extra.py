from bs4 import BeautifulSoup
import re
from datetime import datetime
import pandas as pd

def parse_weather_observations_from_file(file_path='paste.txt'):
    """Parse weather observations from HTML file"""
    print(f"Parsing weather observations from local file: {file_path}")
    
    data = []
    try:
        # Read the file
        with open(file_path, 'r', encoding='utf-8') as file:
            html_content = file.read()
        
        # Parse HTML content
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Find the observation table
        obs_table = soup.find('table', class_='obs-history')
        if not obs_table:
            print("Could not find observation table in the HTML file")
            return data
        
        print(f"Found observation table")
        
        # Get today's date for reference
        today = datetime.now().date()
        print(f"Today's date: {today}")
        
        # Parse rows from tbody
        tbody = obs_table.find('tbody')
        if not tbody:
            print("Could not find table body in the HTML")
            return data
            
        rows = tbody.find_all('tr')
        print(f"Found {len(rows)} rows in the table")
        
        for i, row in enumerate(rows, 1):
            cells = row.find_all('td')
            if len(cells) >= 6:  # At least date, time, wind, vis, weather, sky cond
                try:
                    # Extract date and time
                    date_val = cells[0].text.strip()
                    time_str = cells[1].text.strip()
                    
                    if i <= 3:  # Only print details for first few rows
                        print(f"\nProcessing row {i}, date: {date_val}, time: {time_str}")
                    
                    # Extract other values
                    wind = cells[2].text.strip()
                    visibility = cells[3].text.strip()
                    weather = cells[4].text.strip()
                    sky_cond = cells[5].text.strip()
                    
                    # Extract temperature, dewpoint, humidity
                    temp_str = cells[6].text.strip()
                    dewpoint_str = cells[7].text.strip()
                    
                    # Check if we have 6-hour max/min temps
                    max_temp_str = cells[8].text.strip() if len(cells) > 8 else ""
                    min_temp_str = cells[9].text.strip() if len(cells) > 9 else ""
                    
                    humidity_str = cells[10].text.strip() if len(cells) > 10 else ""
                    wind_chill_str = cells[11].text.strip() if len(cells) > 11 else ""
                    pressure_in_str = cells[13].text.strip() if len(cells) > 13 else ""
                    pressure_mb_str = cells[14].text.strip() if len(cells) > 14 else ""
                    
                    if i <= 3:  # Only print details for first few rows
                        print(f"Raw values: Temp={temp_str}, Humidity={humidity_str}, Wind={wind}")
                    
                    # Parse values
                    temp_f = float(temp_str) if temp_str and temp_str.replace('.', '', 1).isdigit() else None
                    dewpoint = float(dewpoint_str) if dewpoint_str and dewpoint_str.replace('.', '', 1).isdigit() else None
                    max_temp = float(max_temp_str) if max_temp_str and max_temp_str.replace('.', '', 1).isdigit() else None
                    min_temp = float(min_temp_str) if min_temp_str and min_temp_str.replace('.', '', 1).isdigit() else None
                    
                    # Parse humidity (remove % sign)
                    humidity = None
                    if humidity_str and '%' in humidity_str:
                        humidity_val = humidity_str.replace('%', '').strip()
                        humidity = int(humidity_val) if humidity_val.isdigit() else None
                    
                    # Parse visibility
                    vis_value = None
                    if visibility:
                        vis_match = re.search(r'(\d+(?:\.\d+)?)', visibility)
                        if vis_match:
                            vis_value = float(vis_match.group(1))
                    
                    # Parse pressure
                    altimeter = None
                    sea_level = None
                    if pressure_in_str:
                        try:
                            altimeter = float(pressure_in_str)
                        except ValueError:
                            pass
                    
                    if pressure_mb_str:
                        try:
                            sea_level = float(pressure_mb_str)
                        except ValueError:
                            pass
                    
                    # Parse wind
                    wind_speed = 0
                    wind_direction = 'Calm'
                    wind_gust = None
                    
                    if 'Calm' in wind:
                        wind_speed = 0
                        wind_direction = 'Calm'
                    else:
                        # This handles formats like: "SE 7", "Vrbl 5", "NE 9 G 21"
                        wind_parts = ' '.join(wind.split()).split()  # Normalize whitespace and split
                        
                        if len(wind_parts) >= 1:
                            wind_direction = wind_parts[0]
                            
                        if len(wind_parts) >= 2:
                            try:
                                wind_speed = int(wind_parts[1])
                            except ValueError:
                                pass
                                
                        # Check for gust "G xx"
                        if 'G' in wind and len(wind_parts) >= 4:
                            try:
                                wind_gust = int(wind_parts[3])
                            except (ValueError, IndexError):
                                pass
                    
                    # Format date and timestamp
                    # In the HTML, date appears as day of month (e.g., "15")
                    day = int(date_val)
                    
                    # Extract hour and minute from time string (e.g., "12:51")
                    hour, minute = map(int, time_str.split(':'))
                    
                    # Current month and year (adjust as needed)
                    month = 3  # March (assuming from the data)
                    year = today.year  # Current year
                    
                    # Create date object and timestamp
                    date_str = f"{year}-{month:02d}-{day:02d}"
                    timestamp = f"{date_str} {hour:02d}:{minute:02d}:00"
                    
                    # Create record
                    record = {
                        'timestamp': timestamp,
                        'date': date_str,
                        'hour': hour,
                        'location': 'Central Park, New York',
                        'temperature_f': temp_f,
                        'dewpoint': dewpoint,
                        'max_temp_6h': max_temp,
                        'min_temp_6h': min_temp,
                        'humidity': humidity,
                        'wind_speed': wind_speed,
                        'wind_direction': wind_direction,
                        'wind_gust': wind_gust,
                        'visibility': vis_value,
                        'condition': weather.strip(),
                        'sky_condition': sky_cond,
                        'pressure_in': altimeter,
                        'pressure_mb': sea_level
                    }
                    
                    if i <= 3:  # Only print details for first few rows
                        print(f"Processed data: Temp={temp_f}°F, Humidity={humidity}%, Wind={wind_speed}mph")
                    
                    data.append(record)
                    
                except (ValueError, IndexError) as e:
                    print(f"Error parsing row {i}: {e}")
                    continue
        
        print(f"\nSuccessfully parsed {len(data)} hourly observations")
        return data
        
    except Exception as e:
        print(f"Error parsing weather observations: {e}")
        import traceback
        traceback.print_exc()
        return data

# Run the function and display results
if __name__ == "__main__":
    print("=== Processing weather observations from local HTML file ===")
    observations = parse_weather_observations_from_file('paste.txt')
    
    if observations:
        print(f"\nSuccessfully processed {len(observations)} observations")
        
        # Display the first few records
        print("\nFirst 3 observations:")
        for i, obs in enumerate(observations[:3]):
            print(f"\nObservation {i+1}:")
            for key, value in sorted(obs.items()):
                print(f"  {key}: {value}")
                
        # Save to CSV
        try:
            # Convert to DataFrame
            df = pd.DataFrame(observations)
            
            # Define the CSV file path
            csv_file = 'hourly_obs.csv'
            
            # Save to CSV
            df.to_csv(csv_file, index=False)
            
            print(f"\nSaved {len(observations)} observations to {csv_file}")
            
            # Display dataframe info
            print("\nDataFrame Summary:")
            print(f"Shape: {df.shape}")
            print("\nColumn Types:")
            print(df.dtypes)
            
            # Display temperature statistics
            if 'temperature_f' in df.columns:
                print("\nTemperature Statistics:")
                print(df['temperature_f'].describe())
            
        except Exception as e:
            print(f"\nError saving to CSV: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("\nNo observations were processed")
    
    print("\n=== Processing completed ===")