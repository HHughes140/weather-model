import requests
from bs4 import BeautifulSoup
import re
import csv
import os

# Base URL (without version number)
base_url = "https://forecast.weather.gov/product.php?site=OKX&issuedby=NYC&product=CLI&format=CI&version={}&glossary=0"

# Define CSV file path
csv_filename = "weather_data.csv"

# Define CSV field names
fieldnames = [
    "Date", "Max Temperature", "Min Temperature", "Avg Temperature",
    "Precipitation (in)", "Snowfall (in)", "Wind Speed (mph)", "Humidity (%)"
]

# Load existing data to prevent duplicates
existing_dates = set()
if os.path.exists(csv_filename):
    with open(csv_filename, mode="r", newline="") as file:
        reader = csv.DictReader(file)
        existing_dates = {row["Date"] for row in reader}


# Function to extract a numerical value from a given label
def extract_value(label, report, value_type="float"):
    pattern = rf"{label}\s+([\d\.\-T]+)"
    match = re.search(pattern, report)
    if match:
        value = match.group(1)
        return float(value) if value_type == "float" and value.replace('.', '', 1).isdigit() else value
    return "N/A"


# List to store new data
new_data = []

# Loop through versions 1-50
for version in range(1, 51):
    url = base_url.format(version)

    # Fetch webpage content
    response = requests.get(url)
    if response.status_code != 200:
        print(f"Skipping version {version} due to error: {response.status_code}")
        continue

    # Parse the page
    soup = BeautifulSoup(response.text, "html.parser")
    pre_tag = soup.find("pre")
    if not pre_tag:
        print(f"Skipping version {version} due to missing climate report.")
        continue

    report_text = pre_tag.text

    # Extract date
    date_match = re.search(r"THE CENTRAL PARK NY CLIMATE SUMMARY FOR (\w+ \d{1,2} \d{4})", report_text)
    if not date_match:
        print(f"Skipping version {version} due to missing date.")
        continue

    date = date_match.group(1)

    # Skip duplicate dates
    if date in existing_dates:
        print(f"Skipping version {version} as date {date} already exists.")
        continue

    # Extract climate data
    data = {
        "Date": date,
        "Max Temperature": extract_value("MAXIMUM", report_text),
        "Min Temperature": extract_value("MINIMUM", report_text),
        "Avg Temperature": extract_value("AVERAGE", report_text),
        "Precipitation (in)": extract_value("YESTERDAY", report_text),
        "Snowfall (in)": extract_value("SNOWFALL", report_text),
        "Wind Speed (mph)": extract_value("AVERAGE WIND SPEED", report_text),
        "Humidity (%)": extract_value("AVERAGE", report_text)
    }

    # Add new data
    new_data.append(data)
    existing_dates.add(date)  # Mark date as processed

    print(f"✅ Extracted data for {date} from version {version}")

# Write the updated data back to the CSV file
if new_data:
    with open(csv_filename, mode="a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        # Write header if file is new
        if os.stat(csv_filename).st_size == 0:
            writer.writeheader()

        writer.writerows(new_data)

    print(f"\n✅ Successfully updated {csv_filename} with {len(new_data)} new records.")
else:
    print("\n⚠️ No new records found.")