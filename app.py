import streamlit as st
import requests
import pandas as pd
import numpy as np
import re
import urllib.parse
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
import plotly.express as px

# ------------------------------------------------------------
# AI WEATHER MONITORING & ALERT WEBSITE
# ------------------------------------------------------------
st.set_page_config(
    page_title="AI Weather Monitor",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"

WMO_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog", 51: "Light drizzle",
    53: "Moderate drizzle", 55: "Dense drizzle", 61: "Slight rain",
    63: "Moderate rain", 65: "Heavy rain", 71: "Slight snow",
    73: "Moderate snow", 75: "Heavy snow", 80: "Rain showers",
    81: "Moderate rain showers", 82: "Violent rain showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail",
    99: "Thunderstorm with heavy hail"
}
RISK_NAMES = {0: "LOW", 1: "MODERATE", 2: "HIGH", 3: "SEVERE"}
FEATURES = ["temperature", "humidity", "rainfall", "wind_speed"]
NLP_DICTIONARY = {
    "rain": ["rain", "drizzle", "showers", "precipitation"],
    "storm": ["thunderstorm", "hail", "storm"],
    "fog": ["fog", "visibility"],
    "snow": ["snow"],
    "wind": ["wind", "windy"],
    "cloud": ["cloud", "overcast"]
}

st.markdown("""
<style>
    .main {background: linear-gradient(180deg, rgba(90,150,210,.08), transparent 320px);}
    .hero {padding: 1.4rem 1.6rem; border-radius: 18px;
           background: linear-gradient(115deg,#173b62,#276b91); color:white; margin-bottom:1rem;}
    .hero h1 {color:white; margin:0;}
    .hero p {color:#e4f1fa; margin:.35rem 0 0 0;}
    div[data-testid="stMetric"] {background:rgba(120,160,190,.10);
        border:1px solid rgba(120,160,190,.22); padding:14px; border-radius:14px;}
    .small-note {color: #788695; font-size:.85rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🌦️ AI Weather Monitoring</h1>
  <p>Live weather insights · Machine-learning screening · Forecast alerts</p>
</div>
""", unsafe_allow_html=True)

@st.cache_data(ttl=900, show_spinner=False)
def get_location(city):
    response = requests.get(
        GEOCODING_URL,
        params={"name": city, "count": 5, "language": "en", "format": "json"},
        timeout=20
    )
    response.raise_for_status()
    results = response.json().get("results", [])
    if not results:
        raise ValueError("Location not found. Try another city name.")
    return results[0]

@st.cache_data(ttl=900, show_spinner=False)
def get_weather_data(latitude, longitude):
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": (
            "temperature_2m,relative_humidity_2m,precipitation,"
            "precipitation_probability,wind_speed_10m,weather_code"
        ),
        "current": (
            "temperature_2m,relative_humidity_2m,precipitation,"
            "wind_speed_10m,weather_code"
        ),
        "past_days": 30,
        "forecast_days": 3,
        "timezone": "auto"
    }
    response = requests.get(API_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()

def weather_description(code):
    try:
        return WMO_CODES.get(int(code), "Unknown weather condition")
    except (ValueError, TypeError):
        return "Unknown weather condition"

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def analyse_text(text):
    tokens = clean_text(text).split()
    return [
        category for category, words in NLP_DICTIONARY.items()
        if any(word in tokens for word in words)
    ]

def calculate_risk_label(row):
    score = 0
    temp, rain = row["temperature"], row["rainfall"]
    wind, humidity = row["wind_speed"], row["humidity"]

    if temp >= 40:
        score += 3
    elif temp >= 35:
        score += 1

    if rain >= 50:
        score += 3
    elif rain >= 20:
        score += 2
    elif rain >= 10:
        score += 1

    if wind >= 75:
        score += 3
    elif wind >= 50:
        score += 2

    if humidity >= 90 and temp >= 32:
        score += 1

    if score >= 6:
        return 3
    if score >= 3:
        return 2
    if score >= 1:
        return 1
    return 0

def make_report(city, country, current, forecast, alerts):
    highest = int(forecast["predicted_risk"].max())
    conditions = sorted({
        item for row in forecast["nlp_conditions"] for item in row
    })
    return f"""# AI WEATHER MONITORING REPORT

**Location:** {city}, {country}
**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Current Weather
- Temperature: {current['temperature_2m']} °C
- Humidity: {current['relative_humidity_2m']} %
- Wind speed: {current['wind_speed_10m']} km/h
- Precipitation: {current['precipitation']} mm

## Forecast Summary
- Average temperature: {forecast['temperature'].mean():.2f} °C
- Maximum hourly rainfall: {forecast['rainfall'].max():.2f} mm
- Maximum wind speed: {forecast['wind_speed'].max():.2f} km/h

## Screening Result
- Highest screening category: {RISK_NAMES[highest]}
- High/severe forecast hours: {len(alerts)}

## NLP Weather Analysis
{', '.join(conditions) if conditions else 'No listed conditions'}

## Important
This is an educational weather-screening tool, not an official warning.
Its labels are generated from illustrative thresholds and are not independently
validated disaster predictions. Follow official meteorological and local
authority guidance.
"""

with st.sidebar:
    st.header("⚙️ Dashboard settings")
    city_input = st.text_input("City to monitor", value="Berlin")
    refresh = st.button("🔄 Refresh weather data", use_container_width=True)
    st.caption("Weather data: Open-Meteo")
    st.divider()
    st.markdown("**Dashboard sections**")
    st.markdown("- Current conditions\n- Forecast & charts\n- AI risk screening\n- Alerts & report")

if refresh:
    get_location.clear()
    get_weather_data.clear()

try:
    with st.spinner("Finding location and retrieving weather data..."):
        location = get_location(city_input.strip() or "Berlin")
        city = location["name"]
        country = location.get("country", "")
        latitude, longitude = location["latitude"], location["longitude"]
        weather_data = get_weather_data(latitude, longitude)
except requests.RequestException as exc:
    st.error(f"Could not retrieve weather data: {exc}")
    st.stop()
except (ValueError, KeyError) as exc:
    st.error(str(exc))
    st.stop()

current = weather_data["current"]
hourly = weather_data["hourly"]

df = pd.DataFrame({
    "time": hourly["time"],
    "temperature": hourly["temperature_2m"],
    "humidity": hourly["relative_humidity_2m"],
    "rainfall": hourly["precipitation"],
    "rain_probability": hourly.get("precipitation_probability"),
    "wind_speed": hourly["wind_speed_10m"],
    "weather_code": hourly["weather_code"]
})
df["time"] = pd.to_datetime(df["time"])
df = df.dropna(subset=FEATURES).copy()
df["description"] = df["weather_code"].apply(weather_description)
df["nlp_conditions"] = df["description"].apply(analyse_text)
df["risk_label"] = df.apply(calculate_risk_label, axis=1)

# Use historical observations only for fitting. Labels are illustrative
# threshold labels, so the model learns to approximate those rules.
local_now = pd.Timestamp.now(tz=weather_data.get("timezone", "UTC"))
if df["time"].dt.tz is None:
    cutoff = local_now.tz_localize(None)
else:
    cutoff = local_now.tz_convert(df["time"].dt.tz)

historical = df[df["time"] < cutoff].copy()
forecast = df[df["time"] >= cutoff].copy()

if forecast.empty:
    st.warning("No future hourly forecast rows were returned.")
    st.stop()

model = None
if len(historical) >= 30 and historical["risk_label"].nunique() >= 2:
    split = max(1, int(len(historical) * 0.8))
    train = historical.iloc[:split]
    if train["risk_label"].nunique() >= 2:
        model = RandomForestClassifier(
            n_estimators=150, max_depth=10, random_state=42,
            class_weight="balanced"
        )
        model.fit(train[FEATURES], train["risk_label"])

if model is not None:
    forecast["predicted_risk"] = model.predict(forecast[FEATURES])
    model_status = "Random Forest trained on historical observations"
else:
    forecast["predicted_risk"] = forecast.apply(calculate_risk_label, axis=1)
    model_status = "Rule-based screening fallback (insufficient class diversity)"

forecast["predicted_risk"] = forecast["predicted_risk"].astype(int)
forecast["risk_level"] = forecast["predicted_risk"].map(RISK_NAMES)
forecast["nlp_conditions"] = forecast["description"].apply(analyse_text)

priority = {"LOW": 0, "MODERATE": 1, "HIGH": 2, "SEVERE": 3}
alerts = forecast[forecast["risk_level"].isin(["HIGH", "SEVERE"])].copy()
worst = forecast.loc[forecast["risk_level"].map(priority).idxmax()]

st.subheader(f"📍 {city}, {country}")
st.caption(f"Coordinates: {latitude:.4f}, {longitude:.4f} · Local time zone: {weather_data.get('timezone', 'Unknown')}")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Temperature", f"{current['temperature_2m']} °C")
m2.metric("Humidity", f"{current['relative_humidity_2m']}%")
m3.metric("Rainfall", f"{current['precipitation']} mm")
m4.metric("Wind speed", f"{current['wind_speed_10m']} km/h")

st.divider()
st.subheader("📈 Upcoming forecast")
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(
        px.line(forecast, x="time", y="temperature", markers=True,
                title=f"Temperature forecast — {city}",
                labels={"time": "Local time", "temperature": "°C"}),
        use_container_width=True
    )
with c2:
    st.plotly_chart(
        px.bar(forecast, x="time", y="rainfall",
               title="Hourly rainfall forecast",
               labels={"time": "Local time", "rainfall": "mm"}),
        use_container_width=True
    )
c3, c4 = st.columns(2)
with c3:
    st.plotly_chart(
        px.line(forecast, x="time", y="wind_speed", markers=True,
                title="Wind speed forecast",
                labels={"time": "Local time", "wind_speed": "km/h"}),
        use_container_width=True
    )
with c4:
    counts = (forecast["risk_level"].value_counts()
              .reindex(["LOW", "MODERATE", "HIGH", "SEVERE"], fill_value=0)
              .rename_axis("Risk").reset_index(name="Hours"))
    st.plotly_chart(
        px.bar(counts, x="Risk", y="Hours",
               title="Screening risk distribution", color="Risk"),
        use_container_width=True
    )

st.divider()
st.subheader("🧠 AI risk screening")
st.info(model_status)
r1, r2, r3 = st.columns(3)
r1.metric("Highest forecast category", worst["risk_level"])
r2.metric("High / severe hours", len(alerts))
r3.metric("Forecast records", len(forecast))
st.caption("Risk categories are educational screening labels, not official meteorological warning levels.")
with st.expander("View hourly forecast data"):
    display_df = forecast[[
        "time", "temperature", "humidity", "rainfall",
        "rain_probability", "wind_speed", "description", "risk_level"
    ]].copy()
    st.dataframe(display_df, use_container_width=True, hide_index=True)

st.divider()
st.subheader("🔔 Weather alerts")
if alerts.empty:
    st.success("No HIGH or SEVERE screening results in the forecast window.")
else:
    st.warning(f"{len(alerts)} forecast hour(s) have HIGH or SEVERE screening results.")
    st.dataframe(
        alerts[["time", "risk_level", "description", "temperature", "rainfall", "wind_speed"]],
        use_container_width=True, hide_index=True
    )

message = f"""WEATHER STATUS REPORT

Location: {city}, {country}
Predicted Risk Level: {worst['risk_level']}
Weather Condition: {worst['description']}
Temperature: {worst['temperature']} °C
Rainfall: {worst['rainfall']} mm/hour
Wind Speed: {worst['wind_speed']} km/h

This is an automated educational weather screening report, not an official warning.
Please check official weather advisories.
"""
st.subheader("📨 Share a weather alert")
email = st.text_input("Recipient email address (optional)")
whatsapp = st.text_input("WhatsApp number with country code (digits only)", placeholder="919876543210")
subject = f"Weather Report - {city}"
gmail_url = (
    "https://mail.google.com/mail/?view=cm&fs=1&to="
    + urllib.parse.quote(email)
    + "&su=" + urllib.parse.quote(subject)
    + "&body=" + urllib.parse.quote(message)
)
whatsapp_digits = re.sub(r"\D", "", whatsapp)
wa_url = "https://wa.me/" + whatsapp_digits + "?text=" + urllib.parse.quote(message) if whatsapp_digits else None

b1, b2 = st.columns(2)
with b1:
    if email:
        st.link_button("✉️ Open Gmail draft", gmail_url, use_container_width=True)
    else:
        st.caption("Enter an email address to create a Gmail draft link.")
with b2:
    if wa_url:
        st.link_button("💬 Open WhatsApp message", wa_url, use_container_width=True)
    else:
        st.caption("Enter a WhatsApp number to create a message link.")

st.divider()
st.subheader("📄 Automated weather report")
report = make_report(city, country, current, forecast, alerts)
st.markdown(report)
st.download_button(
    "⬇️ Download weather report (.md)",
    data=report,
    file_name=f"weather_report_{re.sub(r'[^a-zA-Z0-9_-]+', '_', city)}.md",
    mime="text/markdown",
    use_container_width=False
)

st.caption("Weather data provided by Open-Meteo. This project is an educational screening dashboard, not an emergency-warning service.")
