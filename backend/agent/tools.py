"""
AI Travel Concierge – Agent Tools
Tools the agent can invoke: web search, weather, currency exchange.
All tools are free and require no API keys.
"""

import httpx
from langchain_core.tools import tool
from duckduckgo_search import DDGS


@tool
def web_search(query: str) -> str:
    """Search the web for real-time travel information, destinations, tips, and more.
    Use this when you need up-to-date information about places, travel advisories,
    local events, or any factual info you're not confident about.

    Args:
        query: The search query string.
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        if not results:
            return "No search results found. Try rephrasing your query."

        formatted = []
        for i, r in enumerate(results, 1):
            formatted.append(
                f"**{i}. {r.get('title', 'No title')}**\n"
                f"{r.get('body', 'No description')}\n"
                f"Source: {r.get('href', 'N/A')}"
            )
        return "\n\n".join(formatted)
    except Exception as e:
        return f"Search failed: {str(e)}. Please try again."


@tool
def get_weather(city: str) -> str:
    """Get current weather information for a city. Use this when users ask about
    weather conditions at a travel destination.

    Args:
        city: Name of the city (e.g., 'Paris', 'Tokyo', 'New York').
    """
    try:
        response = httpx.get(
            f"https://wttr.in/{city}?format=j1",
            timeout=10.0,
            follow_redirects=True,
        )
        response.raise_for_status()
        data = response.json()

        current = data.get("current_condition", [{}])[0]
        area = data.get("nearest_area", [{}])[0]

        city_name = area.get("areaName", [{"value": city}])[0]["value"]
        country = area.get("country", [{"value": "Unknown"}])[0]["value"]
        temp_c = current.get("temp_C", "N/A")
        temp_f = current.get("temp_F", "N/A")
        feels_like_c = current.get("FeelsLikeC", "N/A")
        humidity = current.get("humidity", "N/A")
        desc = current.get("weatherDesc", [{"value": "N/A"}])[0]["value"]
        wind_speed = current.get("windspeedKmph", "N/A")
        wind_dir = current.get("winddir16Point", "N/A")
        visibility = current.get("visibility", "N/A")
        uv_index = current.get("uvIndex", "N/A")

        # Get 3-day forecast
        forecast_lines = []
        for day in data.get("weather", [])[:3]:
            date = day.get("date", "")
            max_c = day.get("maxtempC", "")
            min_c = day.get("mintempC", "")
            desc_day = day.get("hourly", [{}])[4].get("weatherDesc", [{"value": ""}])[0]["value"]
            forecast_lines.append(f"  • {date}: {desc_day}, {min_c}°C – {max_c}°C")

        forecast_str = "\n".join(forecast_lines)

        return (
            f"🌍 **Weather in {city_name}, {country}**\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"🌡️ Temperature: {temp_c}°C ({temp_f}°F) | Feels like: {feels_like_c}°C\n"
            f"☁️ Conditions: {desc}\n"
            f"💧 Humidity: {humidity}%\n"
            f"💨 Wind: {wind_speed} km/h {wind_dir}\n"
            f"👁️ Visibility: {visibility} km\n"
            f"☀️ UV Index: {uv_index}\n\n"
            f"📅 **3-Day Forecast:**\n{forecast_str}"
        )
    except Exception as e:
        return f"Could not fetch weather for '{city}': {str(e)}"


@tool
def get_currency_exchange(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert currency amounts for travel budgeting. Use this when users want to
    know exchange rates or convert money between currencies.

    Args:
        amount: The amount to convert.
        from_currency: Source currency code (e.g., 'USD', 'EUR', 'INR').
        to_currency: Target currency code (e.g., 'JPY', 'GBP', 'THB').
    """
    try:
        from_currency = from_currency.upper().strip()
        to_currency = to_currency.upper().strip()

        response = httpx.get(
            f"https://api.exchangerate-api.com/v4/latest/{from_currency}",
            timeout=10.0,
        )
        response.raise_for_status()
        data = response.json()

        if to_currency not in data.get("rates", {}):
            return f"Currency code '{to_currency}' not found. Please use standard ISO 4217 codes."

        rate = data["rates"][to_currency]
        converted = round(amount * rate, 2)

        return (
            f"💱 **Currency Conversion**\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"💰 {amount:,.2f} {from_currency} = **{converted:,.2f} {to_currency}**\n"
            f"📊 Exchange Rate: 1 {from_currency} = {rate:.4f} {to_currency}\n"
            f"📅 Rate as of: {data.get('date', 'today')}"
        )
    except Exception as e:
        return f"Currency conversion failed: {str(e)}"


# List of all available tools for the agent
ALL_TOOLS = [web_search, get_weather, get_currency_exchange]
