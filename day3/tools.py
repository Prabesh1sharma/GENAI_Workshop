import ast
import operator
from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.tools import tool

_FAKE_WEATHER = {
    "kathmandu": {"temp_c": 18, "condition": "Partly cloudy", "humidity": 55},
    "pokhara": {"temp_c": 22, "condition": "Sunny", "humidity": 48},
    "biratnagar": {"temp_c": 27, "condition": "Hazy", "humidity": 70},
    "london": {"temp_c": 7, "condition": "Rainy", "humidity": 85},
}


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city (temperature in Celsius, condition, humidity).
    Use this whenever the user asks about weather or temperature in a place."""
    data = _FAKE_WEATHER.get(city.strip().lower())
    if not data:
        known = ", ".join(c.title() for c in _FAKE_WEATHER)
        return f"No weather data for '{city}'. Available cities: {known}."
    return (
        f"{city.title()}: {data['temp_c']}°C, {data['condition']}, "
        f"humidity {data['humidity']}%"
    )


@tool
def get_current_time(timezone: str = "Asia/Kathmandu") -> str:
    """Get the current date and time for an IANA timezone such as 'Asia/Kathmandu',
    'Europe/London' or 'America/New_York'. Use this whenever the user asks for
    the time or date, because you do not have a clock."""
    try:
        now = datetime.now(ZoneInfo(timezone))
    except Exception:
        return f"Unknown timezone '{timezone}'. Use an IANA name like 'Asia/Kathmandu'."
    return now.strftime(f"%A, %d %B %Y, %I:%M %p ({timezone})")


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _eval(node):
    """Safely evaluate a parsed math expression (no eval(), no code injection)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression exactly, e.g. '(1250 * 12) / 3'.
    Use this for ANY arithmetic instead of calculating in your head."""
    try:
        result = _eval(ast.parse(expression, mode="eval").body)
        return str(result)
    except Exception as e:
        return f"Error: could not evaluate '{expression}' ({e})"


ALL_TOOLS = [calculator, get_weather, get_current_time]
