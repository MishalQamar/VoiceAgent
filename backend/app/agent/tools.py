from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import tool


@tool
def get_current_time(
    timezone: str = "Europe/London",
) -> dict[str, str]:
    """
    Get the current local date and time for an IANA timezone.

    Use timezone names such as Europe/London, America/New_York,
    Asia/Karachi or Asia/Tokyo.
    """

    cleaned_timezone = timezone.strip()

    if not cleaned_timezone:
        return {
            "error": "A timezone must be provided.",
        }

    try:
        current_time = datetime.now(
            ZoneInfo(cleaned_timezone)
        )

    except ZoneInfoNotFoundError:
        return {
            "error": (
                f"Unknown timezone: {cleaned_timezone}. "
                "Use an IANA timezone such as Europe/London."
            ),
        }

    return {
        "timezone": cleaned_timezone,
        "date": current_time.strftime(
            "%A, %d %B %Y"
        ),
        "time": current_time.strftime("%H:%M"),
        "iso_datetime": current_time.isoformat(),
    }


VOICE_AGENT_TOOLS = [
    get_current_time,
]
