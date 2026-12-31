"""Date and time tool. Uses the local machine clock and needs no documents."""

from datetime import datetime, timezone as dt_timezone

from documind.agent.base import TOOL_DATETIME, ToolError, ToolResult

TIMEZONE_MODES = ("local", "utc")


def validate_arguments(arguments: dict) -> dict:
    mode = arguments.get("timezone", "local")
    if mode is None:
        mode = "local"
    if not isinstance(mode, str):
        raise ToolError("timezone must be 'local' or 'utc'.")
    mode = mode.strip().lower() or "local"
    if mode not in TIMEZONE_MODES:
        raise ToolError("timezone must be 'local' or 'utc'.")
    return {"timezone": mode}


def _format_offset(dt: datetime) -> str:
    offset = dt.utcoffset()
    if offset is None:
        return "UTC offset unknown"
    total = int(offset.total_seconds())
    sign = "+" if total >= 0 else "-"
    hours, remainder = divmod(abs(total), 3600)
    minutes = remainder // 60
    return f"UTC{sign}{hours:02d}:{minutes:02d}"


def current_datetime(mode: str = "local", now: datetime | None = None) -> dict:
    """Return date/time details for 'local' or 'utc' mode."""
    mode = validate_arguments({"timezone": mode})["timezone"]
    if now is None:
        dt = datetime.now(dt_timezone.utc) if mode == "utc" else datetime.now().astimezone()
    else:
        if not isinstance(now, datetime):
            raise ToolError("now must be a datetime object.")
        if now.tzinfo is None:
            if mode == "utc":
                dt = now.replace(tzinfo=dt_timezone.utc)
            else:
                dt = now.replace(tzinfo=datetime.now().astimezone().tzinfo)
        else:
            dt = now.astimezone(dt_timezone.utc) if mode == "utc" else now.astimezone()
    tz_name = dt.tzname() or ("UTC" if mode == "utc" else "local")
    return {
        "timezone_mode": mode,
        "date": dt.date().isoformat(),
        "time": dt.strftime("%H:%M:%S"),
        "weekday": dt.strftime("%A"),
        "timezone": tz_name,
        "utc_offset": _format_offset(dt),
        "iso_datetime": dt.isoformat(timespec="seconds"),
    }


def execute(arguments: dict, context: dict) -> ToolResult:
    mode = arguments.get("timezone", "local")
    details = current_datetime(mode, now=context.get("now"))
    label = "UTC" if details["timezone_mode"] == "utc" else "local"
    answer_text = (
        f"Current {label} date and time: {details['weekday']}, "
        f"{details['date']} {details['time']} "
        f"(timezone: {details['timezone']}, {details['utc_offset']})."
    )
    return ToolResult(
        tool=TOOL_DATETIME,
        answer_text=answer_text,
        message=(
            "Time source: local machine clock. This tool needs no uploaded "
            "documents."
        ),
        mode_label="Date and time (machine clock)",
        data={
            **details,
            "timezone_label": label,
        },
    )


__all__ = ["TIMEZONE_MODES", "current_datetime", "execute", "validate_arguments"]
