"""Allowlist-based tool dispatcher. The model never executes arbitrary code."""
ALLOWED_TOOLS = {
    "lookup_lab_room": {
        "description": "Look up a fixed sample lab room timetable.",
        "rooms": {
            "A101": "Monday-Friday, 9:00 AM-5:00 PM",
            "B202": "Tuesday-Thursday, 10:00 AM-4:00 PM",
        },
    }
}

def dispatch_tool(name: str, arguments: dict) -> dict:
    if name not in ALLOWED_TOOLS:
        raise ValueError(f"Unknown tool: {name}")
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be an object.")
    if name == "lookup_lab_room":
        room = arguments.get("room")
        if not isinstance(room, str) or room not in ALLOWED_TOOLS[name]["rooms"]:
            raise ValueError("Unknown room. Allowed rooms: A101, B202.")
        return {"room": room, "schedule": ALLOWED_TOOLS[name]["rooms"][room]}
    raise ValueError("Tool is not implemented.")
