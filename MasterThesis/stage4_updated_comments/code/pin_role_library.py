"""Validated, cached pin vocabulary. No fuzzy matching or per-step file access."""
import json
import re
from functools import lru_cache
from pathlib import Path


def pin_key(name):
    # Keep differential polarity; slashes join a multifunction name, not a path.
    return re.sub(r"[^A-Z0-9+-]", "", str(name).upper().replace("−", "-"))


@lru_cache(maxsize=1)
def load_library():
    path = Path(__file__).with_name("pin_roles.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported pin-role library schema")
    aliases, patterns, profiles = {}, [], []
    for role, entry in data["roles"].items():
        for name in entry.get("aliases", []):
            key = pin_key(name)
            if key in aliases and aliases[key] != role:
                raise ValueError(f"Pin alias {name!r} has conflicting roles")
            aliases[key] = role
        patterns.extend((re.compile(p), role) for p in entry.get("patterns", []))
    ids = set()
    for entry in data["device_profiles"]:
        if entry["id"] in ids:
            raise ValueError(f"Duplicate device profile {entry['id']}")
        ids.add(entry["id"])
        mapping = {pin_key(k): v for k, v in entry["pins"].items()}
        if any(role not in data["roles"] for role in mapping.values()):
            raise ValueError(f"Unknown pin role in profile {entry['id']}")
        profiles.append((re.compile(entry["value_pattern"]), entry, mapping))
    return aliases, patterns, profiles


def device_profile(value):
    matches = [(entry, mapping) for pattern, entry, mapping in load_library()[2]
               if pattern.fullmatch(str(value).strip().upper())]
    if len(matches) > 1:
        raise ValueError(f"Overlapping device profiles for {value!r}")
    return matches[0] if matches else (None, {})


def classify_pin(name, profile_pins=None):
    key = pin_key(name)
    if profile_pins and key in profile_pins:
        return profile_pins[key]
    aliases, patterns, _ = load_library()
    if key in aliases:
        return aliases[key]
    matches = {role for pattern, role in patterns if pattern.fullmatch(key)}
    return matches.pop() if len(matches) == 1 else "unknown"
