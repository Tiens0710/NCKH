"""Check model access without printing credentials or provider response text."""
import json
from pathlib import Path

import httpx


def main():
    root = Path(__file__).resolve().parents[1]
    key = (root / ".cache/gemini-api-key").read_text().strip()
    with httpx.Client(timeout=30) as client:
        response = client.get("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash",
                              headers={"x-goog-api-key": key})
    try: data = response.json()
    except ValueError: data = {}
    error = data.get("error", {})
    print(json.dumps({"http_status": response.status_code, "model": data.get("name"),
                      "error_status": error.get("status"),
                      "reasons": [entry.get("reason") for entry in error.get("details", []) if "reason" in entry]}, ensure_ascii=True))


if __name__ == "__main__": main()
