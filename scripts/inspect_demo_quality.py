"""Read only selected demo job metrics; never print credentials or signed URLs."""
import json
import sys
from pathlib import Path
from uuid import UUID

import httpx


def main():
    root = Path(__file__).resolve().parents[1]
    credentials = json.loads((root / ".cache/live-demo-credentials.json").read_text())
    endpoint = credentials["SUPABASE_URL"].rstrip("/") + "/storage/v1/object/authenticated/multicam-demo/"
    headers = {"apikey": credentials["SUPABASE_SECRET_KEY"],
               "Authorization": "Bearer " + credentials["SUPABASE_SECRET_KEY"]}
    with httpx.Client(headers=headers, timeout=30) as client:
        for value in sys.argv[1:]:
            identifier = str(UUID(value))
            response = client.get(endpoint + f"jobs/{identifier}/outputs/result.json")
            if response.status_code != 200:
                print(json.dumps({"id": identifier, "result_available": False, "http_status": response.status_code}))
                continue
            result = response.json()
            print(json.dumps({"id": identifier, "detector": result.get("detector"), "config": result.get("config"),
                              "metrics": result.get("metrics"), "tracks": len(result.get("tracks", [])),
                              "cameras": [{"id": camera["camera_id"], "width": camera["width"], "height": camera["height"],
                                           "fps": camera["fps"], "frames_sampled": camera["frames_sampled"],
                                           "detections": sum(len(frame["detections"]) for frame in camera["frames"])}
                                          for camera in result.get("cameras", [])]}, ensure_ascii=True))


if __name__ == "__main__":
    main()
