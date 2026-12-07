"""Publish authorized raw simulation clips, not precomputed detection output."""
import json
import shutil
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/multicam/32bb7146-af60-43aa-ac6e-f96dfed152d1/media"
EXPECTED = [172471, 159780, 172372]


def main():
    values = json.loads((ROOT / ".cache/live-demo-credentials.json").read_text())
    key = values["SUPABASE_SECRET_KEY"]
    target = ROOT / "frontend/public/demo/samples"
    target.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60, headers={"apikey": key, "Authorization": f"Bearer {key}"}) as client:
        for index, size in enumerate(EXPECTED, 1):
            source = SOURCE / f"CAM-{index:02d}.mp4"
            if source.stat().st_size != size: raise ValueError("Raw clip does not match sample catalog")
            name = f"CAM-{index}.mp4"
            shutil.copyfile(source, target / name)
            response = client.post(values["SUPABASE_URL"] + f"/storage/v1/object/multicam-demo/samples/hallway-v1/{name}",
                                   content=source.read_bytes(), headers={"Content-Type": "video/mp4", "x-upsert": "true"})
            if not response.is_success: raise RuntimeError(f"Cannot publish raw sample {name}: HTTP {response.status_code}")
            print(f"Published raw input {name} ({size} bytes)")


if __name__ == "__main__": main()
