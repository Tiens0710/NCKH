"""Configure private demo storage and Vercel secrets without printing secrets."""
import argparse
import json
import secrets
import subprocess
from pathlib import Path

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy-env", action="store_true")
    parser.add_argument("--credentials-file", type=Path, help="Ignored private JSON config for a new demo project")
    args = parser.parse_args()
    values = json.loads(args.credentials_file.read_text()) if args.credentials_file else dotenv_values(ROOT / ".env")
    base = values["SUPABASE_URL"].rstrip("/")
    key = values["SUPABASE_SECRET_KEY"]
    with httpx.Client(timeout=30, headers={"apikey": key, "Authorization": f"Bearer {key}"}) as client:
        response = client.get(f"{base}/storage/v1/bucket/multicam-demo")
        if response.status_code in (400, 404):
            response = client.post(f"{base}/storage/v1/bucket", json={
                "id": "multicam-demo", "name": "multicam-demo", "public": False,
                "file_size_limit": 48 * 1024 * 1024,
            })
        response.raise_for_status()
        print("Private multicam-demo bucket ready")
    token_path = ROOT / ".cache" / "multicam-worker-token"
    token_path.parent.mkdir(exist_ok=True)
    if not token_path.exists():
        token_path.write_text(secrets.token_urlsafe(48))
    if args.deploy_env:
        env = {"SUPABASE_URL": base, "SUPABASE_SECRET_KEY": key,
               "MULTICAM_WORKER_TOKEN": token_path.read_text().strip()}
        for name, value in env.items():
            process = subprocess.run(["C:/Program Files/nodejs/npx.cmd", "--yes", "vercel", "env", "add",
                                      name, "production", "--scope", "tengiadd7-6684s-projects"],
                                     cwd=ROOT / "frontend", input=value + "\n", capture_output=True, text=True)
            if process.returncode:
                raise RuntimeError(f"Could not configure {name}; inspect environment names, never print values")
            print(f"Configured {name}")


if __name__ == "__main__":
    main()
