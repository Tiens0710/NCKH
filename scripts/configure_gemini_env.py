"""Send the ignored local key to the existing Vercel project's encrypted env via stdin."""
import subprocess
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    key = (root / ".cache/gemini-api-key").read_text().strip()
    result = subprocess.run(["npx.cmd", "--yes", "vercel", "env", "add", "GEMINI_API_KEY", "production", "--sensitive",
                             "--scope", "tengiadd7-6684s-projects"], input=key + "\n", text=True,
                            capture_output=True, cwd=root / "frontend")
    print("Gemini production secret configured." if result.returncode == 0 else "Could not configure Gemini secret; provider output suppressed.")
    raise SystemExit(result.returncode)


if __name__ == "__main__": main()
