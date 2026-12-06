"""Task 1 (check): validate the AstraDB settings in .env.

Checks the FORMAT of the application token, the API endpoint and the collection name.
No network call is made; Task 2 does the real connection.

Run:  python "PART 1 — Getting Started with AstraDB/task1_check_credentials.py"
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.astra import AstraConfigError, validate_credentials  # noqa: E402


def mask(value: str) -> str:
    return "(not set)" if not value else (value[:8] + "..." + value[-4:] if len(value) > 16 else "***")


def main() -> int:
    print("=" * 70)
    print("TASK 1: Check the AstraDB settings")
    print("=" * 70)
    print(f"Application token : {mask(config.ASTRA_TOKEN)}")
    print(f"API endpoint      : {config.ASTRA_ENDPOINT or '(not set)'}")
    print(f"Keyspace          : {config.ASTRA_KEYSPACE or '(default keyspace)'}")
    print(f"Collection        : {config.ASTRA_COLLECTION}")
    try:
        validate_credentials()
    except AstraConfigError as exc:
        print(f"\n[FAIL] {exc}")
        print('       Steps to get the values: see "task1_astradb_setup_guide.md"')
        return 1
    print("\n[OK] The settings look correct. Next: Task 2 makes the real connection.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
