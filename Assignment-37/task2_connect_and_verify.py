"""Task 2: Connect LangChain with AstraDB.

  1. Install the AstraDB LangChain integration:   pip install langchain-astradb   (in requirements.txt)
  2. Connect with the application TOKEN and the API ENDPOINT
  3. Verify the connection (list the collections through the Data API)

Run:  python "PART 2 — Connect LangChain with AstraDB/task2_connect_and_verify.py"
"""
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.astra import AstraConfigError, AstraConnectionError, verify_connection  # noqa: E402


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "NOT INSTALLED (pip install -r requirements.txt)"


def main() -> int:
    print("=" * 70)
    print("TASK 2: Connect LangChain with AstraDB")
    print("=" * 70)
    print(f"[1] langchain-astradb : {package_version('langchain-astradb')}")
    print(f"    astrapy           : {package_version('astrapy')}")

    print("\n[2] Connecting with the token and the endpoint from .env ...")
    try:
        info = verify_connection()
    except (AstraConfigError, AstraConnectionError) as exc:
        print(f"[FAIL] {exc}")
        return 1

    print("\n[3] Connection verified")
    print(f"    endpoint   : {info.endpoint}")
    if info.database_name:
        print(f"    database   : {info.database_name} ({info.region})")
    print(f"    keyspace   : {info.keyspace}")
    print(f"    collections: {info.collections or '(none yet)'}")
    if config.ASTRA_COLLECTION in info.collections:
        print(f"    '{config.ASTRA_COLLECTION}' already exists and will be reused.")
    else:
        print(f"    '{config.ASTRA_COLLECTION}' does not exist yet; it is created automatically in Task 4.")
    print("\n[OK] LangChain / AstraDB connection works.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
