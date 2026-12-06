"""
deploy_tools.py - shared helpers of the deployment tasks (no third-party packages needed, except for the optional browser check).

    preflight(folder)            -> list of (level, message) checks of the app folder; level = OK / WARN / FAIL
    check_front_matter(folder)   -> the same for the Hugging Face Spaces block at the top of README.md
    export_folder(src, dst, ...) -> a clean copy of the app (no secrets, no caches) ready for `git init`
    test_live_url(url)           -> HTTP checks of a deployed Streamlit app
    space_url(space_id) / space_stage(space_id)
"""

import ast
import json
import os
import re
import shutil
import statistics
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(ROOT, "deploy_app")
SECRET_PATTERNS = [(re.compile(r"sk-[A-Za-z0-9_\-]{20,}"), "an OpenAI-style key"), (re.compile(r"hf_[A-Za-z0-9]{20,}"), "a Hugging Face token"),
                   (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "a GitHub token")]
SKIP_DIRS = {"__pycache__", ".git", ".venv", "venv", ".pytest_cache"}
SKIP_FILES = {"secrets.toml", ".env"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".toml", ".example", ".yaml", ".yml", ".json", ".cfg", ".ini", ""}
COLORS = {"red", "yellow", "green", "blue", "indigo", "purple", "pink", "gray"}
ICONS = {"OK": "[ OK ]", "WARN": "[WARN]", "FAIL": "[FAIL]"}


def show(results):
    """Print the checks and return the number of failures."""
    for level, message in results:
        print(f"  {ICONS[level]} {message}")
    fails = sum(1 for level, _ in results if level == "FAIL")
    warns = sum(1 for level, _ in results if level == "WARN")
    print(f"\n  {len(results)} checks: {len(results) - fails - warns} ok, {warns} warning(s), {fails} failure(s)")
    return fails


# ------------------------------------------------------------------ files
def project_files(folder):
    """Relative paths of the files that would be deployed (skips caches and secret files)."""
    found = []
    for base, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            if name in SKIP_FILES or name.endswith(".pyc"):
                continue
            found.append(os.path.relpath(os.path.join(base, name), folder).replace("\\", "/"))
    return sorted(found)


def read_requirements(folder):
    path = os.path.join(folder, "requirements.txt")
    if not os.path.exists(path):
        return None
    lines = [line.split("#")[0].strip() for line in open(path, encoding="utf-8")]
    return [line for line in lines if line]


def preflight(folder=None, smoke_test=True):
    """Everything that can be checked BEFORE deploying. Returns [(level, message)]."""
    folder = folder or APP_DIR
    results = []

    def add(level, message):
        results.append((level, message))

    if not os.path.isdir(folder):
        return [("FAIL", f"folder not found: {folder}")]
    files = project_files(folder)

    # 1 required files
    for required in ("app.py", "requirements.txt", "README.md"):
        add("OK" if required in files else "FAIL", f"{required} is in the repository root" if required in files else f"{required} is missing from the repository root")
    for name in ("data/Movie_recommendation.csv",):
        add("OK" if name in files else "FAIL", f"{name} is present" if name in files else f"{name} is missing - the app cannot start without it")

    # 2 requirements
    requirements = read_requirements(folder)
    if requirements is not None:
        names = [re.split(r"[<>=!~\[; ]", r, 1)[0].lower().replace("_", "-") for r in requirements]
        add("OK" if "streamlit" in names else "WARN", "streamlit is listed in requirements.txt" if "streamlit" in names
            else "streamlit is not listed in requirements.txt (the platform then installs its own default version)")
        bad = [r for r in requirements if r.startswith(("-e", "git+", "/", ".", "file:")) or "://" in r]
        add("FAIL" if bad else "OK", f"requirements.txt contains local or VCS entries that the platforms cannot install: {bad}" if bad
            else "requirements.txt only lists installable package names")
        if "pillow" in names or "torch" in names:
            add("WARN", "heavy packages (torch/pillow) make the first build slow - remove them if the app does not need them")
    # 3 syntax of every Python file
    for name in [f for f in files if f.endswith(".py")]:
        try:
            ast.parse(open(os.path.join(folder, name), encoding="utf-8").read())
            add("OK", f"{name} has valid Python syntax")
        except SyntaxError as error:
            add("FAIL", f"{name} has a syntax error: line {error.lineno}: {error.msg}")
    # 4 secrets must not be in the repository
    leaked = []
    for name in files:
        if os.path.splitext(name)[1] in TEXT_SUFFIXES and not name.endswith(".csv"):
            text = open(os.path.join(folder, name), encoding="utf-8", errors="ignore").read()
            leaked += [f"{name}: {what}" for pattern, what in SECRET_PATTERNS if pattern.search(text)]
    add("FAIL" if leaked else "OK", f"secret(s) found in files: {leaked}" if leaked else "no API key or token is written in any file")
    ignore = open(os.path.join(folder, ".gitignore"), encoding="utf-8").read() if ".gitignore" in files else ""
    for needed in (".streamlit/secrets.toml", ".env"):
        add("OK" if needed in ignore else "FAIL", f".gitignore protects {needed}" if needed in ignore else f".gitignore does not list {needed}")
    for real in (".streamlit/secrets.toml", ".env"):
        if os.path.exists(os.path.join(folder, real)):
            add("WARN", f"{real} exists on this computer - it is excluded from the export, never commit it")
    # 5 size
    biggest = max(((os.path.getsize(os.path.join(folder, f)), f) for f in files), default=(0, ""))
    total = sum(os.path.getsize(os.path.join(folder, f)) for f in files)
    add("FAIL" if biggest[0] > 100 * 1024 * 1024 else "OK", f"largest file: {biggest[1]} ({biggest[0] / 1e6:.1f} MB; GitHub refuses files over 100 MB), "
        f"total {total / 1e6:.1f} MB")
    if biggest[0] > 10 * 1024 * 1024:
        add("WARN", "a file over 10 MB needs Git LFS on Hugging Face Spaces")
    # 6 does the app really start?  (Streamlit's own test runner, demo mode = no keys)
    if smoke_test and "app.py" in files:
        results.extend(smoke(folder))
    return results


def smoke(folder):
    """Run app.py with Streamlit's AppTest in demo mode (no key) and report whether it starts without an exception."""
    previous = {k: os.environ.pop(k, None) for k in ("OPENAI_API_KEY", "HF_TOKEN", "HF_ENDPOINT_URL", "LLM_PROVIDER", "SPACE_ID")}
    cwd = os.getcwd()
    try:
        from streamlit.testing.v1 import AppTest

        os.chdir(folder)
        sys.path.insert(0, folder)
        started = time.time()
        at = AppTest.from_file(os.path.join(folder, "app.py"), default_timeout=90)
        at.secrets["LLM_PROVIDER"] = "none"          # demo mode even when a real secrets.toml exists: the check must not spend API credit
        at.run()
        if at.exception:
            return [("FAIL", f"app.py raised an exception on start: {at.exception[0].value[:150]}")]
        out = [("OK", f"app.py starts without errors in demo mode ({time.time() - started:.1f}s)")]
        at.text_input(key="query").set_value("space adventure"); [b for b in at.button if b.label == "Recommend"][0].click().run()
        out.append(("OK", "a test question returns movies") if len(at.expander) and not at.exception else
                   ("FAIL", "a test question did not return movies"))
        return out
    except ImportError:
        return [("WARN", "streamlit is not installed here, so the start-up test was skipped (pip install -r deploy_app/requirements.txt)")]
    except Exception as error:      # noqa: BLE001
        return [("FAIL", f"the start-up test crashed: {type(error).__name__}: {str(error)[:150]}")]
    finally:
        os.chdir(cwd)
        if folder in sys.path:
            sys.path.remove(folder)
        sys.modules.pop("movie_assistant", None)
        for key, value in previous.items():
            if value is not None:
                os.environ[key] = value


def export_folder(src, dst, replace=False):
    """Copy the deployable files of `src` into the new folder `dst`; returns the list of copied files."""
    if os.path.exists(dst):
        if not replace:
            raise FileExistsError(f"{dst} already exists. Choose a new folder, or add --replace.")
        shutil.rmtree(dst)
    copied = project_files(src)
    for name in copied:
        target = os.path.join(dst, name)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copy2(os.path.join(src, name), target)
    return copied


# ------------------------------------------------------------------ Hugging Face Spaces configuration
def parse_front_matter(path):
    """({key: value}, error) of the YAML block at the very top of a README.md (flat key: value lines only)."""
    if not os.path.exists(path):
        return {}, "README.md not found"
    return parse_front_matter_text(open(path, encoding="utf-8").read())


def parse_front_matter_text(text):
    """Same as parse_front_matter, for the text of the file."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, "README.md must START with a line containing only ---  (the Spaces configuration block)"
    try:
        end = lines[1:].index("---") + 1
    except ValueError:
        return {}, "the configuration block is not closed with a second --- line"
    data = {}
    for line in lines[1:end]:
        if ":" in line and not line.startswith((" ", "-", "#")):
            key, value = line.split(":", 1)
            data[key.strip()] = value.split(" #")[0].strip().strip('"').strip("'")
    return data, ""


def check_front_matter(folder=None, sdk=None):
    """Checks of the Spaces README.md block. `sdk` = the sdk the Space will use (streamlit or docker); default: the one written there."""
    folder = folder or APP_DIR
    data, error = parse_front_matter(os.path.join(folder, "README.md"))
    if error:
        return [("FAIL", error)]
    results = []

    def add(level, message):
        results.append((level, message))

    for key in ("title", "emoji", "colorFrom", "colorTo", "sdk"):
        add("OK" if data.get(key) else "FAIL", f"{key}: {data[key]}" if data.get(key) else f"{key} is missing in the configuration block")
    for key in ("colorFrom", "colorTo"):
        if data.get(key) and data[key] not in COLORS:
            add("FAIL", f"{key} must be one of {sorted(COLORS)} (got '{data[key]}')")
    kind = sdk or data.get("sdk")
    if kind not in ("streamlit", "docker", "gradio", "static"):
        add("FAIL", f"sdk must be streamlit, docker, gradio or static (got '{kind}')")
    if kind == "streamlit":
        add("OK" if data.get("sdk_version") else "FAIL", f"sdk_version: {data['sdk_version']}" if data.get("sdk_version") else
            "sdk_version is missing (the Streamlit version the Space installs)")
        app_file = data.get("app_file", "app.py")
        add("OK" if os.path.exists(os.path.join(folder, app_file)) else "FAIL", f"app_file: {app_file} exists" if
            os.path.exists(os.path.join(folder, app_file)) else f"app_file {app_file} does not exist")
        if data.get("sdk_version") and not re.fullmatch(r"\d+\.\d+\.\d+", data["sdk_version"]):
            add("FAIL", f"sdk_version must look like 1.44.1 (got '{data['sdk_version']}')")
        reqs = read_requirements(folder) or []
        pinned = [r for r in reqs if r.lower().startswith("streamlit") and "==" in r and data.get("sdk_version") and data["sdk_version"] not in r]
        add("WARN" if pinned else "OK", f"requirements.txt pins a different streamlit version than sdk_version: {pinned}" if pinned
            else "requirements.txt does not conflict with sdk_version")
    if kind == "docker":
        add("OK" if data.get("app_port") else "WARN", f"app_port: {data['app_port']}" if data.get("app_port") else "app_port not set (default 7860)")
        add("OK" if os.path.exists(os.path.join(folder, "Dockerfile")) else "FAIL", "Dockerfile present" if os.path.exists(os.path.join(folder, "Dockerfile"))
            else "Dockerfile is missing (a Docker Space needs one)")
    return results


# ------------------------------------------------------------------ testing a live URL
def fetch(url, timeout=30):
    """(status, final_url, body_text, seconds) - follows redirects; status None when the server cannot be reached."""
    request = urllib.request.Request(url, headers={"User-Agent": "deploy-check/1.0"})
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.geturl(), response.read(300000).decode("utf-8", "ignore"), time.time() - started
    except urllib.error.HTTPError as error:
        return error.code, url, "", time.time() - started
    except (urllib.error.URLError, OSError, ValueError) as error:
        return None, url, str(error), time.time() - started


def test_live_url(url, repeats=3):
    """HTTP checks of a deployed Streamlit app. Returns [(level, message)]."""
    results = []
    url = url.strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        return [("FAIL", f"'{url}' is not a web address (it must start with https://)")]
    if url.startswith("http://") and "localhost" not in url and "127.0.0.1" not in url:
        results.append(("WARN", "the address uses http:// - deployed apps are served over https://"))

    status, final, body, seconds = fetch(url)
    if status is None:
        return results + [("FAIL", f"cannot reach {url}: {body[:120]}  (is the app running? is the address typed correctly?)")]
    if "share.streamlit.io/-/auth" in final or "/-/login" in final:
        return results + [("WARN", "the app asks for a sign-in: it is private. Make it public (Share -> Public) so that others can open it")]
    if status != 200:
        return results + [("FAIL", f"the page answered HTTP {status} (200 expected)")]
    results.append(("OK", f"the page answers HTTP 200 ({seconds:.1f}s)"))
    results.append(("OK", "the page is the Streamlit app shell") if "streamlit" in body.lower() or "enable javascript" in body.lower()
                   else ("WARN", "the page does not look like a Streamlit app shell (it may be a platform page: sleeping, building, error)"))

    status, _, body, _ = fetch(url + "/_stcore/health")
    results.append(("OK", "health check /_stcore/health answers 'ok'") if status == 200 and body.strip() == "ok" else
                   ("FAIL" if status is not None else "WARN",
                    f"health check /_stcore/health answered {status}: {body.strip()[:60]!r} (a sleeping or still building app does not answer)"))

    times = [fetch(url)[3] for _ in range(max(1, repeats))]
    results.append(("OK", f"response time over {len(times)} requests: median {statistics.median(times):.2f}s, slowest {max(times):.2f}s"))
    return results


def browser_check(url, title_text, screenshot, wait_seconds=45):
    """Open the app in a real browser (Playwright), wait until `title_text` is on the page and save a screenshot."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return [("WARN", "browser check skipped: Playwright is not installed (pip install playwright && playwright install chromium)")]
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1300, "height": 900})
            page.goto(url, timeout=60000)
            try:
                page.get_by_text(title_text).first.wait_for(timeout=wait_seconds * 1000)
                found = True
            except Exception:      # noqa: BLE001
                found = False
            page.screenshot(path=screenshot, full_page=True)
            browser.close()
    except Exception as error:      # noqa: BLE001
        return [("FAIL", f"the browser could not open the app: {type(error).__name__}: {str(error)[:120]}")]
    level = "OK" if found else "FAIL"
    return [(level, f"the page shows '{title_text}' in a real browser" if found else
             f"'{title_text}' did not appear within {wait_seconds}s (still building, sleeping or crashed - open the screenshot)"),
            ("OK", f"screenshot saved: {screenshot}")]


# ------------------------------------------------------------------ Hugging Face Space helpers
def hub_endpoint():
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def space_url(space_id):
    """https://<owner>-<name>.hf.space for 'owner/name' (lower case, other characters become '-')."""
    owner, _, name = space_id.partition("/")
    slug = re.sub(r"[^a-z0-9]+", "-", f"{owner}-{name}".lower()).strip("-")
    return f"https://{slug}.hf.space"


def space_stage(space_id):
    """(stage, detail) from the Hub API: RUNNING, BUILDING, SLEEPING, PAUSED, RUNTIME_ERROR, BUILD_ERROR, CONFIG_ERROR, NO_APP_FILE ..."""
    status, _, body, _ = fetch(f"{hub_endpoint()}/api/spaces/{space_id}")
    if status == 404:
        return "NOT_FOUND", "no Space with this id (is it public? is the id 'owner/name'?)"
    if status != 200:
        return "UNKNOWN", f"the Hub answered {status}: {body[:100]}"
    try:
        info = json.loads(body)
    except ValueError:
        return "UNKNOWN", "the Hub answer could not be read"
    runtime = info.get("runtime") or {}
    return runtime.get("stage", "UNKNOWN"), f"sdk={info.get('sdk')} hardware={(runtime.get('hardware') or {}).get('current')}"


STAGE_HELP = {
    "RUNNING": "the Space is running",
    "BUILDING": "still building - wait a few minutes and run this again (open the Space's Logs tab to watch)",
    "APP_STARTING": "the build finished, the app is starting - run this again in a minute",
    "SLEEPING": "the Space sleeps after inactivity - open its URL once to wake it, then run this again",
    "PAUSED": "the Space is paused - restart it in its Settings",
    "BUILD_ERROR": "the build failed - open the Logs tab; usually a package in requirements.txt cannot be installed",
    "RUNTIME_ERROR": "the app crashed - open the Logs tab and read the last lines",
    "CONFIG_ERROR": "the README.md configuration block is wrong - run task2_prepare_hf_space.py to check it",
    "NO_APP_FILE": "the Space has no app file - app_file in README.md must name an existing file",
    "NOT_FOUND": "no such Space",
}


# ------------------------------------------------------------------ a local rehearsal of the live-URL test
def run_local_server(folder=None, wait=60):
    """Start the app with `streamlit run` on a free port. Returns (process, url) when it answers, else raises RuntimeError."""
    import socket
    import subprocess

    folder = folder or APP_DIR
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, LLM_PROVIDER="none")
    process = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true", "--server.port", str(port),
                                "--server.address", "127.0.0.1", "--browser.gatherUsageStats", "false"],
                               cwd=folder, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    started = time.time()
    while time.time() - started < wait:
        if process.poll() is not None:
            raise RuntimeError("streamlit exited immediately (is streamlit installed?  pip install -r deploy_app/requirements.txt)")
        if fetch(url + "/_stcore/health", timeout=2)[0] == 200:
            return process, url
        time.sleep(0.5)
    process.terminate()
    raise RuntimeError(f"the local server did not answer within {wait}s")
