"""
Task 2 - Deploy on Hugging Face Spaces: create the Space, upload the files, configure README.md.

Default (safe) mode - nothing is sent anywhere:
  * checks the app folder and the Spaces configuration block at the top of deploy_app/README.md
  * --export DIR   writes the exact files that go into the Space
  * --sdk docker   prepares the Docker variant (Dockerfile + 'sdk: docker' + app_port) - use it when the Streamlit SDK is not
                   offered for your account (Hugging Face changed its free Space rules in 2026, see PART3 notes)

Upload mode (you decide, with your own token):
  * --upload OWNER/NAME   creates the Space (if needed) and uploads the files with huggingface_hub; needs a WRITE token in HF_TOKEN
                          (or `huggingface-cli login`). --secret OPENAI_API_KEY copies that environment variable into the Space's secrets.

Run:  python PART2_HuggingFace_Spaces/task2_prepare_hf_space.py
      python PART2_HuggingFace_Spaces/task2_prepare_hf_space.py --export ../space-files
      python PART2_HuggingFace_Spaces/task2_prepare_hf_space.py --sdk docker --export ../space-files-docker
      python PART2_HuggingFace_Spaces/task2_prepare_hf_space.py --upload <your-username>/genai-movie-assistant --secret OPENAI_API_KEY
Then test it:  python PART2_HuggingFace_Spaces/task2_test_live_url.py --space <your-username>/genai-movie-assistant
"""

import argparse
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import deploy_tools as tools

DOCKERFILE = '''FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# Spaces run the container as user 1000
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --user -r requirements.txt
COPY --chown=user . .

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
'''
DOCKERIGNORE = ".git\n__pycache__\n*.pyc\n.env\n.streamlit/secrets.toml\n"


def docker_readme(text):
    """README.md for a Docker Space: same title/emoji/colors, sdk: docker, app_port 8501 (no sdk_version / app_file)."""
    data, error = tools.parse_front_matter_text(text)
    keep = ["title", "emoji", "colorFrom", "colorTo"]
    block = [f"{k}: {data[k]}" for k in keep if data.get(k)] + ["sdk: docker", "app_port: 8501", "pinned: false"]
    if data.get("short_description"):
        block.append(f"short_description: {data['short_description']}")
    body = re.sub(r"\A---\n.*?\n---\n", "", text, count=1, flags=re.DOTALL)
    return "---\n" + "\n".join(block) + "\n---\n" + body


def build_export(sdk, dst, replace):
    """Write the Space files to `dst` and return the list of files."""
    copied = tools.export_folder(tools.APP_DIR, dst, replace=replace)
    if sdk == "docker":
        readme = os.path.join(dst, "README.md")
        text = open(readme, encoding="utf-8").read()
        open(readme, "w", encoding="utf-8").write(docker_readme(text))
        open(os.path.join(dst, "Dockerfile"), "w", encoding="utf-8").write(DOCKERFILE)
        open(os.path.join(dst, ".dockerignore"), "w", encoding="utf-8").write(DOCKERIGNORE)
        copied = sorted(set(copied) | {"Dockerfile", ".dockerignore"})
    return copied


def upload(repo_id, folder, sdk, private, secrets, assume_yes):
    """Create the Space and upload the folder with huggingface_hub. Returns the process exit code."""
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("\nhuggingface_hub is not installed:  pip install huggingface_hub")
        return 1
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+", repo_id):
        print(f"\n'{repo_id}' is not a Space id. Use  <your-username>/<space-name>  (letters, digits, - _ .)")
        return 1
    values = {}
    for name in secrets:
        if not os.environ.get(name):
            print(f"\n--secret {name}: the environment variable {name} is not set on this computer (export it first, it is never printed).")
            return 1
        values[name] = os.environ[name]
    print(f"\nAbout to create (if needed) and upload to the Space '{repo_id}' ({'private' if private else 'public'}, sdk={sdk}):")
    print(f"  folder : {folder}\n  secrets: {', '.join(values) or 'none'}")
    if not assume_yes and input("Type yes to continue: ").strip().lower() != "yes":
        print("Cancelled - nothing was sent.")
        return 1
    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    try:
        api.create_repo(repo_id=repo_id, repo_type="space", space_sdk=sdk, private=private, exist_ok=True)
        api.upload_folder(folder_path=folder, repo_id=repo_id, repo_type="space", commit_message="Deploy GenAI Movie Assistant")
        for name, value in values.items():
            api.add_space_secret(repo_id=repo_id, key=name, value=value)
    except Exception as error:      # noqa: BLE001
        text = str(error)
        print(f"\nUpload failed ({type(error).__name__}): {text[:300]}")
        if "401" in text or "Invalid" in text or "token" in text.lower():
            print("  -> Use a token with WRITE permission: https://huggingface.co/settings/tokens  (HF_TOKEN=...)")
        elif "403" in text or "PRO" in text or "paid" in text.lower() or "quota" in text.lower():
            print("  -> Hugging Face may require a PRO plan or credit for this kind of Space on a free account (see PART3 notes).\n"
                  "     Options: try the other SDK (--sdk docker / --sdk streamlit), or deploy on Streamlit Community Cloud (Part 1).")
        return 1
    print(f"\nUploaded. Space page : https://huggingface.co/spaces/{repo_id}\n  live address : {tools.space_url(repo_id)}")
    print("The first build takes a few minutes. Watch the Logs tab, then run:\n"
          f"  python PART2_HuggingFace_Spaces/task2_test_live_url.py --space {repo_id} --wait 600")
    if not values:
        print("No secrets were uploaded: the app runs in demo mode. Add OPENAI_API_KEY or HF_TOKEN under the Space's Settings -> Variables and secrets.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Prepare (and optionally upload) the Hugging Face Space.")
    parser.add_argument("--sdk", choices=["streamlit", "docker"], default="streamlit", help="Space type (default: streamlit)")
    parser.add_argument("--export", metavar="DIR", help="write the Space files into this NEW folder")
    parser.add_argument("--replace", action="store_true", help="overwrite the export folder if it exists")
    parser.add_argument("--upload", metavar="OWNER/NAME", help="create the Space and upload the files (needs a write token)")
    parser.add_argument("--private", action="store_true", help="with --upload: make the Space private")
    parser.add_argument("--secret", action="append", default=[], metavar="NAME", help="with --upload: copy this environment variable into the Space secrets")
    parser.add_argument("--yes", action="store_true", help="with --upload: do not ask for confirmation")
    parser.add_argument("--no-smoke", action="store_true", help="skip the start-up test of app.py")
    args = parser.parse_args()

    print("=" * 70 + "\nStep 1 - Is the project ready?\n" + "=" * 70)
    if tools.show(tools.preflight(smoke_test=not args.no_smoke)):
        print("\nFix the [FAIL] lines first.")
        sys.exit(1)

    print("\n" + "=" * 70 + f"\nStep 2 - The Spaces configuration (README.md), sdk = {args.sdk}\n" + "=" * 70)
    temp = None
    export = args.export
    if args.sdk == "streamlit" and not export and not args.upload:
        fails = tools.show(tools.check_front_matter(tools.APP_DIR, "streamlit"))
    else:
        if not export:
            temp = tempfile.TemporaryDirectory()
            export = os.path.join(temp.name, "space")
        try:
            copied = build_export(args.sdk, export, args.replace)
        except FileExistsError as error:
            print("\n" + str(error))
            sys.exit(1)
        print(f"\nThe Space files ({len(copied)}) are in {os.path.abspath(export)}\n")
        fails = tools.show(tools.check_front_matter(export, args.sdk))
        print("\nThe configuration block at the top of that README.md:")
        for line in open(os.path.join(export, "README.md"), encoding="utf-8").read().split("---")[1].strip().splitlines():
            print("  " + line)
    if fails:
        print("\nFix the [FAIL] lines first.")
        sys.exit(1)

    if args.upload:
        code = upload(args.upload, export, args.sdk, args.private, args.secret, args.yes)
        if temp:
            temp.cleanup()
        sys.exit(code)

    print("\n" + "=" * 70 + "\nStep 3 - Create the Space (by hand, or with --upload)\n" + "=" * 70)
    print(f"""
  By hand: https://huggingface.co/new-space -> name it -> SDK: {'Streamlit' if args.sdk == 'streamlit' else 'Docker (blank)'} -> hardware: CPU basic (free, if offered)
           -> Create Space -> Files -> upload the files from {os.path.abspath(export) if export else 'deploy_app/'}   (or connect/push a Git repository)
           -> Settings -> Variables and secrets -> New secret: OPENAI_API_KEY (or HF_TOKEN)   [optional: demo mode works without]
  Or with this script:  python PART2_HuggingFace_Spaces/task2_prepare_hf_space.py --sdk {args.sdk} --upload <your-username>/genai-movie-assistant --secret OPENAI_API_KEY

  Details and troubleshooting: PART2_HuggingFace_Spaces/task2_deployment_steps.md""")
    if temp:
        temp.cleanup()


if __name__ == "__main__":
    main()
