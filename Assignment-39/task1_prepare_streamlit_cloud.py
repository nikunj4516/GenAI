"""
Task 1 (steps 1-2) - Prepare the project for Streamlit Community Cloud: GitHub push + requirements.txt + app.py.

What this script does (nothing is sent anywhere):
  1. checks the app folder (deploy_app/) the way a deployment would need it: app.py, requirements.txt, the data file, valid Python,
     no secrets in the files, .gitignore, file sizes, and that the app really starts (Streamlit's test runner, demo mode)
  2. with --export DIR: copies the clean files to a new folder that becomes your GitHub repository
  3. prints the exact git commands and the Streamlit Community Cloud settings to use

Run:  python PART1_Streamlit_Cloud/task1_prepare_streamlit_cloud.py
      python PART1_Streamlit_Cloud/task1_prepare_streamlit_cloud.py --export ../movie-assistant-repo
Then follow PART1_Streamlit_Cloud/task1_deployment_steps.md (deploy + test the live URL).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import deploy_tools as tools


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", metavar="DIR", help="copy the deployable files to this NEW folder (your future GitHub repository)")
    parser.add_argument("--replace", action="store_true", help="overwrite the export folder if it exists")
    parser.add_argument("--no-smoke", action="store_true", help="skip the start-up test of app.py")
    args = parser.parse_args()

    print("=" * 70 + "\nStep 1 - Is the project ready to deploy?\n" + "=" * 70)
    fails = tools.show(tools.preflight(smoke_test=not args.no_smoke))
    if fails:
        print("\nFix the [FAIL] lines above first, then run this script again.")
        sys.exit(1)

    repo = tools.APP_DIR
    if args.export:
        print("\n" + "=" * 70 + "\nStep 2 - Export a clean copy (your GitHub repository folder)\n" + "=" * 70)
        try:
            copied = tools.export_folder(tools.APP_DIR, args.export, replace=args.replace)
        except FileExistsError as error:
            print("\n" + str(error))
            sys.exit(1)
        repo = os.path.abspath(args.export)
        print(f"\nCopied {len(copied)} files to {repo}:")
        for name in copied:
            print("  " + name)
        print("\n(.env, .streamlit/secrets.toml, caches and .git were left out on purpose.)")

    print("\n" + "=" * 70 + "\nStep 3 - Push to GitHub (do this yourself, with your own account)\n" + "=" * 70)
    print(f"""
  1. Create an EMPTY repository on https://github.com/new  (for example 'genai-movie-assistant'; public is the simplest for Community Cloud).
  2. In a terminal:

     cd "{repo}"
     git init
     git add .
     git status                      # check: no .env and no secrets.toml in the list
     git commit -m "GenAI Movie Assistant"
     git branch -M main
     git remote add origin https://github.com/<your-username>/genai-movie-assistant.git
     git push -u origin main

  3. On https://share.streamlit.io  ->  Create app  ->  use these settings:
       Repository     : <your-username>/genai-movie-assistant
       Branch         : main
       Main file path : app.py
       Advanced settings -> Python version: 3.11 or 3.12 (any supported one)
       Advanced settings -> Secrets: paste   OPENAI_API_KEY = "sk-..."   (or HF_TOKEN = "hf_...")   - optional, demo mode works without

  Details and troubleshooting: PART1_Streamlit_Cloud/task1_deployment_steps.md""")


if __name__ == "__main__":
    main()
