"""
Task 2 (step 4) - Test the Hugging Face Space after the deployment.

  1. asks the Hub for the Space's status (RUNNING / BUILDING / BUILD_ERROR ...) and explains what to do for each
  2. tests the live address like Task 1 (HTTP 200, Streamlit health check, response time)
  3. --browser: opens it in a real browser, waits for the app title and saves a screenshot

Run:  python PART2_HuggingFace_Spaces/task2_test_live_url.py --space <your-username>/genai-movie-assistant
      python PART2_HuggingFace_Spaces/task2_test_live_url.py --space <your-username>/genai-movie-assistant --wait 600 --browser
      python PART2_HuggingFace_Spaces/task2_test_live_url.py --url https://<owner>-<name>.hf.space
--wait N keeps asking the Hub for up to N seconds while the Space is building. A private Space cannot be tested without a token (set HF_TOKEN).
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import deploy_tools as tools

TITLE = "GenAI Movie Assistant"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--space", metavar="OWNER/NAME", help="the Space id, e.g. nikunj/genai-movie-assistant")
    parser.add_argument("--url", help="the live address (default: derived from --space)")
    parser.add_argument("--wait", type=int, default=0, metavar="SECONDS", help="wait while the Space builds/starts")
    parser.add_argument("--browser", action="store_true", help="also open it in a real browser and save a screenshot (needs Playwright)")
    parser.add_argument("--screenshot", default="live_url_hugging_face.png", help="screenshot file name")
    args = parser.parse_args()
    if not args.space and not args.url:
        parser.print_usage()
        print("\nGive --space <owner>/<name> (or --url).")
        sys.exit(1)

    results = []
    if args.space:
        print("=" * 70 + f"\nSpace status: {args.space}\n" + "=" * 70)
        started = time.time()
        while True:
            stage, detail = tools.space_stage(args.space)
            print(f"  {time.strftime('%H:%M:%S')}  {stage}  ({detail})")
            if stage in ("RUNNING", "NOT_FOUND", "BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE", "PAUSED", "UNKNOWN") \
                    or time.time() - started >= args.wait:
                break
            time.sleep(15)
        results.append(("OK" if stage == "RUNNING" else ("WARN" if stage in ("BUILDING", "APP_STARTING", "SLEEPING") else "FAIL"),
                        f"stage {stage}: {tools.STAGE_HELP.get(stage, 'see the Space page')}"))
    url = args.url or tools.space_url(args.space)
    print("\n" + "=" * 70 + f"\nTesting {url}\n" + "=" * 70)
    if not any(level == "FAIL" for level, _ in results):
        results += tools.test_live_url(url)
        if args.browser:
            results += tools.browser_check(url, TITLE, args.screenshot)
    fails = tools.show(results)
    if fails:
        print("\nNot ready: open the Space page -> Logs tab for the reason.")
        sys.exit(1)
    if any(level == "WARN" for level, _ in results):
        print("\nReachable, but not fully ready: read the [WARN] lines (a Space that is still building or asleep), then run this again.")
        return
    print("\nThe Space works. Try it by hand too: ask a question, change a filter.")


if __name__ == "__main__":
    main()
