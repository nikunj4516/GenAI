"""
Task 1 (step 4) - Test the live URL of the app on Streamlit Community Cloud.

Checks the deployed app over HTTP (page answers 200, Streamlit health check says 'ok', response time) and, with --browser, opens it in
a real browser, waits until the app title is on the page and saves a SCREENSHOT you can hand in as evidence.

Run:  python PART1_Streamlit_Cloud/task1_test_live_url.py https://<your-app>.streamlit.app
      python PART1_Streamlit_Cloud/task1_test_live_url.py https://<your-app>.streamlit.app --browser
      python PART1_Streamlit_Cloud/task1_test_live_url.py --local        (a rehearsal against the app started on this computer)
A sleeping Community Cloud app first shows a "wake up" page: open the URL once in your browser, press the wake-up button, then test again.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import deploy_tools as tools

TITLE = "GenAI Movie Assistant"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("url", nargs="?", help="the address of the deployed app, e.g. https://my-app.streamlit.app")
    parser.add_argument("--browser", action="store_true", help="also open it in a real browser and save a screenshot (needs Playwright)")
    parser.add_argument("--screenshot", default="live_url_streamlit_cloud.png", help="screenshot file name")
    parser.add_argument("--local", action="store_true", help="rehearsal: start the app on this computer and test that address")
    args = parser.parse_args()
    if not args.url and not args.local:
        parser.print_usage()
        print("\nGive the address of your deployed app (the URL shown after the deployment), or use --local for a rehearsal.")
        sys.exit(1)

    process, url = None, args.url
    if args.local:
        print("Starting the app locally for a rehearsal...")
        try:
            process, url = tools.run_local_server()
        except RuntimeError as error:
            print("\n" + str(error))
            sys.exit(1)
    try:
        print("=" * 70 + f"\nTesting {url}\n" + "=" * 70)
        results = tools.test_live_url(url)
        if args.browser:
            results += tools.browser_check(url, TITLE, args.screenshot)
        fails = tools.show(results)
    finally:
        if process:
            process.terminate()
    if fails:
        print("\nNot ready: see the [FAIL] lines. Common causes: the app is still building, it is asleep, or it is private (Share -> Public).")
        sys.exit(1)
    if any(level == "WARN" for level, _ in results):
        print("\nReachable, but read the [WARN] lines before you call it done.")
        return
    print("\nThe live URL works. Now also try it by hand: ask a question, change a filter, open it on your phone.")


if __name__ == "__main__":
    main()
