"""
run_all.py - the checks of Tasks 1 and 2 that need no account (nothing is uploaded or sent anywhere):

  Task 1  preflight of the app + a rehearsal of the live-URL test against the app started on this computer
  Task 2  the Streamlit-SDK and the Docker-variant configuration of the Hugging Face Space (written to a temporary folder and checked)
  Task 3  written answers: PART3_Platform_Comparison/task3_platform_comparison.md

The real deployments (GitHub, Streamlit Community Cloud, Hugging Face Spaces) need YOUR accounts: follow
PART1_Streamlit_Cloud/task1_deployment_steps.md and PART2_HuggingFace_Spaces/task2_deployment_steps.md, then use the test_live_url scripts.

Run:  python run_all.py
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

STEPS = [
    ("Task 1  preflight", ["PART1_Streamlit_Cloud/task1_prepare_streamlit_cloud.py"]),
    ("Task 1  live-URL rehearsal", ["PART1_Streamlit_Cloud/task1_test_live_url.py", "--local"]),
    ("Task 2  Streamlit-SDK Space", ["PART2_HuggingFace_Spaces/task2_prepare_hf_space.py", "--no-smoke"]),
    ("Task 2  Docker-variant Space", ["PART2_HuggingFace_Spaces/task2_prepare_hf_space.py", "--no-smoke", "--sdk", "docker"]),
]


def main():
    status = {}
    for name, command in STEPS:
        print("\n" + "#" * 70 + f"\n# {name}: {' '.join(command)}\n" + "#" * 70, flush=True)
        code = subprocess.call([sys.executable, os.path.join(ROOT, command[0])] + command[1:], cwd=ROOT)
        status[name] = "done" if code == 0 else f"failed (exit code {code}, see above)"
    print("\n" + "=" * 70 + "\nSUMMARY\n" + "=" * 70)
    for name, result in status.items():
        print(f"  {name:<30}{result}")
    print("  Task 3                        read PART3_Platform_Comparison/task3_platform_comparison.md")
    print("  Deploy for real               PART1_.../task1_deployment_steps.md and PART2_.../task2_deployment_steps.md, then fill deployment_record.md")
    sys.exit(1 if any(v != "done" for v in status.values()) else 0)


if __name__ == "__main__":
    main()
