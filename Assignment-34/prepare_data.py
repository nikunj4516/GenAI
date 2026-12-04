"""
prepare_data.py - builds the long document that is summarized in this assignment from data/Movie_recommendation.csv.

Output:  data/science_fiction_report.txt   a report of about 15,000 characters (4-5 pages) on the 30 most popular
                                           Science Fiction movies in the CSV: introduction with statistics, a catalogue
                                           (one paragraph per movie) and a short analysis section.
         data/key_facts.json               the 8 highest-grossing titles of the report; Task 12 counts how many of them
                                           a summary mentions (a rough measure of coverage).

Every number and sentence comes from the CSV (statistics are computed here); nothing is invented.
Run:  python prepare_data.py
"""

import csv
import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(ROOT, "data", "Movie_recommendation.csv")
OUT_TEXT = os.path.join(ROOT, "data", "science_fiction_report.txt")
OUT_FACTS = os.path.join(ROOT, "data", "key_facts.json")
GENRE = "Science Fiction"
TOP_N = 30


def names(json_text):
    try:
        return [item["name"] for item in json.loads(json_text)]
    except (ValueError, KeyError, TypeError):
        return []


def number(value, cast=float, default=0):
    try:
        return cast(float(value))
    except (TypeError, ValueError):
        return default


def money(value):
    return f"${value / 1_000_000:,.0f} million" if value > 0 else "not listed"


def main():
    with open(CSV_FILE, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    scifi = [r for r in rows if GENRE in names(r.get("genres", "")) and (r.get("overview") or "").strip() and r.get("release_date")]
    scifi.sort(key=lambda r: number(r.get("popularity")), reverse=True)
    top = scifi[:TOP_N]

    revenue = lambda r: number(r.get("revenue"), int)
    rated = [r for r in scifi if number(r.get("vote_count"), int) >= 1000]
    best = max(rated, key=lambda r: number(r.get("vote_average")))
    grossing = sorted(top, key=revenue, reverse=True)
    longest = max(top, key=lambda r: number(r.get("runtime")))
    decades = Counter(f"{r['release_date'][:3]}0s" for r in top)
    companies = Counter(c for r in top for c in names(r.get("production_companies", "")))
    avg_rating = sum(number(r["vote_average"]) for r in top) / len(top)
    total_revenue = sum(revenue(r) for r in top)

    lines = [
        "SCIENCE FICTION MOVIES: A CATALOGUE AND ANALYSIS",
        "",
        "1. INTRODUCTION",
        f"This report looks at the {len(top)} most popular Science Fiction movies in a data set of {len(rows):,} movies. "
        f"Of those movies, {len(scifi):,} belong to the Science Fiction genre. The {len(top)} movies in this report were "
        f"released between {min(r['release_date'][:4] for r in top)} and {max(r['release_date'][:4] for r in top)}. "
        f"Their average audience rating is {avg_rating:.1f} out of 10, and together they earned about "
        f"{money(total_revenue)} at the box office.",
        "",
        "2. CATALOGUE",
        "Each paragraph below describes one movie: release year, running time, audience rating, story, and the companies behind it.",
        "",
    ]
    for i, r in enumerate(top, start=1):
        story = " ".join(r["overview"].split())
        made = ", ".join(names(r.get("production_companies", ""))[:3]) or "unknown companies"
        lines.append(
            f"2.{i} {r['title'].strip()} ({r['release_date'][:4]}). Running time {number(r.get('runtime'), int)} minutes, "
            f"rating {number(r['vote_average']):.1f} out of 10 from {number(r.get('vote_count'), int):,} votes. {story} "
            f"Produced by {made}. Budget: {money(number(r.get('budget'), int))}; revenue: {money(revenue(r))}."
        )
        lines.append("")
    lines += [
        "3. ANALYSIS",
        f"Box office: the highest-grossing movie in this report is {grossing[0]['title'].strip()} with {money(revenue(grossing[0]))}, "
        f"followed by {grossing[1]['title'].strip()} ({money(revenue(grossing[1]))}) and {grossing[2]['title'].strip()} "
        f"({money(revenue(grossing[2]))}).",
        f"Audience opinion: among all Science Fiction movies with at least 1,000 votes, the best rated is {best['title'].strip()} "
        f"({number(best['vote_average']):.1f} out of 10).",
        f"Length: the longest movie in the report is {longest['title'].strip()} at {number(longest.get('runtime'), int)} minutes.",
        "Release years: " + ", ".join(f"{count} {'movie' if count == 1 else 'movies'} from the {decade}" for decade, count in sorted(decades.items())) + ".",
        "Studios: the companies that appear most often are " + ", ".join(f"{c} ({n} movies)" for c, n in companies.most_common(3)) + ".",
        "",
        "4. CONCLUSION",
        "The catalogue shows that popular Science Fiction combines large budgets with big ideas about space, the future and technology, "
        "and that the most successful titles are usually produced by a small group of major studios.",
    ]
    text = "\n".join(lines)
    with open(OUT_TEXT, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(OUT_FACTS, "w", encoding="utf-8") as f:
        json.dump({"key_titles": [r["title"].strip() for r in grossing[:8]], "best_rated": best["title"].strip(),
                   "longest": longest["title"].strip()}, f, indent=2)
    print(f"Wrote {os.path.relpath(OUT_TEXT, ROOT)}: {len(text):,} characters, about {len(text) // 4:,} tokens, {len(top)} movies")
    print(f"Key titles (highest revenue): {[r['title'].strip() for r in grossing[:8]]}")


if __name__ == "__main__":
    main()
