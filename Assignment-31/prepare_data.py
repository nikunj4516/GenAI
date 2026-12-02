"""
prepare_data.py - turns data/Movie_recommendation.csv into the PDF documents of this assignment.

The assignment needs "one or more PDF documents, long enough to require chunking". This script writes one PDF guide per
genre into data/pdfs/ (the PDFs are already included; run this script only to regenerate them):

    data/pdfs/action_movies.pdf, comedy_movies.pdf, ...   (the 45 most popular movies of each main genre)

Every movie is one block of text (title, release date, runtime, rating, genres, tagline, story, keywords, production,
budget and revenue). Nothing is invented: every value comes from the CSV. Needs:  pip install reportlab

You can also put your OWN PDFs into data/pdfs/ (or upload one in the Streamlit app): the chatbot works with any text PDF.

Run:  python prepare_data.py
"""

import csv
import json
import os
import re
from xml.sax.saxutils import escape

ROOT = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(ROOT, "data", "Movie_recommendation.csv")
OUT_DIR = os.path.join(ROOT, "data", "pdfs")
GENRES = ["Action", "Adventure", "Animation", "Comedy", "Drama", "Horror", "Science Fiction", "Thriller"]
MOVIES_PER_GUIDE = 45
FONT_FILES = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]


def names(json_text):
    try:
        return [item["name"] for item in json.loads(json_text)]
    except (ValueError, KeyError, TypeError):
        return []


def money(value):
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return "not listed"
    return f"{number:,} USD" if number > 0 else "not listed"


def entry_lines(row):
    story = " ".join((row.get("overview") or "").split())
    return [
        f"Title: {row['title'].strip()}",
        f"Released: {row.get('release_date') or 'unknown'} | Runtime: {row.get('runtime') or 'unknown'} minutes | "
        f"Rating: {row.get('vote_average')} out of 10 ({row.get('vote_count')} votes)",
        f"Genres: {', '.join(names(row.get('genres', ''))) or 'unknown'}",
        f"Tagline: {(row.get('tagline') or 'none').strip()}",
        f"Story: {story}",
        f"Keywords: {', '.join(names(row.get('keywords', ''))) or 'none'}",
        f"Production: {', '.join(names(row.get('production_companies', ''))) or 'unknown'} | "
        f"Countries: {', '.join(names(row.get('production_countries', ''))) or 'unknown'}",
        f"Budget: {money(row.get('budget'))} | Revenue: {money(row.get('revenue'))}",
    ]


def write_pdf(path, heading, subtitle, rows):
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer

    font = "Helvetica"
    for file in FONT_FILES:
        if os.path.exists(file):
            pdfmetrics.registerFont(TTFont("GuideFont", file))
            font = "GuideFont"
            break
    h1 = ParagraphStyle("h1", fontName=font, fontSize=18, leading=22, spaceAfter=6)
    sub = ParagraphStyle("sub", fontName=font, fontSize=10, leading=13, spaceAfter=14)
    body = ParagraphStyle("body", fontName=font, fontSize=9.5, leading=12.5, alignment=TA_LEFT)

    story = [Paragraph(escape(heading), h1), Paragraph(escape(subtitle), sub)]
    for row in rows:
        block = [Paragraph(escape(line), body) for line in entry_lines(row)] + [Spacer(1, 0.45 * cm)]
        story.append(KeepTogether(block))

    SimpleDocTemplate(path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                      title=heading, author="Generated from Movie_recommendation.csv").build(story)


def main():
    with open(CSV_FILE, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("title") and (r.get("overview") or "").strip()]

    def popularity(row):
        try:
            return float(row.get("popularity") or 0)
        except ValueError:
            return 0.0

    rows.sort(key=popularity, reverse=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    for genre in GENRES:
        picked = [r for r in rows if (names(r.get("genres", "")) or [""])[0] == genre][:MOVIES_PER_GUIDE]
        path = os.path.join(OUT_DIR, re.sub(r"\W+", "_", genre.lower()) + "_movies.pdf")
        write_pdf(path, f"MOVIE GUIDE: {genre} movies",
                  f"The {len(picked)} most popular movies whose first listed genre is {genre}.", picked)
        print(f"{os.path.basename(path):<26} {len(picked)} movies, {os.path.getsize(path) // 1024} KB")


if __name__ == "__main__":
    main()
