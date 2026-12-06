"""
samples.py - example inputs for every task type. The code samples work on data/Movie_recommendation.csv.

SAMPLES[task] = {"text": the prompt or the code, "error": an error message (Debug only)}
The "Load example" button of the Streamlit app and Tasks 2, 3 and 5 use them.
"""

PRIME_PROMPT = "Write a Python function to check prime numbers"      # the first prompt named in Task 2
EXPLAIN_REQUEST = "Explain this code"                                # the second prompt named in Task 2

EXPLAIN_CODE = '''import pandas as pd

movies = pd.read_csv("data/Movie_recommendation.csv")
popular = movies[movies["vote_count"] >= 1000]
top5 = popular.sort_values("vote_average", ascending=False).head(5)
for _, row in top5.iterrows():
    print(row["title"], row["vote_average"])
'''

# The column is called "vote_average" - "vote_avg" does not exist, so pandas raises a KeyError.
BUGGY_CODE = '''import pandas as pd

movies = pd.read_csv("data/Movie_recommendation.csv")
popular = movies[movies["vote_count"] >= 1000]
top5 = popular.sort_values("vote_avg", ascending=False).head(5)
for _, row in top5.iterrows():
    print(row["title"], row["vote_avg"])
'''
BUGGY_ERROR = '''Traceback (most recent call last):
  File "top_movies.py", line 5, in <module>
    top5 = popular.sort_values("vote_avg", ascending=False).head(5)
KeyError: 'vote_avg'
'''

# A second bug, pure Python: an empty list divides by zero.
BUGGY_AVERAGE = '''def average(numbers):
    total = 0
    for n in numbers:
        total += n
    return total / len(numbers)

print(average([4, 8, 15]))
print(average([]))
'''
BUGGY_AVERAGE_ERROR = '''Traceback (most recent call last):
  File "average.py", line 7, in <module>
    print(average([]))
  File "average.py", line 5, in average
    return total / len(numbers)
ZeroDivisionError: division by zero
'''

# Correct but slow: two nested loops compare every title with every other title (about 23 million comparisons).
SLOW_CODE = '''import pandas as pd

movies = pd.read_csv("data/Movie_recommendation.csv")
titles = []
for index, row in movies.iterrows():
    titles.append(row["title"])

duplicates = []
for i in range(len(titles)):
    for j in range(len(titles)):
        if i != j and titles[i] == titles[j] and titles[i] not in duplicates:
            duplicates.append(titles[i])
print(duplicates)
'''

SAMPLES = {
    "Generate Code": {"text": PRIME_PROMPT, "error": ""},
    "Explain Code": {"text": EXPLAIN_CODE, "error": ""},
    "Debug Code": {"text": BUGGY_CODE, "error": BUGGY_ERROR},
    "Optimize Code": {"text": SLOW_CODE, "error": ""},
}
