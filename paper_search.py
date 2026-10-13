"""
Literature Retrieval Agent (OpenAlex Paper Search)
--------------------------------------------------
Stage 2 in the Multi-Agent Literature Survey System.

Role & Objective:
- Queries the OpenAlex academic API (works endpoint) for candidate research papers.
- Implements exponential backoff retry logic and handles rate limits (HTTP 429).
- Reconstructs full paper abstracts from OpenAlex's inverted index format.
- Computes baseline relevance scores using n-gram phrase and keyword matching.
- Extracts citation count, publication year, authors, DOI, and landing page URLs.
- Saves candidate papers to `outputs/<topic>/candidate_papers.csv`.
"""

import os
import re
import sys
import csv
import time

import requests
from dotenv import load_dotenv

load_dotenv()


OPENALEX_URL = (
    "https://api.openalex.org/works"
)

CANDIDATE_COUNT = 30

# ── Retry configuration ────────────────────────────────────────────────────
MAX_RETRIES = 3          # maximum number of attempts
BACKOFF_BASE = 2         # seconds: attempt 1 → 2s, 2 → 4s, 3 → 8s
MAX_RETRY_AFTER = 30     # cap Retry-After header at 30 s to avoid hanging

# HTTP status codes that are transient and worth retrying
RETRYABLE_CODES = {429, 500, 502, 503, 504}

# Polite pool: OpenAlex serves requests faster when a contact email is provided
# Set CONTACT_EMAIL=your@email in .env to opt in (never logged to terminal)
_CONTACT = os.getenv("CONTACT_EMAIL", "").strip()

_USER_AGENT = "MultiAgentLiteratureSurvey/1.0"
_BASE_PARAMS_EXTRA = (
    {"mailto": _CONTACT} if _CONTACT else {}
)

STOPWORDS = {
    "a", "an", "the", "and", "or",
    "but", "for", "to", "of",
    "in", "on", "with", "by",
    "from", "at", "as", "is",
    "are", "was", "were", "be",
    "this", "that", "these",
    "those", "using", "use",
    "used", "via", "into",
    "through", "about",
    "their", "its", "it",
}


def get_run_dir():
    """
    Returns the designated output folder for this run from RUN_DIR (default: 'outputs').
    """
    return os.getenv(
        "RUN_DIR",
        "outputs",
    )


def get_topic():
    """
    Retrieves the research topic from command-line arguments or prompts user input.
    """
    if len(sys.argv) > 1:
        topic = " ".join(
            sys.argv[1:]
        ).strip()
    else:
        topic = input(
            "Research topic: "
        ).strip()

    if not topic:
        raise ValueError(
            "Research topic cannot be empty."
        )

    return topic


def normalize(text):
    """
    Normalizes text by lowercasing, removing special characters, and collapsing whitespace.
    """
    text = str(
        text or ""
    ).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def tokenize(text):
    """
    Splits normalized text into a list of whitespace-separated word tokens.
    """
    return normalize(
        text
    ).split()


def keywords(topic):
    """
    Extracts significant single-word keywords from topic, filtering out stopwords.
    """
    return [
        word
        for word in tokenize(topic)
        if (
            word not in STOPWORDS
            and len(word) > 2
        )
    ]


def phrases(topic):
    """
    Extracts bi-gram and tri-gram key phrases from the topic string for phrase matching.
    """
    words = tokenize(topic)
    result = []

    for size in [2, 3]:
        for i in range(
            len(words) - size + 1
        ):
            phrase = words[
                i:i + size
            ]
            if all(
                word not in STOPWORDS
                for word in phrase
            ):
                result.append(
                    " ".join(phrase)
                )

    return list(
        dict.fromkeys(result)
    )


def reconstruct_abstract(index):
    """
    Reconstructs full human-readable abstract text from OpenAlex's
    inverted index dictionary: {word: [position_indices]}.
    """
    if not index:
        return ""

    words = []
    for word, positions in (
        index.items()
    ):
        for position in positions:
            words.append(
                (
                    position,
                    word,
                )
            )

    words.sort(
        key=lambda item: item[0]
    )

    return " ".join(
        word
        for _, word in words
    )


def relevance_score(
    topic,
    title,
    abstract,
):
    """
    Calculates a heuristic baseline relevance score (0-100+) between paper and topic.
    Awards points for:
    - Full topic match in title (+20)
    - Key phrase match in title (+8) or abstract (+3)
    - Keyword match in title (+4) or abstract (+1)
    """
    title_text = normalize(
        title
    )
    abstract_text = normalize(
        abstract
    )
    score = 0
    topic_text = normalize(
        topic
    )

    if (
        topic_text
        and topic_text in title_text
    ):
        score += 20

    for phrase in phrases(topic):
        if phrase in title_text:
            score += 8
        if phrase in abstract_text:
            score += 3

    title_tokens = set(
        tokenize(title)
    )
    abstract_tokens = set(
        tokenize(abstract)
    )

    for word in keywords(topic):
        if word in title_tokens:
            score += 4
        if word in abstract_tokens:
            score += 1

    return score


def search(topic):
    """
    Queries the OpenAlex API for candidate papers matching the topic.
    Includes exponential backoff retry mechanism to gracefully handle rate limits (HTTP 429).
    Returns a list of raw work objects from the API.
    """
    params = {
        "search": topic,
        "per-page": CANDIDATE_COUNT,
        "sort": "relevance_score:desc",
        **_BASE_PARAMS_EXTRA,
    }

    headers = {
        "User-Agent": _USER_AGENT,
    }

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        print(
            f"OpenAlex request attempt "
            f"{attempt}/{MAX_RETRIES}"
        )

        try:
            response = requests.get(
                OPENALEX_URL,
                params=params,
                headers=headers,
                timeout=30,
            )

            if response.status_code not in RETRYABLE_CODES:
                # Non-retryable error (e.g. 400, 404) → fail immediately
                response.raise_for_status()

            if response.ok:
                return response.json().get(
                    "results",
                    [],
                )

            # ── Retryable status code ──────────────────────────────────────
            status = response.status_code

            # Honour Retry-After header if present and within our cap
            retry_after_raw = response.headers.get(
                "Retry-After", ""
            )

            if retry_after_raw.isdigit():
                delay = min(
                    int(retry_after_raw),
                    MAX_RETRY_AFTER,
                )
            else:
                delay = BACKOFF_BASE ** attempt

            label = (
                "rate limited (HTTP 429)"
                if status == 429
                else f"transient error (HTTP {status})"
            )

            last_error = (
                f"OpenAlex {label} on attempt {attempt}."
            )

            if attempt < MAX_RETRIES:
                print(
                    f"OpenAlex {label}. "
                    f"Retrying in {delay} seconds..."
                )
                time.sleep(delay)
            else:
                print(
                    f"OpenAlex {label}. "
                    f"No more retries."
                )

        except requests.exceptions.RequestException as exc:
            last_error = str(exc)
            if attempt < MAX_RETRIES:
                delay = BACKOFF_BASE ** attempt
                print(
                    f"OpenAlex request failed: {exc}. "
                    f"Retrying in {delay} seconds..."
                )
                time.sleep(delay)
            else:
                print(
                    f"OpenAlex request failed: {exc}. "
                    f"No more retries."
                )

    raise RuntimeError(
        f"OpenAlex rate limit or network error after "
        f"{MAX_RETRIES} retries. "
        f"Please wait a moment and try again.\n"
        f"Last error: {last_error}"
    )


def extract(work):
    """
    Transforms a raw OpenAlex work dictionary into a clean, standardized paper dictionary.
    Extracts title, authors list, year, abstract, citation_count, DOI, and landing URL.
    """
    authors = []
    for authorship in (
        work.get("authorships")
        or []
    ):
        author = (
            authorship.get(
                "author"
            )
            or {}
        )
        name = author.get(
            "display_name"
        )
        if name:
            authors.append(name)

    abstract = reconstruct_abstract(
        work.get(
            "abstract_inverted_index"
        )
    )

    location = (
        work.get(
            "primary_location"
        )
        or {}
    )

    url = (
        location.get(
            "landing_page_url"
        )
        or work.get("doi")
        or work.get("id")
        or "Unavailable"
    )

    return {
        "title": (
            work.get("title")
            or "Unavailable"
        ),
        "authors": (
            ", ".join(authors)
            or "Unavailable"
        ),
        "year": (
            work.get(
                "publication_year"
            )
            or "Unavailable"
        ),
        "abstract": (
            abstract
            or "Abstract not available."
        ),
        "citation_count": (
            work.get(
                "cited_by_count",
                0,
            )
            or 0
        ),
        "doi": (
            work.get("doi")
            or "Unavailable"
        ),
        "url": url,
    }


def main():
    """
    Main function for the Literature Retrieval Agent.
    Fetches papers from OpenAlex, computes baseline scores, sorts by relevance,
    and writes candidate_papers.csv into the output directory.
    """
    print("=" * 80)
    print("OPENALEX LITERATURE RETRIEVAL")
    print("=" * 80)

    topic = get_topic()
    run_dir = get_run_dir()

    os.makedirs(
        run_dir,
        exist_ok=True,
    )

    print(
        f"\nSearching OpenAlex for:\n{topic}"
    )

    works = search(
        topic
    )

    if not works:
        raise RuntimeError(
            "OpenAlex returned no papers."
        )

    papers = []
    for work in works:
        paper = extract(
            work
        )
        paper[
            "baseline_score"
        ] = relevance_score(
            topic,
            paper["title"],
            paper["abstract"],
        )
        papers.append(
            paper
        )

    papers.sort(
        key=lambda paper:
        paper["baseline_score"],
        reverse=True,
    )

    output = os.path.join(
        run_dir,
        "candidate_papers.csv",
    )

    fields = [
        "title",
        "authors",
        "year",
        "abstract",
        "citation_count",
        "doi",
        "url",
        "baseline_score",
    ]

    with open(
        output,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )
        writer.writeheader()
        writer.writerows(
            papers
        )

    print(
        f"\nRetrieved "
        f"{len(papers)} candidate papers."
    )
    print(
        f"Saved to:\n{output}"
    )


if __name__ == "__main__":
    main()
