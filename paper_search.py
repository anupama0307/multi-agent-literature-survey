import os
import re
import sys
import csv
import requests


OPENALEX_URL = (
    "https://api.openalex.org/works"
)

CANDIDATE_COUNT = 30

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

    return os.getenv(
        "RUN_DIR",
        "outputs",
    )


def get_topic():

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

    return normalize(
        text
    ).split()


def keywords(topic):

    return [
        word
        for word in tokenize(topic)
        if (
            word not in STOPWORDS
            and len(word) > 2
        )
    ]


def phrases(topic):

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

    params = {
        "search": topic,
        "per-page": CANDIDATE_COUNT,
        "sort": "relevance_score:desc",
    }

    response = requests.get(
        OPENALEX_URL,
        params=params,
        timeout=30,
    )

    response.raise_for_status()

    return response.json().get(
        "results",
        [],
    )


def extract(work):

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
