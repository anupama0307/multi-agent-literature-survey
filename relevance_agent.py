"""
Relevance Filtering Agent
-------------------------
Stage 4 in the Multi-Agent Literature Survey System.

Role & Objective:
- Takes candidate papers from candidate_papers.csv and the research plan.
- Groups papers into batches of size BATCH_SIZE (6) to optimize LLM context and rate limits.
- Instructs the LLM (Gemini with Groq fallback) to assess relevance, assign confidence,
  and state concrete evidence-backed reasons.
- Supports a fast fallback dry-run heuristic mode.
- Writes evaluated papers and relevance verdicts to `outputs/<topic>/relevance_evaluated.csv`.
"""

import os
import sys
import json
import time

import pandas as pd

from gemini_client import (
    get_gemini_manager,
)


BATCH_SIZE = 6
REQUEST_DELAY = 5


def get_run_dir():
    """
    Returns output directory path from environment variable RUN_DIR (default: 'outputs').
    """
    return os.getenv(
        "RUN_DIR",
        "outputs",
    )


def is_dry_run():
    """
    Determines if execution is running in dry-run mode (DRY_RUN=1).
    Dry-run skips calling the LLM and applies keyword matching.
    """
    return os.getenv(
        "DRY_RUN",
        "0",
    ).lower() in {
        "1",
        "true",
        "yes",
    }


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


def clean_json(text):
    """
    Cleans raw LLM markdown formatting to produce valid parsable JSON string.
    """
    text = text.strip()
    text = text.replace(
        "```json",
        "",
    )
    text = text.replace(
        "```",
        "",
    )
    return text.strip()


def build_prompt(
    topic,
    plan,
    papers,
):
    """
    Constructs the prompt for a batch of candidate papers.
    Embeds the research questions, categories, and paper metadata (title, authors, year, abstract),
    instructing the LLM to output a JSON array of evaluations.
    """
    text = ""
    for paper_id, paper in papers:
        text += f"""
PAPER ID: {paper_id}

TITLE:
{paper.get("title", "")}

AUTHORS:
{paper.get("authors", "")}

YEAR:
{paper.get("year", "")}

ABSTRACT:
{paper.get("abstract", "")}
----------------------------------------
"""

    return f"""
You are the Relevance Agent in a
Multi-Agent Academic Literature Survey System.

CURRENT RESEARCH TOPIC:
{topic}

RESEARCH QUESTIONS:
{json.dumps(plan.get("research_questions", []), indent=2)}

RESEARCH CATEGORIES:
{json.dumps(plan.get("research_categories", []), indent=2)}

PAPERS TO EVALUATE:
{text}

CRITERIA:

A paper is relevant when its purpose, methodology,
application, findings, or discussion materially
relates to the topic.

Do not mark a paper relevant merely because one
keyword appears.

Use title and abstract as primary evidence.

Return ONLY valid JSON:

[
  {{
    "paper_id": 1,
    "relevant": true,
    "confidence": 0.95,
    "reason": "Evidence-based explanation."
  }}
]

Include every paper ID exactly once.
"""


def dry_result(
    topic,
    row,
):
    """
    Evaluates paper relevance in dry-run mode using deterministic keyword heuristics.
    """
    title = str(
        row.get(
            "title",
            "",
        )
    ).lower()

    abstract = str(
        row.get(
            "abstract",
            "",
        )
    ).lower()

    words = [
        word
        for word in topic.lower().split()
        if len(word) > 2
    ]

    matches = 0
    for word in words:
        if word in title:
            matches += 3
        elif word in abstract:
            matches += 1

    return {
        "relevant": (
            matches >= 2
        ),
        "confidence": 0.50,
        "reason": (
            "Dry-run keyword screening. "
            "Not semantic Gemini evaluation."
        ),
    }


def main():
    """
    Main workflow for the Relevance Filtering Agent:
    1. Loads candidate_papers.csv and research_plan.json.
    2. Batches papers and calls Gemini/Groq (or dry_result in dry-run mode).
    3. Handles potential batch errors and preserves existing metadata.
    4. Writes results to relevance_evaluated.csv.
    """
    print("=" * 80)
    print("RELEVANCE AGENT")
    print("=" * 80)

    topic = get_topic()
    run_dir = get_run_dir()

    input_file = os.path.join(
        run_dir,
        "candidate_papers.csv",
    )
    plan_file = os.path.join(
        run_dir,
        "research_plan.json",
    )
    output_file = os.path.join(
        run_dir,
        "relevance_evaluated.csv",
    )

    df = pd.read_csv(
        input_file
    )

    with open(
        plan_file,
        "r",
        encoding="utf-8",
    ) as file:
        plan = json.load(
            file
        )

    print(
        f"\nLoaded {len(df)} papers."
    )

    rows = []

    if is_dry_run():
        print(
            "\nDRY RUN: "
            "Gemini will NOT be called."
        )

        for _, row in df.iterrows():
            result = dry_result(
                topic,
                row,
            )
            rows.append({
                **row.to_dict(),
                "gemini_status": "dry_run",
                "gemini_relevant": str(
                    result["relevant"]
                ).lower(),
                "gemini_confidence": (
                    result["confidence"]
                ),
                "gemini_reason": (
                    result["reason"]
                ),
            })

    else:
        manager = (
            get_gemini_manager()
        )

        papers = [
            (
                index + 1,
                row.to_dict(),
            )
            for index, row
            in df.iterrows()
        ]

        batches = [
            papers[i:i + BATCH_SIZE]
            for i in range(
                0,
                len(papers),
                BATCH_SIZE,
            )
        ]

        results = {}

        for batch_number, batch in enumerate(
            batches,
            start=1,
        ):
            print(
                f"\nBatch "
                f"{batch_number}/"
                f"{len(batches)}"
            )

            try:
                response = (
                    manager.generate_content(
                        contents=build_prompt(
                            topic,
                            plan,
                            batch,
                        )
                    )
                )

                batch_results = json.loads(
                    clean_json(
                        response.text
                    )
                )

                for result in batch_results:
                    paper_id = result.get(
                        "paper_id"
                    )
                    if paper_id is not None:
                        results[
                            int(paper_id)
                        ] = result

            except Exception as error:
                print(
                    "\nBatch failed:"
                )
                print(
                    str(error)
                )
                print(
                    "The pipeline will preserve "
                    "failed evaluations."
                )

            if batch_number < len(batches):
                time.sleep(
                    REQUEST_DELAY
                )

        for index, row in df.iterrows():
            paper_id = index + 1
            result = results.get(
                paper_id
            )

            if result is None:
                rows.append({
                    **row.to_dict(),
                    "gemini_status": "failed",
                    "gemini_relevant": "",
                    "gemini_confidence": "",
                    "gemini_reason": (
                        "Gemini evaluation failed."
                    ),
                })
            else:
                rows.append({
                    **row.to_dict(),
                    "gemini_status": "evaluated",
                    "gemini_relevant": str(
                        bool(
                            result.get(
                                "relevant",
                                False,
                            )
                        )
                    ).lower(),
                    "gemini_confidence": (
                        result.get(
                            "confidence",
                            "",
                        )
                    ),
                    "gemini_reason": (
                        result.get(
                            "reason",
                            "",
                        )
                    ),
                })

    result_df = pd.DataFrame(
        rows
    )

    result_df.to_csv(
        output_file,
        index=False,
    )

    evaluated = sum(
        row["gemini_status"]
        in {
            "evaluated",
            "dry_run",
        }
        for row in rows
    )

    relevant = sum(
        row["gemini_relevant"]
        == "true"
        for row in rows
    )

    print(
        "\n" + "=" * 80
    )
    print(
        "RELEVANCE COMPLETE"
    )
    print(
        "=" * 80
    )
    print(
        f"Evaluated: "
        f"{evaluated}/{len(df)}"
    )
    print(
        f"Relevant: {relevant}"
    )
    print(
        f"\nSaved to:\n{output_file}"
    )


if __name__ == "__main__":
    main()
