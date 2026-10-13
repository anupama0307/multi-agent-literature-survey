"""
Planning Agent Module
---------------------
Stage 1 in the Multi-Agent Literature Survey System.

Role & Objective:
- Takes a user-specified research topic as input.
- Formulates a structured research plan consisting of:
    1. Key research questions to guide the literature review.
    2. Academic search keywords and phrases.
    3. Categorization taxonomy / research themes.
    4. Search and evaluation strategy.
    5. Information extraction fields.
- Saves the resulting plan to `outputs/<topic>/research_plan.json`.
"""

import os
import sys
import json

from dotenv import load_dotenv

from gemini_client import (
    get_gemini_manager,
)


def get_run_dir():
    """
    Determines the output directory for storing run artifacts.
    Checks the RUN_DIR environment variable (default: 'outputs').
    """
    return os.getenv(
        "RUN_DIR",
        "outputs",
    )


def is_dry_run():
    """
    Checks whether the agent is executing in 'DRY_RUN' mode.
    Dry-run mode avoids making external LLM API calls and uses deterministic templates.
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
    Extracts the research topic from command-line arguments (sys.argv)
    or prompts the user for interactive terminal input if none provided.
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
    Strips markdown code fences (```json ... ```) from LLM output
    to ensure clean, parsable JSON text.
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


def create_dry_plan(topic):
    """
    Generates a deterministic fallback research plan for dry-run / testing mode
    without calling the Gemini/Groq LLM API.
    """
    return {
        "research_topic": topic,
        "research_questions": [
            f"What are the major research themes within {topic}?",
            f"What methods and approaches are used in {topic} research?",
            f"What datasets or data sources are used for {topic}?",
            f"What findings have been reported in {topic} research?",
            f"What limitations and research gaps remain in {topic}?",
        ],
        "search_keywords": [
            topic,
            f"{topic} review",
            f"{topic} survey",
            f"{topic} methods",
            f"{topic} applications",
            f"{topic} challenges",
            f"{topic} research gaps",
        ],
        "research_categories": [
            "Methods and approaches",
            "Applications",
            "Datasets and data sources",
            "Evaluation and findings",
            "Challenges and limitations",
            "Future research",
        ],
        "search_strategy": [
            "Search academic literature using the topic.",
            "Retrieve candidate papers.",
            "Evaluate candidate papers for relevance.",
            "Analyze methodologies and findings.",
            "Identify limitations and research gaps.",
        ],
        "expected_information": [
            "Research objective",
            "Methodology or approach",
            "Research task or application",
            "Dataset or data source",
            "Evaluation metrics",
            "Main findings",
            "Limitations",
        ],
    }


def create_plan(topic):
    """
    Generates a tailored research plan for the given topic.
    Calls the LLM (Gemini or Groq fallback) with structured prompt instructions,
    then parses and returns the JSON output.
    """
    if is_dry_run():
        return create_dry_plan(
            topic
        )

    load_dotenv()
    manager = get_gemini_manager()

    prompt = f"""
You are the Planning Agent in a
Multi-Agent Academic Literature Survey System.

CURRENT RESEARCH TOPIC:
{topic}

Create a research plan specifically for this topic.

Generate:

1. 4 to 6 research questions.
2. 7 to 15 search keywords.
3. 4 to 6 research categories.
4. A practical academic literature search strategy.
5. Important information to extract from papers.

IMPORTANT:

- Everything must relate to the supplied topic.
- Do not assume the topic concerns LLMs,
  software engineering, healthcare, climate,
  or any other specific domain.
- Do not introduce unrelated research areas.
- Do not invent papers or findings.

Return ONLY valid JSON.

Use:

{{
    "research_topic": "{topic}",
    "research_questions": [],
    "search_keywords": [],
    "research_categories": [],
    "search_strategy": [],
    "expected_information": []
}}
"""

    response = manager.generate_content(
        contents=prompt
    )

    return json.loads(
        clean_json(
            response.text
        )
    )


def main():
    """
    Main entry point for Planning Agent.
    Orchestrates topic retrieval, output directory creation, plan generation,
    and writing research_plan.json.
    """
    print("=" * 80)
    print("PLANNING AGENT")
    print("=" * 80)

    topic = get_topic()
    run_dir = get_run_dir()

    os.makedirs(
        run_dir,
        exist_ok=True,
    )

    print(
        f"\nMode: "
        f"{'DRY RUN' if is_dry_run() else 'GEMINI'}"
    )

    plan = create_plan(
        topic
    )

    output = os.path.join(
        run_dir,
        "research_plan.json",
    )

    with open(
        output,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            plan,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(
        f"\nSaved to:\n{output}"
    )


if __name__ == "__main__":
    main()
