import os
import sys
import json
import time

import pandas as pd
import matplotlib.pyplot as plt

from gemini_client import (
    get_gemini_manager,
)


BATCH_SIZE = 5
REQUEST_DELAY = 5


def get_run_dir():

    return os.getenv(
        "RUN_DIR",
        "outputs",
    )


def is_dry_run():

    return os.getenv(
        "DRY_RUN",
        "0",
    ).lower() in {
        "1",
        "true",
        "yes",
    }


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


def clean_json(text):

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


def basic_analysis(df):

    years = pd.to_numeric(
        df["year"],
        errors="coerce",
    ).dropna()

    citations = pd.to_numeric(
        df["citation_count"],
        errors="coerce",
    ).fillna(0)

    return {
        "number_of_papers": int(
            len(df)
        ),
        "publication_year_range": {
            "earliest": (
                int(years.min())
                if len(years)
                else None
            ),
            "latest": (
                int(years.max())
                if len(years)
                else None
            ),
        },
        "total_citations": int(
            citations.sum()
        ),
        "average_citations": (
            float(citations.mean())
            if len(citations)
            else 0
        ),
        "maximum_citations": (
            int(citations.max())
            if len(citations)
            else 0
        ),
    }


def create_charts(
    df,
    directory,
):

    os.makedirs(
        directory,
        exist_ok=True,
    )

    years = pd.to_numeric(
        df["year"],
        errors="coerce",
    ).dropna()

    if len(years):

        counts = (
            years
            .value_counts()
            .sort_index()
        )

        plt.figure(
            figsize=(9, 5)
        )

        counts.plot(
            kind="bar"
        )

        plt.title(
            "Publication Year Distribution"
        )

        plt.xlabel(
            "Year"
        )

        plt.ylabel(
            "Number of Papers"
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                directory,
                "publication_year_distribution.png",
            ),
            bbox_inches="tight",
        )

        plt.close()

    citations = pd.to_numeric(
        df["citation_count"],
        errors="coerce",
    ).fillna(0)

    if len(citations):

        plt.figure(
            figsize=(10, 8)
        )

        plt.barh(
            df["title"].astype(str),
            citations,
        )

        plt.title(
            "Citation Comparison"
        )

        plt.xlabel(
            "Citation Count"
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                directory,
                "citation_comparison.png",
            ),
            bbox_inches="tight",
        )

        plt.close()


def dry_semantic(df):

    return {
        "paper_analysis": [
            {
                "paper_title": row[
                    "title"
                ],
                "methodology_or_approach": (
                    "Not analyzed in dry-run mode."
                ),
                "research_task_or_application": (
                    "Not analyzed in dry-run mode."
                ),
                "dataset_or_data_source": (
                    "Not analyzed in dry-run mode."
                ),
                "evaluation_metrics": (
                    "Not analyzed in dry-run mode."
                ),
                "main_findings": (
                    "Gemini semantic analysis "
                    "was skipped."
                ),
                "limitations": (
                    "Not analyzed in dry-run mode."
                ),
            }
            for _, row in df.iterrows()
        ],
        "cross_paper_comparison": {
            "common_approaches": [],
            "common_tasks_or_applications": [],
            "common_datasets_or_data_sources": [],
            "common_metrics": [],
            "major_methodological_differences": [],
            "overall_findings": [],
            "common_limitations": [],
        },
    }


# ================================================================
# STAGE A: PER-BATCH PAPER ANALYSIS
#
# Instead of sending every paper's full abstract in ONE prompt
# (which is what blew past Groq's 8,000 TPM limit), we send a
# handful of papers per request, the same way relevance_agent.py
# already batches its calls.
# ================================================================

def build_batch_prompt(
    topic,
    plan,
    batch,
):

    papers = []

    for _, row in batch:

        papers.append({
            "title": row["title"],
            "authors": row["authors"],
            "year": row["year"],
            "abstract": row["abstract"],
        })

    return f"""
You are the Literature Analysis Agent.

CURRENT RESEARCH TOPIC:
{topic}

RESEARCH PLAN (for context only):
{json.dumps(
    plan,
    indent=2,
    ensure_ascii=False,
)}

PAPERS TO ANALYZE IN THIS BATCH:
{json.dumps(
    papers,
    indent=2,
    ensure_ascii=False,
)}

For every paper in this batch identify:

1. Methodology/model/approach
2. Research task/application
3. Dataset/data source
4. Evaluation metrics
5. Main findings
6. Limitations

IMPORTANT:

- Stay strictly within the supplied topic.
- Do not invent information.
- If information is unavailable, say:
  "Not specified in the provided abstract."
- Do not introduce unrelated domains.
- Only analyze the papers listed above.

Return ONLY valid JSON, an array with one
object per paper, in the same order given:

[
  {{
    "paper_title": "...",
    "methodology_or_approach": "...",
    "research_task_or_application": "...",
    "dataset_or_data_source": "...",
    "evaluation_metrics": "...",
    "main_findings": "...",
    "limitations": "..."
  }}
]
"""


def run_batched_paper_analysis(
    manager,
    topic,
    plan,
    df,
):

    papers = list(
        df.iterrows()
    )

    batches = [
        papers[i:i + BATCH_SIZE]
        for i in range(
            0,
            len(papers),
            BATCH_SIZE,
        )
    ]

    paper_analysis = []

    for batch_number, batch in enumerate(
        batches,
        start=1,
    ):

        print(
            f"\nAnalysis batch "
            f"{batch_number}/"
            f"{len(batches)} "
            f"({len(batch)} papers)"
        )

        try:

            response = (
                manager.generate_content(
                    contents=build_batch_prompt(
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

            if not isinstance(
                batch_results,
                list,
            ):

                raise ValueError(
                    "Expected a JSON array "
                    "of per-paper analyses."
                )

            paper_analysis.extend(
                batch_results
            )

        except Exception as error:

            print(
                "\nAnalysis batch failed:"
            )

            print(
                str(error)
            )

            print(
                "Recording a placeholder "
                "for this batch and continuing."
            )

            for _, row in batch:

                paper_analysis.append({
                    "paper_title": row[
                        "title"
                    ],
                    "methodology_or_approach": (
                        "Analysis failed for this paper."
                    ),
                    "research_task_or_application": (
                        "Analysis failed for this paper."
                    ),
                    "dataset_or_data_source": (
                        "Analysis failed for this paper."
                    ),
                    "evaluation_metrics": (
                        "Analysis failed for this paper."
                    ),
                    "main_findings": (
                        "Analysis failed for this paper."
                    ),
                    "limitations": (
                        "Analysis failed for this paper."
                    ),
                })

        if batch_number < len(batches):

            time.sleep(
                REQUEST_DELAY
            )

    return paper_analysis


# ================================================================
# STAGE B: CROSS-PAPER COMPARISON
#
# This runs as its own, separate, much smaller request. It uses
# the already-extracted per-paper analyses (short structured
# fields) rather than the raw abstracts, so this prompt stays
# small no matter how many papers were analyzed above.
# ================================================================

def build_comparison_prompt(
    topic,
    plan,
    paper_analysis,
):

    return f"""
You are the Literature Analysis Agent.

CURRENT RESEARCH TOPIC:
{topic}

RESEARCH PLAN (for context only):
{json.dumps(
    plan,
    indent=2,
    ensure_ascii=False,
)}

PER-PAPER ANALYSIS RESULTS:
{json.dumps(
    paper_analysis,
    indent=2,
    ensure_ascii=False,
)}

Using ONLY the per-paper analysis results above,
produce a cross-paper comparison for the current topic.

IMPORTANT:

- Stay strictly within the supplied topic.
- Do not invent information not present above.
- Do not introduce unrelated domains.

Return ONLY valid JSON:

{{
  "common_approaches": [],
  "common_tasks_or_applications": [],
  "common_datasets_or_data_sources": [],
  "common_metrics": [],
  "major_methodological_differences": [],
  "overall_findings": [],
  "common_limitations": []
}}
"""


def run_cross_paper_comparison(
    manager,
    topic,
    plan,
    paper_analysis,
):

    print(
        "\nSending cross-paper comparison "
        "to Gemini..."
    )

    try:

        response = (
            manager.generate_content(
                contents=build_comparison_prompt(
                    topic,
                    plan,
                    paper_analysis,
                )
            )
        )

        return json.loads(
            clean_json(
                response.text
            )
        )

    except Exception as error:

        print(
            "\nCross-paper comparison failed:"
        )

        print(
            str(error)
        )

        print(
            "Recording an empty comparison "
            "and continuing."
        )

        return {
            "common_approaches": [],
            "common_tasks_or_applications": [],
            "common_datasets_or_data_sources": [],
            "common_metrics": [],
            "major_methodological_differences": [],
            "overall_findings": [],
            "common_limitations": [],
        }


def main():

    print("=" * 80)
    print("ANALYSIS AGENT")
    print("=" * 80)

    topic = get_topic()

    run_dir = get_run_dir()

    relevance_file = os.path.join(
        run_dir,
        "relevance_evaluated.csv",
    )

    plan_file = os.path.join(
        run_dir,
        "research_plan.json",
    )

    analysis_dir = os.path.join(
        run_dir,
        "analysis",
    )

    os.makedirs(
        analysis_dir,
        exist_ok=True,
    )

    df = pd.read_csv(
        relevance_file
    )

    df = df[
        df[
            "gemini_relevant"
        ]
        .astype(str)
        .str.lower()
        == "true"
    ].copy()

    if len(df) == 0:

        raise RuntimeError(
            "No relevant papers available."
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
        f"\nLoaded "
        f"{len(df)} relevant papers."
    )

    basic = basic_analysis(
        df
    )

    create_charts(
        df,
        analysis_dir,
    )

    if is_dry_run():

        print(
            "\nDRY RUN: "
            "Skipping Gemini semantic analysis."
        )

        semantic = dry_semantic(
            df
        )

    else:

        manager = (
            get_gemini_manager()
        )

        print(
            f"\nRunning semantic analysis in "
            f"batches of {BATCH_SIZE} papers..."
        )

        paper_analysis = (
            run_batched_paper_analysis(
                manager,
                topic,
                plan,
                df,
            )
        )

        comparison = (
            run_cross_paper_comparison(
                manager,
                topic,
                plan,
                paper_analysis,
            )
        )

        semantic = {
            "paper_analysis": paper_analysis,
            "cross_paper_comparison": comparison,
        }

    with open(
        os.path.join(
            analysis_dir,
            "basic_analysis.json",
        ),
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            basic,
            file,
            indent=4,
        )

    with open(
        os.path.join(
            analysis_dir,
            "semantic_analysis.json",
        ),
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            semantic,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(
        f"\nAnalysis saved to:\n"
        f"{analysis_dir}"
    )


if __name__ == "__main__":
    main()
