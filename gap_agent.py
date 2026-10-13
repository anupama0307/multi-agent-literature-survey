"""
Research Gap Identification Agent
---------------------------------
Stage 6 in the Multi-Agent Literature Survey System.

Role & Objective:
- Analyzes relevant papers, research plan, and semantic analysis extractions.
- Identifies critical research gaps, under-studied areas, methodological limitations,
  and open questions in the literature.
- Employs a tournament-style pairwise reduce algorithm:
    * Batches papers in groups of BATCH_SIZE (5).
    * Evaluates each batch to discover preliminary gap signals.
    * Progressively merges pairs of batch findings to stay comfortably below LLM token/rate limits.
    * Synthesizes a unified, evidence-based research gap report with confidence ratings.
- Saves findings to `outputs/<topic>/gaps/research_gaps.json`.
"""

import os
import sys
import json
import re
import time
import pandas as pd

from gemini_client import get_gemini_manager


BATCH_SIZE = 5
REQUEST_DELAY = 5


def get_topic():
    """
    Retrieves the research topic string from command-line arguments (sys.argv)
    or prompts interactive user input from the console.
    """
    if len(sys.argv) > 1:
        return " ".join(sys.argv[1:]).strip()

    topic = input(
        "Enter research topic: "
    ).strip()

    if not topic:
        raise ValueError(
            "Research topic cannot be empty."
        )

    return topic


def get_run_dir():
    """
    Determines the output directory path for saving research gaps.
    Defaults to RUN_DIR or generates a sanitized name under outputs/.
    """
    run_dir = os.environ.get(
        "RUN_DIR",
        "",
    ).strip()

    if not run_dir:
        topic = get_topic()

        safe_topic = re.sub(
            r"[^a-zA-Z0-9]+",
            "_",
            topic.lower(),
        ).strip("_")

        run_dir = os.path.join(
            "outputs",
            safe_topic,
        )

    return run_dir


def is_dry_run():
    """
    Checks if execution is set to dry-run mode (DRY_RUN=1).
    Dry-run mode skips external LLM calls and returns placeholder gap findings.
    """
    return (
        os.environ.get(
            "DRY_RUN",
            "0",
        ).strip()
        == "1"
    )


def clean_json(text):
    """
    Strips markdown code fences (```json ... ```) from LLM output for JSON decoding.
    """
    text = text.strip()

    if text.startswith("```"):
        text = re.sub(
            r"^```(?:json)?\s*",
            "",
            text,
            flags=re.IGNORECASE,
        )

        text = re.sub(
            r"\s*```$",
            "",
            text,
        )

    return text.strip()


def dry_gaps(
    topic,
    df,
):
    """
    Generates a deterministic fallback gap analysis structure in dry-run mode.
    """
    return {
        "research_topic": topic,

        "research_gaps": [
            {
                "gap_title": "Dry-run gap identification",
                "description": (
                    "Dry-run mode does not make "
                    "substantive claims about research gaps."
                ),
                "supporting_papers": [],
                "why_it_matters": (
                    "Substantive gap analysis requires "
                    "language-model analysis."
                ),
                "future_research_direction": (
                    f"Conduct further research on {topic}."
                ),
                "confidence": 0.0,
            }
        ],

        "common_limitations": [],

        "well_studied_areas": [],

        "under_studied_areas": [],

        "methodological_differences_or_tensions": [],

        "future_research_directions": [
            f"Conduct further research on {topic}."
        ],

        "overall_gap_summary": (
            "Dry-run mode does not make substantive "
            "claims about research gaps."
        ),
    }


def build_batch_prompt(
    topic,
    plan,
    papers,
    semantic_batch,
):
    """
    Builds LLM prompt for uncovering preliminary research gaps in a single batch of papers.
    Combines the paper abstracts and semantic analysis notes for contextual grounding.
    """
    return f"""
You are the Research Gap Identification Agent.

CURRENT RESEARCH TOPIC:
{topic}

RESEARCH PLAN:
{json.dumps(plan, indent=2)}

You are analyzing ONE BATCH of relevant papers.

RELEVANT PAPERS IN THIS BATCH:
{json.dumps(papers, indent=2)}

SEMANTIC ANALYSIS FOR THIS BATCH:
{json.dumps(semantic_batch, indent=2)}

Identify evidence-based research-gap signals
from ONLY this batch.

Focus on:

1. Common limitations
2. Under-studied areas
3. Methodological differences or tensions
4. Missing populations, settings, datasets, methods,
   evaluation approaches, or research questions
5. Future research directions
6. Papers that support each identified gap

Do not introduce unrelated areas.

Do not invent findings.

Do not make claims that are not supported by
the supplied papers or semantic analysis.

Use cautious academic language.

Keep the response concise.

Return ONLY valid JSON in this structure:

{{
  "batch_gap_findings": [
    {{
      "gap_title": "...",
      "description": "...",
      "supporting_papers": [],
      "why_it_matters": "...",
      "future_research_direction": "...",
      "confidence": 0.0
    }}
  ],
  "common_limitations": [],
  "under_studied_areas": [],
  "methodological_differences_or_tensions": [],
  "future_research_directions": []
}}
"""


def run_gap_batch(
    manager,
    topic,
    plan,
    papers,
    semantic_batch,
    batch_number,
    total_batches,
):
    """
    Sends a batch of papers to Gemini/Groq to extract batch-level research gaps.
    Catches errors and returns empty structures gracefully on transient failures.
    """
    print(
        f"\nGap batch "
        f"{batch_number}/{total_batches} "
        f"({len(papers)} papers)"
    )

    prompt = build_batch_prompt(
        topic=topic,
        plan=plan,
        papers=papers,
        semantic_batch=semantic_batch,
    )

    try:
        response = manager.generate_content(
            contents=prompt
        )

        text = clean_json(
            response.text
        )

        return json.loads(text)

    except Exception as exc:
        print(
            f"WARNING: Gap batch "
            f"{batch_number} failed: {exc}"
        )

        return {
            "batch_gap_findings": [],
            "common_limitations": [],
            "under_studied_areas": [],
            "methodological_differences_or_tensions": [],
            "future_research_directions": [],
        }


EMPTY_MERGED_RESULT = {
    "batch_gap_findings": [],
    "common_limitations": [],
    "under_studied_areas": [],
    "methodological_differences_or_tensions": [],
    "future_research_directions": [],
}


def build_pairwise_merge_prompt(
    topic,
    result_a,
    result_b,
):
    """
    Constructs an LLM prompt to merge two batch findings into a single deduplicated set.
    Allows progressive tournament-style aggregation without ballooning context tokens.
    """
    return f"""
You are merging two sets of preliminary
research-gap findings for the same topic
into one combined set.

CURRENT RESEARCH TOPIC:
{topic}

FINDINGS SET A:
{json.dumps(result_a, indent=2)}

FINDINGS SET B:
{json.dumps(result_b, indent=2)}

Merge these into one combined set. Merge
overlapping or duplicate gaps into a single
entry, keep distinct gaps separate, and
combine the supporting_papers lists for
merged gaps.

Important rules:

- Stay specifically focused on the current topic.
- Do not introduce unrelated research areas.
- Do not invent findings not present in either set.
- Preserve supporting paper titles when available.
- Use cautious academic language.
- Keep the response concise.

Return ONLY valid JSON in this exact structure:

{{
  "batch_gap_findings": [
    {{
      "gap_title": "...",
      "description": "...",
      "supporting_papers": [],
      "why_it_matters": "...",
      "future_research_direction": "...",
      "confidence": 0.0
    }}
  ],
  "common_limitations": [],
  "under_studied_areas": [],
  "methodological_differences_or_tensions": [],
  "future_research_directions": []
}}
"""


def merge_two_results(
    manager,
    topic,
    result_a,
    result_b,
):
    """
    Calls the LLM to synthesize two batch gap findings into one combined set.
    Falls back to simple list concatenation if LLM request fails.
    """
    try:
        response = manager.generate_content(
            contents=build_pairwise_merge_prompt(
                topic=topic,
                result_a=result_a,
                result_b=result_b,
            )
        )

        text = clean_json(
            response.text
        )

        return json.loads(text)

    except Exception as exc:
        print(
            f"WARNING: pairwise merge "
            f"failed, falling back to a "
            f"non-LLM concatenation: {exc}"
        )

        merged = {
            key: (result_a.get(key, []) or [])
            + (result_b.get(key, []) or [])
            for key in EMPTY_MERGED_RESULT
        }

        return merged


def reduce_batch_results(
    manager,
    topic,
    batch_results,
):
    """
    Tournament-style pairwise reduction of all batch results down to a single merged result.
    Merges pairs sequentially (round by round) to keep prompt size small and avoid rate limits.
    """
    results = list(
        batch_results
    )

    round_number = 1

    while len(results) > 1:
        print(
            f"\nMerging batch results "
            f"(round {round_number}, "
            f"{len(results)} sets)..."
        )

        next_round = []

        for i in range(
            0,
            len(results),
            2,
        ):
            if i + 1 < len(results):
                merged = merge_two_results(
                    manager=manager,
                    topic=topic,
                    result_a=results[i],
                    result_b=results[i + 1],
                )
                next_round.append(
                    merged
                )
                time.sleep(
                    REQUEST_DELAY
                )
            else:
                next_round.append(
                    results[i]
                )

        results = next_round
        round_number += 1

    return results[0]


def build_final_format_prompt(
    topic,
    plan,
    merged_result,
):
    """
    Constructs prompt for formatting the single merged gap findings into the final JSON report.
    """
    return f"""
You are the final Research Gap Synthesis Agent.

CURRENT RESEARCH TOPIC:
{topic}

RESEARCH PLAN:
{json.dumps(plan, indent=2)}

MERGED GAP FINDINGS:
{json.dumps(merged_result, indent=2)}

Turn these merged findings into the final
evidence-based research-gap report for this topic.

Important rules:

- Stay specifically focused on the current topic.
- Do not introduce unrelated research areas.
- Do not invent findings not present above.
- Preserve supporting paper titles when available.
- Use cautious academic language.
- Do not treat a gap as established if the evidence
  is weak or only suggested.
- Keep the number of major research gaps reasonably
  small and focused.
- Identify well-studied areas as well as gaps, based
  on what is well covered across the merged findings.

Return ONLY valid JSON:

{{
  "research_topic": "{topic}",

  "research_gaps": [
    {{
      "gap_title": "...",
      "description": "...",
      "supporting_papers": [],
      "why_it_matters": "...",
      "future_research_direction": "...",
      "confidence": 0.85
    }}
  ],

  "common_limitations": [],

  "well_studied_areas": [],

  "under_studied_areas": [],

  "methodological_differences_or_tensions": [],

  "future_research_directions": [],

  "overall_gap_summary": "..."
}}
"""


def run_final_synthesis(
    manager,
    topic,
    plan,
    batch_results,
):
    """
    Executes reduction and final synthesis:
    1. Reduces batch results via tournament reduction.
    2. Runs the final formatting prompt on the consolidated findings.
    3. Returns parsed JSON report with fallback parsing if needed.
    """
    merged_result = reduce_batch_results(
        manager=manager,
        topic=topic,
        batch_results=batch_results,
    )

    print(
        "\nFinal formatting pass "
        "on merged gap findings..."
    )

    try:
        response = manager.generate_content(
            contents=build_final_format_prompt(
                topic=topic,
                plan=plan,
                merged_result=merged_result,
            )
        )

        text = clean_json(
            response.text
        )

        return json.loads(text)
    except Exception as exc:
        print(
            f"\nWARNING: Final gap formatting JSON parse failed: {exc}"
        )
        print(
            "Falling back to structuring merged findings directly."
        )
        return {
            "research_topic": topic,
            "research_gaps": merged_result.get(
                "batch_gap_findings", []
            ),
            "common_limitations": merged_result.get(
                "common_limitations", []
            ),
            "well_studied_areas": merged_result.get(
                "well_studied_areas", []
            ),
            "under_studied_areas": merged_result.get(
                "under_studied_areas", []
            ),
            "methodological_differences_or_tensions": merged_result.get(
                "methodological_differences_or_tensions", []
            ),
            "future_research_directions": merged_result.get(
                "future_research_directions", []
            ),
            "overall_gap_summary": (
                f"Identified {len(merged_result.get('batch_gap_findings', []))} "
                f"key research gaps and limitations across the analyzed literature for {topic}."
            ),
        }


def get_semantic_entries(
    semantic,
):
    """
    Extracts paper-level semantic analysis array from various potential JSON schema keys.
    """
    if isinstance(
        semantic,
        list,
    ):
        return semantic

    if isinstance(
        semantic,
        dict,
    ):
        for key in [
            "paper_analysis",
            "papers",
            "analyses",
            "results",
        ]:
            value = semantic.get(key)
            if isinstance(
                value,
                list,
            ):
                return value

    return []


def match_semantic_to_papers(
    papers,
    semantic_entries,
):
    """
    Associates semantic analysis records with their corresponding paper row via title matching.
    """
    if not semantic_entries:
        return [
            {}
            for _ in papers
        ]

    normalized_semantic = []

    for entry in semantic_entries:
        if not isinstance(
            entry,
            dict,
        ):
            continue

        title = str(
            entry.get(
                "title",
                entry.get(
                    "paper_title",
                    "",
                ),
            )
        ).strip().lower()

        normalized_semantic.append(
            (
                title,
                entry,
            )
        )

    matched = []

    for paper in papers:
        paper_title = str(
            paper.get(
                "title",
                "",
            )
        ).strip().lower()

        found = None

        if paper_title:
            for semantic_title, entry in normalized_semantic:
                if (
                    semantic_title
                    and (
                        semantic_title
                        == paper_title
                        or semantic_title in paper_title
                        or paper_title in semantic_title
                    )
                ):
                    found = entry
                    break

        if found is None:
            found = {}

        matched.append(found)

    return matched


def main():
    """
    Main workflow for Research Gap Agent:
    1. Loads relevance-evaluated papers, research plan, and semantic analysis.
    2. Runs batched gap extractions followed by tournament pairwise merging.
    3. Synthesizes final consolidated gap report and saves to research_gaps.json.
    """
    print("=" * 80)
    print("RESEARCH GAP AGENT")
    print("=" * 80)

    topic = get_topic()
    run_dir = get_run_dir()

    plan_file = os.path.join(
        run_dir,
        "research_plan.json",
    )
    semantic_file = os.path.join(
        run_dir,
        "analysis",
        "semantic_analysis.json",
    )
    papers_file = os.path.join(
        run_dir,
        "relevance_evaluated.csv",
    )
    output_dir = os.path.join(
        run_dir,
        "gaps",
    )
    output_file = os.path.join(
        output_dir,
        "research_gaps.json",
    )

    with open(
        plan_file,
        "r",
        encoding="utf-8",
    ) as file:
        plan = json.load(file)

    with open(
        semantic_file,
        "r",
        encoding="utf-8",
    ) as file:
        semantic = json.load(file)

    df = pd.read_csv(
        papers_file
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
            "No relevant papers."
        )

    if is_dry_run():
        print(
            "\nDRY RUN: "
            "Skipping Gemini gap analysis."
        )
        result = dry_gaps(
            topic,
            df,
        )

    else:
        manager = get_gemini_manager()

        papers = df[
            [
                "title",
                "authors",
                "year",
                "abstract",
            ]
        ].to_dict(
            orient="records"
        )

        semantic_entries = (
            get_semantic_entries(
                semantic
            )
        )

        matched_semantic = (
            match_semantic_to_papers(
                papers,
                semantic_entries,
            )
        )

        total_batches = (
            (len(papers) + BATCH_SIZE - 1)
            // BATCH_SIZE
        )

        batch_results = []

        for start in range(
            0,
            len(papers),
            BATCH_SIZE,
        ):
            end = min(
                start + BATCH_SIZE,
                len(papers),
            )

            paper_batch = papers[
                start:end
            ]

            semantic_batch = (
                matched_semantic[
                    start:end
                ]
            )

            batch_number = (
                start // BATCH_SIZE
            ) + 1

            batch_result = run_gap_batch(
                manager=manager,
                topic=topic,
                plan=plan,
                papers=paper_batch,
                semantic_batch=semantic_batch,
                batch_number=batch_number,
                total_batches=total_batches,
            )

            batch_results.append(
                batch_result
            )

            if (
                batch_number
                < total_batches
            ):
                time.sleep(
                    REQUEST_DELAY
                )

        successful_batches = [
            result
            for result in batch_results
            if result.get(
                "batch_gap_findings"
            )
        ]

        if not successful_batches:
            raise RuntimeError(
                "All gap-analysis batches failed."
            )

        time.sleep(
            REQUEST_DELAY
        )

        result = run_final_synthesis(
            manager=manager,
            topic=topic,
            plan=plan,
            batch_results=successful_batches,
        )

    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    with open(
        output_file,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(
        "\nResearch gap analysis saved to:"
    )
    print(
        output_file
    )
    print(
        "\nGap analysis complete."
    )


if __name__ == "__main__":
    main()