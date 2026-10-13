"""
Final Report Generation Agent
-----------------------------
Stage 7 in the Multi-Agent Literature Survey System.

Role & Objective:
- Consolidates all outputs across the pipeline:
    * Research plan (`research_plan.json`)
    * Filtered candidate papers (`relevance_evaluated.csv`)
    * Quantitative analysis (`basic_analysis.json`)
    * Qualitative semantic analysis (`semantic_analysis.json`)
    * Research gaps and limitations (`research_gaps.json`)
- Runs batched paper summaries and tournament-style pairwise reduce to prevent LLM context overflows.
- Synthesizes a publication-grade academic survey structure:
    * Title, Abstract, Introduction, Objectives
    * Accurate OpenAlex/heuristic methodology description
    * Paper-by-paper analyses & comparative synthesis
    * Research gaps, trends, future directions, conclusions, and references.
- Exports outputs into multiple formats:
    * `final_report.json`
    * `final_literature_survey.md`
    * `final_literature_survey.pdf` (via ReportLab styling).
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


def get_run_dir():
    """
    Returns the designated output folder for the report from RUN_DIR (default: 'outputs').
    """
    return os.getenv(
        "RUN_DIR",
        "outputs",
    )


def is_dry_run():
    """
    Checks if execution is in dry-run mode (DRY_RUN=1).
    Dry-run skips calling the LLM and creates a deterministic placeholder report.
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
    Retrieves the research topic string from command-line arguments or prompts user input.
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
    Strips markdown code blocks (```json ... ```) to extract clean JSON string.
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


def dry_report(
    topic,
    plan,
    papers,
    gaps,
):
    """
    Creates a deterministic placeholder report structure for dry-run testing.
    """
    return {
        "title": (
            f"A Literature Survey on {topic}"
        ),

        "abstract": (
            "This is a dry-run report. "
            "Gemini semantic synthesis was skipped."
        ),

        "introduction": (
            f"This pipeline processed literature "
            f"related to {topic}."
        ),

        "research_objectives": (
            plan.get(
                "research_questions",
                [],
            )
        ),

        "literature_search_methodology": (
            "Candidate papers were retrieved "
            "from OpenAlex. Semantic synthesis "
            "was skipped in dry-run mode."
        ),

        "selected_literature": [
            {
                "title": paper["title"],
                "authors": paper["authors"],
                "year": paper["year"],
            }
            for paper in papers
        ],

        "paper_by_paper_analysis": [
            {
                "title": paper["title"],
                "analysis": (
                    "Semantic analysis skipped "
                    "in dry-run mode."
                ),
            }
            for paper in papers
        ],

        "cross_paper_comparison": (
            "Semantic cross-paper comparison "
            "was skipped."
        ),

        "research_trends_and_findings": [
            "No substantive semantic findings "
            "were generated."
        ],

        "research_gaps": gaps.get(
            "research_gaps",
            [],
        ),

        "future_research_directions": gaps.get(
            "future_research_directions",
            [],
        ),

        "conclusion": (
            "The dry-run pipeline completed "
            "successfully. Real semantic synthesis "
            "requires Gemini."
        ),

        "references": [
            paper.get(
                "url",
                "",
            )
            for paper in papers
        ],
    }


def markdown(report):
    """
    Renders the structured report dictionary into standard GitHub-flavored Markdown text.
    Constructs all sections: Title, Abstract, Introduction, Objectives, Methodology,
    Selected Papers table/list, Individual Paper Analyses, Cross-Paper Comparison,
    Findings, Gaps, Future Directions, Conclusions, and References.
    """
    lines = []

    lines.append(
        f"# {report['title']}"
    )

    lines.append("")

    lines.append(
        "## Abstract"
    )

    lines.append(
        report["abstract"]
    )

    lines.append("")

    lines.append(
        "## 1. Introduction"
    )

    lines.append(
        report["introduction"]
    )

    lines.append("")

    lines.append(
        "## 2. Research Objectives"
    )

    for item in report[
        "research_objectives"
    ]:
        lines.append(
            f"- {item}"
        )

    lines.append("")

    lines.append(
        "## 3. Literature Search Methodology"
    )

    lines.append(
        report[
            "literature_search_methodology"
        ]
    )

    lines.append("")

    lines.append(
        "## 4. Selected Literature"
    )

    for paper in report[
        "selected_literature"
    ]:
        if isinstance(paper, dict):
            title = paper.get("title", "Untitled paper")
            authors = paper.get("authors", "Authors not specified")
            year = paper.get("year", "Year not specified")

            lines.append(
                f"- **{title}** — "
                f"{authors} "
                f"({year})"
            )
        else:
            lines.append(
                f"- {paper}"
            )

    lines.append("")

    lines.append(
        "## 5. Paper-by-Paper Analysis"
    )

    for item in report[
        "paper_by_paper_analysis"
    ]:
        lines.append(
            f"### {item['title']}"
        )

        lines.append(
            item["analysis"]
        )

        lines.append("")

    lines.append(
        "## 6. Cross-Paper Comparison"
    )

    lines.append(
        report[
            "cross_paper_comparison"
        ]
    )

    lines.append("")

    lines.append(
        "## 7. Research Trends and Findings"
    )

    for item in report[
        "research_trends_and_findings"
    ]:
        lines.append(
            f"- {item}"
        )

    lines.append("")

    lines.append(
        "## 8. Research Gaps"
    )

    for gap in report[
        "research_gaps"
    ]:
        if isinstance(
            gap,
            dict,
        ):
            title = gap.get(
                "gap_title",
                gap.get(
                    "gap",
                    "Research gap",
                ),
            )

            description = gap.get(
                "description",
                gap.get(
                    "evidence",
                    "",
                ),
            )

            lines.append(
                f"### {title}"
            )

            lines.append(
                description
            )

            lines.append("")

    lines.append(
        "## 9. Future Research Directions"
    )

    for item in report[
        "future_research_directions"
    ]:
        lines.append(
            f"- {item}"
        )

    lines.append("")

    lines.append(
        "## 10. Conclusion"
    )

    lines.append(
        report["conclusion"]
    )

    lines.append("")

    lines.append(
        "## 11. References"
    )

    for index, ref in enumerate(
        report["references"],
        start=1,
    ):
        lines.append(
            f"{index}. {ref}"
        )

    return "\n".join(lines)


# ================================================================
# STAGE A: PER-BATCH REPORT ANALYSIS
#
# Each batch still sees the full abstracts for its own 5 papers
# (needed to write a real paper-by-paper analysis), but only for
# those 5 -- never all 30 at once.
# ================================================================

def build_batch_prompt(
    topic,
    plan,
    papers,
    basic_batch,
    semantic_batch,
):
    """
    Constructs an LLM prompt to summarize a single batch of 5 papers.
    Embeds research questions, candidate paper abstracts, and their corresponding
    semantic analysis extractions to formulate grounded per-paper analyses and themes.
    """
    return f"""
You are an academic literature analysis assistant.

CURRENT RESEARCH TOPIC:
{topic}

RESEARCH PLAN:
{json.dumps(plan, indent=2)}

PAPERS IN THIS BATCH:
{json.dumps(papers, indent=2, ensure_ascii=False)}

BASIC ANALYSIS FOR THIS BATCH:
{json.dumps(basic_batch, indent=2, ensure_ascii=False)}

SEMANTIC ANALYSIS FOR THIS BATCH:
{json.dumps(semantic_batch, indent=2, ensure_ascii=False)}

Analyze ONLY these papers.

Produce a concise evidence-based batch summary
for a final academic literature survey.

Focus on:

1. What these papers study
2. Main findings or themes
3. Methodological approaches
4. Important similarities and differences
5. Limitations identified in the papers
6. Important trends
7. Useful evidence for the final literature survey

Do not invent findings.

Do not invent numerical results.

Do not introduce unrelated topics.

Return ONLY valid JSON:

{{
  "batch_summary": "...",
  "paper_summaries": [
    {{
      "title": "...",
      "analysis": "..."
    }}
  ],
  "key_findings": [],
  "methodological_patterns": [],
  "limitations": [],
  "trends": []
}}
"""


def run_batch(
    manager,
    topic,
    plan,
    papers,
    basic_batch,
    semantic_batch,
    batch_number,
    total_batches,
):
    """
    Sends a batch of papers to Gemini/Groq for initial batch-level summarization.
    Returns parsed dictionary or default empty dictionary upon failure.
    """
    print(
        f"\nReport batch "
        f"{batch_number}/{total_batches} "
        f"({len(papers)} papers)"
    )

    prompt = build_batch_prompt(
        topic=topic,
        plan=plan,
        papers=papers,
        basic_batch=basic_batch,
        semantic_batch=semantic_batch,
    )

    try:
        response = manager.generate_content(
            contents=prompt
        )

        return json.loads(
            clean_json(
                response.text
            )
        )

    except Exception as exc:
        print(
            f"WARNING: Report batch "
            f"{batch_number} failed: {exc}"
        )

        return {
            "batch_summary": "",
            "paper_summaries": [],
            "key_findings": [],
            "methodological_patterns": [],
            "limitations": [],
            "trends": [],
        }


def get_paper_entries(data):
    """
    Extracts paper analysis list from nested data formats or key alternatives.
    """
    if isinstance(
        data,
        list,
    ):
        return data

    if isinstance(
        data,
        dict,
    ):
        for key in [
            "paper_analysis",
            "papers",
            "analyses",
            "results",
        ]:
            value = data.get(key)

            if isinstance(
                value,
                list,
            ):
                return value

    return []


def match_analysis_to_papers(
    papers,
    analysis_entries,
):
    """
    Matches semantic analysis entries to papers in the batch based on paper title.
    """
    if not analysis_entries:
        return [
            {}
            for _ in papers
        ]

    normalized = []

    for entry in analysis_entries:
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

        normalized.append(
            (
                title,
                entry,
            )
        )

    matched = []

    for paper in papers:
        title = str(
            paper.get(
                "title",
                "",
            )
        ).strip().lower()

        found = {}

        for analysis_title, entry in normalized:
            if (
                analysis_title
                and title
                and (
                    analysis_title == title
                    or analysis_title in title
                    or title in analysis_title
                )
            ):
                found = entry
                break

        matched.append(found)

    return matched


# ================================================================
# STAGE B: MERGE BATCH SUMMARIES (TOURNAMENT REDUCE)
#
# This is the piece the pasted version was missing. Instead of
# handing all 6 batch summaries to the final synthesis call at
# once (which is what pushed gap_agent.py's final call to 9,385
# tokens), merge them two at a time, same pattern as gap_agent.py.
# Every merge call only ever sees TWO batch-sized summaries, so
# it stays small no matter how many batches you started with.
# ================================================================

EMPTY_MERGED_REPORT_RESULT = {
    "batch_summary": "",
    "paper_summaries": [],
    "key_findings": [],
    "methodological_patterns": [],
    "limitations": [],
    "trends": [],
}


def build_pairwise_merge_prompt(
    topic,
    result_a,
    result_b,
):
    """
    Constructs an LLM prompt to merge two batch report summaries into a unified summary.
    Maintains all paper entries while synthesizing common findings and trends.
    """
    return f"""
You are merging two batch-level literature
analysis summaries for the same topic into one
combined summary.

CURRENT RESEARCH TOPIC:
{topic}

SUMMARY SET A:
{json.dumps(result_a, indent=2, ensure_ascii=False)}

SUMMARY SET B:
{json.dumps(result_b, indent=2, ensure_ascii=False)}

Merge these into one combined summary. Combine
the batch_summary text into one coherent
paragraph, keep every paper_summaries entry
(do not drop any paper), and merge/deduplicate
the key_findings, methodological_patterns,
limitations, and trends lists.

Important rules:

- Stay specifically focused on the current topic.
- Do not invent findings not present in either set.
- Do not drop any paper from paper_summaries.
- Use cautious academic language.
- Keep the response concise.

Return ONLY valid JSON in this exact structure:

{{
  "batch_summary": "...",
  "paper_summaries": [
    {{
      "title": "...",
      "analysis": "..."
    }}
  ],
  "key_findings": [],
  "methodological_patterns": [],
  "limitations": [],
  "trends": []
}}
"""


def merge_two_results(
    manager,
    topic,
    result_a,
    result_b,
):
    """
    Combines two batch report summaries via Gemini/Groq LLM call.
    Falls back to deterministic concatenation on error to guarantee no data loss.
    """
    try:
        response = manager.generate_content(
            contents=build_pairwise_merge_prompt(
                topic=topic,
                result_a=result_a,
                result_b=result_b,
            )
        )

        return json.loads(
            clean_json(
                response.text
            )
        )

    except Exception as exc:
        print(
            f"WARNING: pairwise report merge "
            f"failed, falling back to a "
            f"non-LLM concatenation: {exc}"
        )

        merged = dict(
            EMPTY_MERGED_REPORT_RESULT
        )

        merged["batch_summary"] = " ".join(
            part
            for part in [
                result_a.get(
                    "batch_summary",
                    "",
                ),
                result_b.get(
                    "batch_summary",
                    "",
                ),
            ]
            if part
        )

        for key in [
            "paper_summaries",
            "key_findings",
            "methodological_patterns",
            "limitations",
            "trends",
        ]:
            merged[key] = (
                result_a.get(key, []) or []
            ) + (
                result_b.get(key, []) or []
            )

        return merged


def reduce_batch_results(
    manager,
    topic,
    batch_results,
):
    """
    Executes tournament-style reduce across all batch summaries down to one consolidated summary.
    Maintains fixed token window per LLM call regardless of paper collection size.
    """
    results = list(
        batch_results
    )

    round_number = 1

    while len(results) > 1:

        print(
            f"\nMerging report summaries "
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


# ================================================================
# STAGE C: FINAL REPORT FORMATTING
#
# Uses the single merged summary (small) rather than all batch
# results, and only trimmed paper metadata (title/authors/year/
# url) rather than the full abstracts, which is what made this
# step unsafe in the pasted version.
# ================================================================

def trim_papers_for_final_prompt(papers):
    """
    Strips raw abstracts and extra metadata from papers, retaining only essential
    fields (title, authors, year, url) to minimize prompt token overhead.
    """
    trimmed = []

    for paper in papers:

        trimmed.append({
            "title": paper.get(
                "title",
                "",
            ),
            "authors": paper.get(
                "authors",
                "",
            ),
            "year": paper.get(
                "year",
                "",
            ),
            "url": paper.get(
                "url",
                "",
            ),
        })

    return trimmed


def compact_merged_result_for_final_prompt(merged_result):
    """
    Reduce the merged analysis to the information required by
    the final report generator while keeping one concise
    summary for every selected paper.
    """

    compact = {}

    if isinstance(merged_result, dict):
        for key in (
            "overall_findings",
            "cross_paper_comparison",
            "research_trends",
            "methodological_patterns",
            "common_limitations",
        ):
            value = merged_result.get(key)

            if value is not None:
                if isinstance(value, str):
                    compact[key] = value[:1800]
                elif isinstance(value, list):
                    compact[key] = value[:12]
                else:
                    compact[key] = value

        paper_summaries = merged_result.get(
            "paper_summaries",
            []
        )

        compact_papers = []

        if isinstance(paper_summaries, list):
            for item in paper_summaries:
                if isinstance(item, dict):
                    compact_papers.append({
                        "title": item.get(
                            "title",
                            "Untitled paper"
                        ),
                        "summary": str(
                            item.get(
                                "summary",
                                item.get(
                                    "analysis",
                                    ""
                                )
                            )
                        )[:900],
                        "methodology": str(
                            item.get(
                                "methodology",
                                ""
                            )
                        )[:500],
                        "limitations": str(
                            item.get(
                                "limitations",
                                ""
                            )
                        )[:500],
                        "findings": str(
                            item.get(
                                "findings",
                                ""
                            )
                        )[:700],
                    })
                else:
                    compact_papers.append(
                        str(item)[:900]
                    )

        compact["paper_summaries"] = compact_papers

    return compact


def build_final_report_prompt(
    topic,
    plan,
    papers,
    gaps,
    merged_result,
):
    """
    Constructs the prompt that guides LLM synthesis of the entire academic survey report.
    Enforces factual reporting of OpenAlex search pipeline and prohibits hallucinating
    databases (like PubMed/Scopus) or unexecuted screening methods.
    """
    trimmed_papers = trim_papers_for_final_prompt(
        papers
    )

    compact_result = (
        compact_merged_result_for_final_prompt(
            merged_result
        )
    )

    return f"""
You are the Final Academic Literature Survey
Report Generation Agent.

CURRENT RESEARCH TOPIC:
{topic}

RESEARCH PLAN:
{json.dumps(plan, indent=2)}

SELECTED PAPERS (metadata only; full analysis
already captured in the merged summary below):
{json.dumps(trimmed_papers, indent=2, ensure_ascii=False)}

RESEARCH GAPS:
{json.dumps(gaps, indent=2, ensure_ascii=False)}

MERGED ANALYSIS SUMMARY ACROSS ALL PAPERS:
{json.dumps(compact_result, indent=2, ensure_ascii=False)}

Create a coherent academic literature survey
specifically about the current research topic.

Use ONLY the supplied evidence.

IMPORTANT METHODOLOGY CONSTRAINT:

The actual literature-retrieval pipeline used for this
survey retrieved candidate papers from OpenAlex.

The pipeline then performed relevance evaluation and
semantic analysis on the retrieved candidate papers.
Research planning, analysis, research-gap synthesis,
and final report generation were performed by the
downstream agents in this project.

Therefore, the literature_search_methodology field MUST
describe the actual pipeline above.

Do NOT claim that the literature was retrieved from
PubMed, Scopus, Web of Science, IEEE Xplore, ScienceDirect,
ACM Digital Library, Google Scholar, or any other database
unless that database is explicitly present in the supplied
evidence.

Do NOT claim that Boolean database searches, citation
chaining, forward/backward snowballing, PRISMA screening,
or other search procedures were performed unless they are
explicitpt present in the supplied evidence.

Do NOT invent search dates, search strings, inclusion or
exclusion criteria, screening counts, database counts,
or other methodological details.

A suitable methodology description should be based on
the following factual sequence:

1. Candidate papers were retrieved from OpenAlex for the
   requested research topic.

2. Candidate papers were processed through the project's
   relevance-evaluation stage.

3. Relevant papers were passed to the planning, analysis,
   research-gap, and report-generation stages.

4. The final survey synthesizes the evidence produced by
   those stages.

If a methodological detail is not present in the supplied
evidence, state that it was not specified rather than
inventing it.


The paper-by-paper analysis should contain one
concise analysis for each selected paper, drawn
from the merged analysis summary's
paper_summaries.

The cross-paper comparison should synthesize
similarities, differences, methodologies,
limitations, and research trends from the
merged analysis summary.

Research gaps must be based on the supplied
research-gap analysis.

Return ONLY valid JSON:

{{
  "title": "...",

  "abstract": "...",

  "introduction": "...",

  "research_objectives": [],

  "literature_search_methodology": "...",

  "selected_literature": [],

  "paper_by_paper_analysis": [
    {{
      "title": "...",
      "analysis": "..."
    }}
  ],

  "cross_paper_comparison": "...",

  "research_trends_and_findings": [],

  "research_gaps": [],

  "future_research_directions": [],

  "conclusion": "...",

  "references": []
}}
"""


def main():
    """
    Main orchestration function for the Report Agent:
    1. Loads evaluated papers, research plan, basic bibliometrics, semantic analyses, and gaps.
    2. Runs batched paper summaries and tournament pairwise reduction.
    3. Invokes Gemini/Groq for final academic report synthesis.
    4. Writes final_report.json, generates final_literature_survey.md,
       and automatically exports final_literature_survey.pdf via ReportLab.
    """
    print("=" * 80)
    print("REPORT AGENT")
    print("=" * 80)

    topic = get_topic()
    run_dir = get_run_dir()

    plan_file = os.path.join(
        run_dir,
        "research_plan.json",
    )

    papers_file = os.path.join(
        run_dir,
        "relevance_evaluated.csv",
    )

    basic_file = os.path.join(
        run_dir,
        "analysis",
        "basic_analysis.json",
    )

    semantic_file = os.path.join(
        run_dir,
        "analysis",
        "semantic_analysis.json",
    )

    gaps_file = os.path.join(
        run_dir,
        "gaps",
        "research_gaps.json",
    )

    report_dir = os.path.join(
        run_dir,
        "report",
    )

    os.makedirs(
        report_dir,
        exist_ok=True,
    )

    with open(
        plan_file,
        "r",
        encoding="utf-8",
    ) as file:
        plan = json.load(file)

    with open(
        basic_file,
        "r",
        encoding="utf-8",
    ) as file:
        basic = json.load(file)

    with open(
        semantic_file,
        "r",
        encoding="utf-8",
    ) as file:
        semantic = json.load(file)

    with open(
        gaps_file,
        "r",
        encoding="utf-8",
    ) as file:
        gaps = json.load(file)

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

    papers = df.to_dict(
        orient="records"
    )

    if is_dry_run():

        print(
            "\nDRY RUN: "
            "Skipping Gemini report generation."
        )

        report = dry_report(
            topic,
            plan,
            papers,
            gaps,
        )

    else:

        manager = get_gemini_manager()

        semantic_entries = get_paper_entries(
            semantic
        )

        basic_entries = get_paper_entries(
            basic
        )

        matched_semantic = (
            match_analysis_to_papers(
                papers,
                semantic_entries,
            )
        )

        matched_basic = (
            match_analysis_to_papers(
                papers,
                basic_entries,
            )
        )

        total_batches = (
            (
                len(papers)
                + BATCH_SIZE
                - 1
            )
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

            basic_batch = matched_basic[
                start:end
            ]

            semantic_batch = matched_semantic[
                start:end
            ]

            batch_number = (
                start // BATCH_SIZE
            ) + 1

            result = run_batch(
                manager=manager,
                topic=topic,
                plan=plan,
                papers=paper_batch,
                basic_batch=basic_batch,
                semantic_batch=semantic_batch,
                batch_number=batch_number,
                total_batches=total_batches,
            )

            batch_results.append(
                result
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
                "batch_summary"
            )
        ]

        if not successful_batches:
            raise RuntimeError(
                "All report-analysis batches failed."
            )

        merged_result = reduce_batch_results(
            manager=manager,
            topic=topic,
            batch_results=successful_batches,
        )

        print(
            "\nFinal report synthesis..."
        )

        time.sleep(
            REQUEST_DELAY
        )

        final_prompt = build_final_report_prompt(
            topic=topic,
            plan=plan,
            papers=papers,
            gaps=gaps,
            merged_result=merged_result,
        )

        response = manager.generate_content(
            contents=final_prompt
        )

        try:
            report = json.loads(
                clean_json(
                    response.text
                )
            )
        except Exception as exc:
            print(
                f"\nWARNING: Final report JSON parse failed: {exc}"
            )
            print(
                "Falling back to structuring report from merged findings."
            )
            report = {
                "title": f"A Literature Survey on {topic}",
                "abstract": (
                    f"This report presents an automated literature review on {topic}, "
                    f"analyzing {len(papers)} selected papers and identifying key research gaps."
                ),
                "introduction": (
                    f"This survey synthesizes contemporary academic literature on {topic}."
                ),
                "research_objectives": plan.get(
                    "research_questions",
                    [],
                ),
                "literature_search_methodology": (
                    "Candidate literature was retrieved via OpenAlex, prioritized using A* heuristic "
                    "search and relevance filtering, followed by multi-stage LLM semantic synthesis."
                ),
                "selected_literature": [
                    {
                        "title": paper["title"],
                        "authors": paper["authors"],
                        "year": paper["year"],
                    }
                    for paper in papers
                ],
                "paper_by_paper_analysis": [
                    {
                        "title": paper["title"],
                        "analysis": str(paper.get("abstract", "No abstract available."))[:500],
                    }
                    for paper in papers
                ],
                "cross_paper_comparison": str(
                    merged_result.get("cross_paper_comparison", "Synthesis across papers completed.")
                ),
                "research_trends_and_findings": merged_result.get(
                    "research_trends",
                    ["Identified methodological patterns and emerging research directions."],
                ),
                "research_gaps": gaps.get(
                    "research_gaps",
                    [],
                ),
                "future_research_directions": gaps.get(
                    "future_research_directions",
                    [],
                ),
                "conclusion": (
                    f"This literature survey automated the retrieval, prioritization, and analysis of "
                    f"research in {topic}, highlighting established findings and future opportunities."
                ),
            }

    json_file = os.path.join(
        report_dir,
        "final_report.json",
    )

    markdown_file = os.path.join(
        report_dir,
        "final_literature_survey.md",
    )

    with open(
        json_file,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    with open(
        markdown_file,
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            markdown(report)
        )

    print(
        "\nFinal report saved to:"
    )

    print(
        json_file
    )

    print(
        "\nMarkdown literature survey saved to:"
    )

    print(
        markdown_file
    )

    pdf_file = os.path.join(
        report_dir,
        "final_literature_survey.pdf",
    )
    try:
        from export_to_pdf import markdown_to_pdf
        from pathlib import Path
        markdown_to_pdf(Path(markdown_file), Path(pdf_file))
        print(
            "\nPDF literature survey saved to:"
        )
        print(
            pdf_file
        )
    except Exception as pdf_err:
        print(
            f"\n(PDF generation skipped: {pdf_err})"
        )

    print(
        "\nReport generation complete."
    )


if __name__ == "__main__":
    main()
