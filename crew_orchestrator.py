"""
CrewAI Orchestrator Flow
------------------------
Pipeline Orchestrator for the Multi-Agent Literature Survey System.

Role & Objective:
- Coordinates the execution lifecycle of all 7 pipeline stages using CrewAI Flow:
    1. Planning Agent (`planning_agent.py`) -> `research_plan.json`
    2. Retrieval Agent (`paper_search.py`) -> `candidate_papers.csv`
    3. A* Search (`astar_search.py`) -> `astar_results.json`
    4. Relevance Agent (`relevance_agent.py`) -> `relevance_evaluated.csv`
    5. Analysis Agent (`analysis_agent.py`) -> `basic_analysis.json`, `semantic_analysis.json`
    6. Research Gap Agent (`gap_agent.py`) -> `research_gaps.json`
    7. Report Generation Agent (`report_agent.py`) -> `final_report.json`, `.md`, `.pdf`
- Validates the existence and integrity of intermediate output artifacts after each step.
- Saves top-level summary metrics to `pipeline_metadata.json`.
"""

import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from crewai.flow.flow import (
    Flow,
    start,
    listen,
)


BASE_DIR = Path(
    __file__
).resolve().parent

OUTPUTS_DIR = (
    BASE_DIR / "outputs"
)

PLANNING = (
    BASE_DIR / "planning_agent.py"
)

PAPER_SEARCH = (
    BASE_DIR / "paper_search.py"
)

ASTAR = (
    BASE_DIR / "astar_search.py"
)

RELEVANCE = (
    BASE_DIR / "relevance_agent.py"
)

ANALYSIS = (
    BASE_DIR / "analysis_agent.py"
)

GAP = (
    BASE_DIR / "gap_agent.py"
)

REPORT = (
    BASE_DIR / "report_agent.py"
)


def dry_run():
    """
    Checks if the system should run in mock/dry-run mode without external API calls.
    Controlled by DRY_RUN environment variable (default: False).
    """
    return os.getenv(
        "DRY_RUN",
        "0",
    ).lower() in {
        "1",
        "true",
        "yes",
    }


def safe_name(topic):
    """
    Converts a raw user topic string into a clean, filesystem-safe folder name.
    """
    name = topic.lower()
    name = re.sub(
        r"[^a-z0-9]+",
        "_",
        name,
    )
    name = name.strip("_")
    return (
        name[:80]
        or "research_topic"
    )


def run_script(
    script,
    topic,
    run_dir,
):
    """
    Executes an individual agent Python script in a subprocess with RUN_DIR set.
    Raises RuntimeError if the child process returns a non-zero exit code.
    """
    environment = os.environ.copy()
    environment[
        "RUN_DIR"
    ] = str(run_dir)

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            topic,
        ],
        cwd=str(BASE_DIR),
        env=environment,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"{script.name} failed "
            f"with exit code "
            f"{result.returncode}"
        )


def verify(
    path,
    description,
):
    """
    Checks that an expected intermediate artifact file exists on disk.
    Raises FileNotFoundError if the file was not created by the upstream stage.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{description} missing:\n"
            f"{path}"
        )
    print(
        f"✓ {description}"
    )


def read_csv(path):
    """
    Helper function to load a CSV file into a list of row dictionaries.
    """
    with open(
        path,
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(
            csv.DictReader(file)
        )


class LiteratureSurveyFlow(
    Flow
):
    """
    CrewAI Flow orchestrating the 7-stage academic literature survey workflow.
    """

    @start()
    def get_topic(self):
        """
        Flow Entry: Obtains research topic from the user and initializes the output directory.
        """
        print("\n" + "=" * 80)
        print(
            "MULTI-AGENT ACADEMIC "
            "LITERATURE SURVEY"
        )
        print("=" * 80)

        topic = input(
            "\nResearch topic: "
        ).strip()

        if not topic:
            raise ValueError(
                "Research topic cannot be empty."
            )

        folder = (
            OUTPUTS_DIR
            / safe_name(topic)
        )
        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.state[
            "topic"
        ] = topic
        self.state[
            "run_dir"
        ] = folder

        print(
            f"\nTopic: {topic}"
        )
        print(
            f"Output:\n{folder}"
        )
        print(
            "\nMode: "
            + (
                "DRY RUN"
                if dry_run()
                else "REAL GEMINI"
            )
        )
        return topic

    @listen(get_topic)
    def planning(
        self,
        topic,
    ):
        """
        Stage 1: Executes planning_agent.py to formulate research questions and search terms.
        """
        run_dir = self.state[
            "run_dir"
        ]
        print(
            "\n" + "=" * 80
        )
        print(
            "STAGE 1: PLANNING"
        )
        print(
            "=" * 80
        )

        run_script(
            PLANNING,
            topic,
            run_dir,
        )

        verify(
            run_dir
            / "research_plan.json",
            "Research plan",
        )
        return topic

    @listen(planning)
    def retrieval(
        self,
        topic,
    ):
        """
        Stage 2: Executes paper_search.py to fetch candidate academic papers from OpenAlex.
        """
        run_dir = self.state[
            "run_dir"
        ]
        print(
            "\n" + "=" * 80
        )
        print(
            "STAGE 2: LITERATURE RETRIEVAL"
        )
        print(
            "=" * 80
        )

        run_script(
            PAPER_SEARCH,
            topic,
            run_dir,
        )

        path = (
            run_dir
            / "candidate_papers.csv"
        )
        verify(
            path,
            "Candidate papers",
        )

        papers = read_csv(
            path
        )
        self.state[
            "candidate_count"
        ] = len(papers)
        print(
            f"Candidates: {len(papers)}"
        )
        return topic

    @listen(retrieval)
    def astar(
        self,
        topic,
    ):
        """
        Stage 3: Executes astar_search.py to perform graph-based A* paper ranking.
        """
        run_dir = self.state[
            "run_dir"
        ]
        print(
            "\n" + "=" * 80
        )
        print(
            "STAGE 3: A* PAPER SELECTION"
        )
        print(
            "=" * 80
        )

        run_script(
            ASTAR,
            topic,
            run_dir,
        )

        astar_path = (
            run_dir
            / "astar_results.json"
        )
        verify(
            astar_path,
            "A* results",
        )

        import json as _json
        with open(
            astar_path,
            "r",
            encoding="utf-8",
        ) as _f:
            _astar = _json.load(_f)

        self.state[
            "astar_nodes"
        ] = _astar.get(
            "graph_stats", {}
        ).get("nodes", 0)

        self.state[
            "astar_edges"
        ] = _astar.get(
            "graph_stats", {}
        ).get("paper_paper_edges", 0)

        self.state[
            "astar_visited"
        ] = _astar.get(
            "papers_visited", 0
        )

        print(
            f"Graph nodes: "
            f"{self.state['astar_nodes']}"
        )
        print(
            f"Graph edges: "
            f"{self.state['astar_edges']}"
        )
        print(
            f"Papers visited by A*: "
            f"{self.state['astar_visited']}"
        )
        return topic

    @listen(astar)
    def relevance(
        self,
        topic,
    ):
        """
        Stage 4: Executes relevance_agent.py to screen and filter candidate papers using LLM.
        """
        run_dir = self.state[
            "run_dir"
        ]
        print(
            "\n" + "=" * 80
        )
        print(
            "STAGE 4: RELEVANCE"
        )
        print(
            "=" * 80
        )

        run_script(
            RELEVANCE,
            topic,
            run_dir,
        )

        path = (
            run_dir
            / "relevance_evaluated.csv"
        )
        verify(
            path,
            "Relevance results",
        )

        rows = read_csv(
            path
        )
        evaluated = [
            row
            for row in rows
            if row.get(
                "gemini_status",
                "",
            )
            in {
                "evaluated",
                "dry_run",
            }
        ]

        relevant = [
            row
            for row in rows
            if row.get(
                "gemini_relevant",
                "",
            ).lower()
            == "true"
        ]

        self.state[
            "evaluated_count"
        ] = len(evaluated)
        self.state[
            "relevant_count"
        ] = len(relevant)

        print(
            f"Evaluated: "
            f"{len(evaluated)}/{len(rows)}"
        )
        print(
            f"Relevant: "
            f"{len(relevant)}"
        )
        return topic

    @listen(relevance)
    def analysis(
        self,
        topic,
    ):
        """
        Stage 5: Executes analysis_agent.py for bibliometric charts and deep semantic extraction.
        """
        run_dir = self.state[
            "run_dir"
        ]
        print(
            "\n" + "=" * 80
        )
        print(
            "STAGE 5: ANALYSIS"
        )
        print(
            "=" * 80
        )

        run_script(
            ANALYSIS,
            topic,
            run_dir,
        )

        analysis_dir = (
            run_dir / "analysis"
        )
        verify(
            analysis_dir
            / "basic_analysis.json",
            "Basic analysis",
        )
        verify(
            analysis_dir
            / "semantic_analysis.json",
            "Semantic analysis",
        )
        return topic

    @listen(analysis)
    def gaps(
        self,
        topic,
    ):
        """
        Stage 6: Executes gap_agent.py to identify critical research gaps and limitations.
        """
        run_dir = self.state[
            "run_dir"
        ]
        print(
            "\n" + "=" * 80
        )
        print(
            "STAGE 6: RESEARCH GAPS"
        )
        print(
            "=" * 80
        )

        run_script(
            GAP,
            topic,
            run_dir,
        )

        verify(
            run_dir
            / "gaps"
            / "research_gaps.json",
            "Research gaps",
        )
        return topic

    @listen(gaps)
    def report(
        self,
        topic,
    ):
        """
        Stage 7: Executes report_agent.py to generate full JSON, Markdown, and PDF survey reports.
        """
        run_dir = self.state[
            "run_dir"
        ]
        print(
            "\n" + "=" * 80
        )
        print(
            "STAGE 7: FINAL REPORT"
        )
        print(
            "=" * 80
        )

        run_script(
            REPORT,
            topic,
            run_dir,
        )

        report_dir = (
            run_dir / "report"
        )
        verify(
            report_dir
            / "final_report.json",
            "Final JSON report",
        )
        verify(
            report_dir
            / "final_literature_survey.md",
            "Final Markdown survey",
        )
        return topic

    @listen(report)
    def finalize(
        self,
        topic,
    ):
        """
        Flow Exit: Aggregates metrics across all stages and writes pipeline_metadata.json.
        """
        run_dir = self.state[
            "run_dir"
        ]
        candidates = self.state.get(
            "candidate_count",
            0,
        )
        evaluated = self.state.get(
            "evaluated_count",
            0,
        )
        relevant = self.state.get(
            "relevant_count",
            0,
        )

        status = (
            "SUCCESS"
            if evaluated == candidates
            else "PARTIAL"
        )

        metadata = {
            "research_topic": topic,
            "candidate_papers": candidates,
            "papers_evaluated": evaluated,
            "relevant_papers": relevant,
            "status": status,
            "mode": (
                "DRY_RUN"
                if dry_run()
                else "GEMINI"
            ),
            "astar_graph_nodes": self.state.get(
                "astar_nodes", 0
            ),
            "astar_graph_edges": self.state.get(
                "astar_edges", 0
            ),
            "astar_papers_visited": self.state.get(
                "astar_visited", 0
            ),
        }

        with open(
            run_dir
            / "pipeline_metadata.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                metadata,
                file,
                indent=4,
            )

        print(
            "\n" + "=" * 80
        )
        print(
            "PIPELINE COMPLETE"
        )
        print("=" * 80)
        print(
            f"\nTopic: {topic}"
        )
        print(
            f"Candidates: {candidates}"
        )
        print(
            f"Evaluated: "
            f"{evaluated}/{candidates}"
        )
        print(
            f"Relevant: {relevant}"
        )
        print(
            f"Status: {status}"
        )
        print(
            f"\nOutput directory:\n"
            f"{run_dir}"
        )
        print(
            f"\nFinal report:\n"
            f"{run_dir / 'report' / 'final_literature_survey.md'}"
        )
        return metadata


if __name__ == "__main__":
    flow = LiteratureSurveyFlow()
    flow.kickoff()
