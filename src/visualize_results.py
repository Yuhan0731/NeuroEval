import json

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parent.parent

OUTPUT = ROOT / "reports" / "figures"

DATA_ROOT = ROOT / "reports" / "data"

ANALYSIS = DATA_ROOT / "analysis"

EXPERIMENTS = DATA_ROOT / "experiments"


ABLATION_DIR = (
    EXPERIMENTS / "ablation_20261223_213315_333450"
)

RAW_DATA_DIR = (
    EXPERIMENTS / "raw_data_20261224_170424_270199"
)

JUDGE_C_DIR = (
    ANALYSIS / "judge_calibration_20261226_182413_756965"
)

JUDGE_D_DIR = (
    ANALYSIS / "judge_calibration_20261226_182504_958204"
)


CONFIGS = [
    "llm_only",
    "tools_only",
    "tools_rag",
    "tools_rag_skills"
]

CONFIG_LABELS = [
    "LLM",
    "Tools",
    "+RAG",
    "+Skills"
]

MODELS = [
    "gpt-5.4-nano",
    "gpt-5.4-mini",
    "gpt-5.4"
]

MODEL_LABELS = [
    "Nano",
    "Mini",
    "GPT-5.4"
]


COLORS = {
    "gray": "#9CA3AF",
    "blue": "#4477AA",
    "green": "#228833",
    "purple": "#AA3377",
    "orange": "#CC6677"
}


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "svg.fonttype": "none"
})


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_figure(fig, filename):

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    for extension in ["svg", "png"]:

        path = OUTPUT / f"{filename}.{extension}"

        fig.savefig(
            path,
            bbox_inches="tight",
            facecolor="white"
        )

        print("Saved:", path)

    plt.close(fig)


def panel_label(ax, label):

    ax.text(
        -0.12, 1.06, label,
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=13
    )


def figure_architecture():

    fig, ax = plt.subplots(
        figsize=(8, 8)
    )

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def node(x, y, w, h, text, color):

        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08",
            facecolor=color,
            edgecolor="#555555",
            linewidth=0.8
        )

        ax.add_patch(patch)

        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=9
        )

    def arrow(x1, y1, x2, y2, both=False):

        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "<->" if both else "->",
                "color": "#666666",
                "lw": 1.2
            }
        )

    node(
        3, 8.9, 4, 0.65,
        "NeuroEval Benchmark Tasks",
        "#E8EFF8"
    )

    node(
        3, 7.8, 4, 0.65,
        "Benchmark Runner",
        "#EEEEEE"
    )

    node(
        2.5, 6.4, 5, 0.9,
        "Configurable LLM Agent\n"
        "Model selection + iterative reasoning",
        "#E8EFF8"
    )

    node(
        3.5, 5.2, 3, 0.65,
        "MCP Client / Server",
        "#EEEEEE"
    )

    components = [
        (
            0.4,
            "Scientific Tools\n"
            "LTP analysis / t-test"
        ),
        (
            3.7,
            "RAG\n"
            "Knowledge retrieval"
        ),
        (
            7.0,
            "Skills\n"
            "Workflow guidance"
        )
    ]

    for x, text in components:

        node(
            x, 3.7, 2.6, 0.9,
            text, "#E7F2E8"
        )

        arrow(
            5, 5.2,
            x + 1.3, 4.6,
            both=True
        )

    node(
        2.5, 1.85, 5, 0.8,
        "Structured Report + Trace + Usage",
        "#EEEEEE"
    )

    node(
        0.5, 0.2, 4.2, 0.95,
        "Deterministic Evaluators\n"
        "Numeric / Trajectory / Retrieval",
        "#F1E8F3"
    )

    node(
        5.3, 0.2, 4.2, 0.95,
        "LLM Judges\n"
        "Scientific Rubric / Faithfulness",
        "#F1E8F3"
    )

    arrow(5, 8.9, 5, 8.45)
    arrow(5, 7.8, 5, 7.3)
    arrow(5, 6.4, 5, 5.85, both=True)

    # Final report comes from the agent.
    ax.annotate(
        "",
        xy=(7.5, 2.25),
        xytext=(7.5, 6.8),
        arrowprops={
            "arrowstyle": "->",
            "connectionstyle": "angle,angleA=0,angleB=90,rad=8",
            "color": "#666666"
        }
    )

    arrow(4.2, 1.85, 2.6, 1.15)
    arrow(5.8, 1.85, 7.4, 1.15)

    ax.set_title(
        "NeuroEval System Architecture",
        fontsize=14,
        fontweight="bold",
        pad=12
    )

    save_figure(
        fig,
        "fig1_architecture"
    )


def grouped_bars(
    ax,
    labels,
    series,
    ylabel,
    ymax=None
):

    x = np.arange(len(labels))

    width = 0.8 / len(series)

    for i, item in enumerate(series):

        offset = (
            i - (len(series) - 1) / 2
        ) * width

        ax.bar(
            x + offset,
            item["values"],
            width=width,
            yerr=item.get("errors"),
            capsize=3,
            label=item["label"],
            color=item["color"]
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_ylabel(ylabel)

    ax.set_ylim(bottom=0)

    if ymax is not None:

        ax.set_ylim(0, ymax)

    if len(series) > 1:

        ax.legend(
            frameon=False,
            fontsize=8
        )


def figure_ablation():

    ablation = pd.read_csv(
        ABLATION_DIR / "comparison.csv"
    )

    efficiency = pd.read_csv(
        ANALYSIS
        / "ablation_efficiency"
        / "efficiency_summary.csv"
    ).set_index(
        "configuration"
    ).loc[CONFIGS]

    def metric(name, label, color):

        rows = (
            ablation[
                ablation["metric"] == name
            ]
            .set_index("configuration")
            .loc[CONFIGS]
        )

        return {
            "label": label,
            "values": rows["mean"].to_numpy() * 100,
            "errors": rows["sd"].to_numpy() * 100,
            "color": color
        }

    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 7),
        constrained_layout=True
    )

    grouped_bars(
        axes[0, 0],
        CONFIG_LABELS,
        [
            metric(
                "numeric", "Numeric",
                COLORS["blue"]
            ),
            metric(
                "rubric", "Rubric",
                COLORS["green"]
            ),
            metric(
                "trajectory", "Trajectory",
                COLORS["gray"]
            )
        ],
        ylabel="Score (%)",
        ymax=115
    )

    grouped_bars(
        axes[0, 1],
        CONFIG_LABELS,
        [
            metric(
                "evidence_coverage", "Coverage",
                COLORS["blue"]
            ),
            metric(
                "faithfulness", "Faithfulness",
                COLORS["purple"]
            )
        ],
        ylabel="Score (%)",
        ymax=115
    )

    grouped_bars(
        axes[1, 0],
        CONFIG_LABELS,
        [{
            "label": "Cost",
            "values": efficiency[
                "cost_per_1000_tasks_usd"
            ].to_numpy(),
            "color": COLORS["blue"]
        }],
        ylabel="Estimated USD / 1,000 tasks"
    )

    grouped_bars(
        axes[1, 1],
        CONFIG_LABELS,
        [
            {
                "label": "Mean",
                "values": efficiency[
                    "mean_latency"
                ].to_numpy(),
                "color": COLORS["blue"]
            },
            {
                "label": "P95",
                "values": efficiency[
                    "p95_latency"
                ].to_numpy(),
                "color": COLORS["gray"]
            }
        ],
        ylabel="Agent latency (s)"
    )

    titles = [
        "Task performance",
        "Evidence quality",
        "Inference cost",
        "Latency"
    ]

    for i, ax in enumerate(axes.flat):

        panel_label(ax, "abcd"[i])

        ax.set_title(titles[i])

    save_figure(
        fig,
        "fig2_ablation"
    )


def figure_raw_data():

    raw = pd.read_csv(
        RAW_DATA_DIR / "comparison.csv"
    )

    errors = pd.read_csv(
        ANALYSIS
        / "failure_analysis"
        / "p_value_summary.csv"
    )

    efficiency = pd.read_csv(
        ANALYSIS
        / "raw_data_efficiency"
        / "efficiency_summary.csv"
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 7),
        constrained_layout=True
    )

    def raw_series(
        df,
        metric,
        condition_column="condition",
        scale=1
    ):

        series = []

        for condition, label, color in [
            (
                "raw_data_only",
                "Without tools",
                COLORS["gray"]
            ),
            (
                "raw_data_tools",
                "With tools",
                COLORS["green"]
            )
        ]:

            rows = (
                df[df[condition_column] == condition]
                .set_index("model")
                .loc[MODELS]
            )

            series.append({
                "label": label,
                "values": (
                    rows[metric].to_numpy() * scale
                ),
                "color": color
            })

        return series

    grouped_bars(
        axes[0, 0],
        MODEL_LABELS,
        raw_series(
            raw, "numeric_mean", scale=100
        ),
        ylabel="Numeric accuracy (%)",
        ymax=115
    )

    grouped_bars(
        axes[0, 1],
        MODEL_LABELS,
        raw_series(
            errors, "p_accuracy", scale=100
        ),
        ylabel="P-value accuracy (%)",
        ymax=115
    )

    grouped_bars(
        axes[1, 0],
        MODEL_LABELS,
        raw_series(
            errors, "mean_log_error"
        ),
        ylabel="Mean absolute log10 error"
    )

    grouped_bars(
        axes[1, 1],
        MODEL_LABELS,
        raw_series(
            efficiency,
            "cost_per_numeric_success",
            condition_column="configuration",
            scale=1000
        ),
        ylabel="Estimated USD / 1,000 correct tasks"
    )

    titles = [
        "Numerical task performance",
        "P-value calculation accuracy",
        "Magnitude of numerical errors",
        "Cost per correct task"
    ]

    for i, ax in enumerate(axes.flat):

        panel_label(ax, "abcd"[i])

        ax.set_title(titles[i])

    save_figure(
        fig,
        "fig3_raw_data"
    )


def figure_efficiency():

    df = pd.read_csv(
        ANALYSIS
        / "multimodel_efficiency"
        / "efficiency_summary.csv"
    )

    full = (
        df[df["configuration"] == "tools_rag_skills"]
        .set_index("model")
        .loc[MODELS]
    )

    baseline = (
        df[df["configuration"] == "llm_only"]
        .set_index("model")
        .loc[MODELS]
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 7),
        constrained_layout=True
    )

    grouped_bars(
        axes[0, 0],
        MODEL_LABELS,
        [
            {
                "label": "Numeric",
                "values": full["numeric_mean"] * 100,
                "color": COLORS["blue"]
            },
            {
                "label": "Rubric",
                "values": full["rubric_mean"] * 100,
                "color": COLORS["green"]
            },
            {
                "label": "Faithfulness",
                "values": full["faithfulness_mean"] * 100,
                "color": COLORS["purple"]
            }
        ],
        ylabel="Score (%)",
        ymax=115
    )

    grouped_bars(
        axes[0, 1],
        MODEL_LABELS,
        [
            {
                "label": "LLM-only",
                "values": baseline[
                    "cost_per_1000_tasks_usd"
                ],
                "color": COLORS["gray"]
            },
            {
                "label": "Full agent",
                "values": full[
                    "cost_per_1000_tasks_usd"
                ],
                "color": COLORS["blue"]
            }
        ],
        ylabel="Estimated USD / 1,000 tasks"
    )

    grouped_bars(
        axes[1, 0],
        MODEL_LABELS,
        [
            {
                "label": "Mean",
                "values": full["mean_latency"],
                "color": COLORS["blue"]
            },
            {
                "label": "P95",
                "values": full["p95_latency"],
                "color": COLORS["gray"]
            }
        ],
        ylabel="Agent latency (s)"
    )

    ax = axes[1, 1]

    for model, label, color in zip(
        MODELS,
        MODEL_LABELS,
        [
            COLORS["blue"],
            COLORS["green"],
            COLORS["purple"]
        ]
    ):

        x = full.loc[
            model, "cost_per_1000_tasks_usd"
        ]

        y = (
            full.loc[model, "faithfulness_mean"]
            * 100
        )

        ax.scatter(
            x, y,
            s=65,
            color=color
        )

        ax.annotate(
            label,
            (x, y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

    ax.set_xlim(0, 18)
    ax.set_ylim(0, 105)

    ax.set_xlabel(
        "Estimated USD / 1,000 tasks"
    )

    ax.set_ylabel(
        "Observed faithfulness (%)"
    )

    titles = [
        "Full agent performance",
        "Model inference cost",
        "Full agent latency",
        "Observed cost–performance trade-off"
    ]

    for i, ax in enumerate(axes.flat):

        panel_label(ax, "abcd"[i])

        ax.set_title(titles[i])

    save_figure(
        fig,
        "fig4_efficiency"
    )


def figure_diagnostics():

    retrieval = read_json(
        ANALYSIS
        / "retrieval_diagnostics"
        / "retrieval_results.json"
    )

    judge_c = read_json(
        JUDGE_C_DIR / "summary.json"
    )

    judge_d = read_json(
        JUDGE_D_DIR / "summary.json"
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 7),
        constrained_layout=True
    )

    strategies = [
        "single_broad",
        "two_broad",
        "decomposed"
    ]

    grouped_bars(
        axes[0, 0],
        ["Single broad", "Two broad", "Decomposed"],
        [{
            "label": "Coverage",
            "values": [
                retrieval[name]["evidence_coverage"] * 100
                for name in strategies
            ],
            "color": COLORS["blue"]
        }],
        ylabel="Reference evidence coverage (%)",
        ymax=115
    )

    ax = axes[0, 1]

    cases = [
        (
            judge_c,
            "Tools + RAG",
            COLORS["blue"]
        ),
        (
            judge_d,
            "Tools + RAG + Skills",
            COLORS["purple"]
        )
    ]

    for i, (case, label, color) in enumerate(cases):

        scores = np.array(
            case["faithfulness"]["scores"]
        ) * 100

        x = np.full(
            len(scores), i
        ) + np.linspace(
            -0.07, 0.07, len(scores)
        )

        ax.scatter(
            x, scores,
            color=color,
            s=35,
            alpha=0.9
        )

        ax.errorbar(
            i,
            case["faithfulness"]["mean"] * 100,
            yerr=case["faithfulness"]["sd"] * 100,
            fmt="D",
            capsize=4,
            color="black"
        )

    ax.set_xticks([0, 1])

    ax.set_xticklabels(
        ["Tools + RAG", "+ Skills"]
    )

    ax.set_ylabel(
        "Faithfulness score (%)"
    )

    ax.set_ylim(0, 100)

    grouped_bars(
        axes[1, 0],
        ["Repeat 1", "Repeat 2", "Repeat 3"],
        [
            {
                "label": "Tools + RAG",
                "values": judge_c[
                    "claim_count"
                ]["scores"],
                "color": COLORS["blue"]
            },
            {
                "label": "+ Skills",
                "values": judge_d[
                    "claim_count"
                ]["scores"],
                "color": COLORS["purple"]
            }
        ],
        ylabel="Extracted scientific claims"
    )

    anchors = judge_c["anchors"]

    expected = anchors["expected_cases"]

    grouped_bars(
        axes[1, 1],
        ["Faithfulness", "Citation extraction"],
        [{
            "label": "Correct",
            "values": [
                anchors["faithfulness_correct"]
                / expected * 100,
                anchors["citation_extraction_correct"]
                / expected * 100
            ],
            "color": COLORS["green"]
        }],
        ylabel="Correct anchor cases (%)",
        ymax=115
    )

    axes[1, 1].text(
        0, 104,
        f'{anchors["faithfulness_correct"]}/{expected}',
        ha="center"
    )

    axes[1, 1].text(
        1,
        anchors["citation_extraction_correct"]
        / expected * 100 + 4,
        f'{anchors["citation_extraction_correct"]}/{expected}',
        ha="center"
    )

    titles = [
        "Query decomposition",
        "Frozen-answer judge repeatability",
        "Claim segmentation variability",
        "Anchor sanity check"
    ]

    for i, ax in enumerate(axes.flat):

        panel_label(ax, "abcd"[i])

        ax.set_title(titles[i])

    save_figure(
        fig,
        "fig5_diagnostics"
    )

def main():

    figure_architecture()

    figure_ablation()

    figure_raw_data()

    figure_efficiency()

    figure_diagnostics()

    print("\nAll five figures generated.")


if __name__ == "__main__":
    main()
