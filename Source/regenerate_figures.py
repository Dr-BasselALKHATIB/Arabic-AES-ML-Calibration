import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
parser=argparse.ArgumentParser()
parser.add_argument('--tables', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args=parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
def table(i):
    return pd.read_csv(next(args.tables.glob(f'Table_{i:02d}_*.csv')))
unified_pub=table(8)
direct_pub,residual_pub,fusion_pub=table(5),table(6),table(7)
nested_ablation_pub=table(9)
generalization_pub=table(12)
planned_pub=table(13)
question_stats_pub=table(16)
course_stats_pub=table(17)
static_mae_pub=float(unified_pub.loc[unified_pub.Method=='Static_Ensemble','MAE'].iloc[0])
baseline_pub=pd.DataFrame({'Protocol':['Cross_Course'],'Method':['Static_Ensemble'],'MAE':[np.average(course_stats_pub.loc[course_stats_pub.Method=='Static_Ensemble','MAE'],weights=course_stats_pub.loc[course_stats_pub.Method=='Static_Ensemble','N'])]})
MODEL_NAMES=['Ridge','RandomForest','ExtraTrees','GradientBoosting']
ALPHA=.05
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':13,'legend.fontsize':9})
def save_publication_figure(fig,filename):
    fig.savefig(args.output/filename,dpi=300,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
STRATEGY_ORDER = [

    "Direct_ML",

    "Residual_ML",

    "Adaptive_Fusion"
]

STRATEGY_LABELS = {

    "Direct_ML": "Direct ML",

    "Residual_ML": "Residual ML",

    "Adaptive_Fusion": "Adaptive Fusion"
}

FEATURE_LABELS = {

    "Scores_Only": "Scores only (5)",

    "Scores_Response": "Scores + response (8)",

    "Scores_Rubrics": "Scores + rubrics (19)",

    "Scores_All_Rubrics": "Scores + all rubrics (25)",

    "Without_Cross_Model_Differences":
        "Without cross-model differences (20)",

    "Full_Features": "Full features (28)"
}

FEATURE_ORDER = [

    "Scores_Only",

    "Scores_Response",

    "Scores_Rubrics",

    "Scores_All_Rubrics",

    "Without_Cross_Model_Differences",

    "Full_Features"
]

METHOD_LABELS = {

    "Qwen_Only": "Qwen",

    "ASL_Only": "ASL",

    "Static_Ensemble": "Static ensemble",

    "Global_Weighted_Fusion": "Global weighted fusion",

    "Linear_Calibration": "Linear calibration",

    "Mean_Residual_Correction": "Mean residual correction",

    "Median_Residual_Correction": "Median residual correction",

    **STRATEGY_LABELS
}


plot_data = unified_pub.sort_values(

    "MAE",

    ascending=False
)

fig, ax = plt.subplots(

    figsize=(9, 6)
)

labels = plot_data["Method"].map(
    METHOD_LABELS
)

bars = ax.barh(

    labels,

    plot_data["MAE"]
)

ax.bar_label(

    bars,

    fmt="%.4f",

    padding=4,

    fontsize=9
)

ax.axvline(

    static_mae_pub,

    linestyle="--",

    linewidth=1,

    label="Static ensemble reference"
)

ax.set_xlabel("Mean absolute error (MAE)")

ax.set_title("Overall Cross-Question Grading Performance")

ax.set_xlim(

    0,

    plot_data["MAE"].max() * 1.20
)

ax.legend(loc="upper right")

ax.grid(

    axis="x",

    alpha=0.2
)

fig.tight_layout()

save_publication_figure(

    fig,

    "Figure_01_Overall_Grading_Performance.png"
)

# ------------------------------------------------------------
# 13. Figure 2: Learning strategy comparison
# ------------------------------------------------------------

strategy_model_frames = []

for strategy, source in [

    ("Direct_ML", direct_pub),

    ("Residual_ML", residual_pub),

    ("Adaptive_Fusion", fusion_pub)
]:

    frame = source[

        ["Model", "MAE", "QWK"]

    ].copy()

    frame["Strategy"] = strategy

    strategy_model_frames.append(frame)

strategy_model_pub = pd.concat(

    strategy_model_frames,

    ignore_index=True
)

model_order = MODEL_NAMES + ["Nested_Selected"]

fig, ax = plt.subplots(

    figsize=(12, 6)
)

positions = np.arange(len(model_order))

width = 0.24

for i, strategy in enumerate(STRATEGY_ORDER):

    frame = strategy_model_pub[

        strategy_model_pub["Strategy"] == strategy

    ].set_index("Model").loc[model_order]

    bars = ax.bar(

        positions + (i - 1) * width,

        frame["MAE"],

        width=width,

        label=STRATEGY_LABELS[strategy]
    )

    ax.bar_label(

        bars,

        fmt="%.3f",

        padding=2,

        fontsize=7,

        rotation=0
    )

ax.axhline(

    static_mae_pub,

    linestyle="--",

    linewidth=1,

    label="Static ensemble"
)

ax.set_xticks(positions)

ax.set_xticklabels(

    [

        {"RandomForest":"Random forest", "ExtraTrees":"Extra trees", "GradientBoosting":"Gradient boosting", "Nested_Selected":"Nested selected"}.get(name, name)

        for name in model_order
    ]
)

ax.set_ylabel("MAE")

ax.set_ylim(0, 0.19)

ax.set_title("Learning Strategies Across ML Algorithms")

ax.legend(

    loc="upper center",

    ncol=2
)

ax.grid(

    axis="y",

    alpha=0.2
)

fig.tight_layout()

save_publication_figure(

    fig,

    "Figure_02_Learning_Strategy_Comparison.png"
)

# ------------------------------------------------------------
# 14. Figure 3: Feature ablation heatmap
# ------------------------------------------------------------

ablation_matrix = (

    nested_ablation_pub

    .pivot(

        index="Feature_Set",

        columns="Strategy",

        values="MAE"
    )

    .loc[FEATURE_ORDER, STRATEGY_ORDER]
)

values = ablation_matrix.to_numpy()

assert np.isfinite(values).all()

fig, ax = plt.subplots(

    figsize=(8, 6)
)

image = ax.imshow(

    values,

    cmap="viridis_r",

    aspect="auto"
)

ax.set_xticks(

    np.arange(len(STRATEGY_ORDER))
)

ax.set_xticklabels([

    STRATEGY_LABELS[s]

    for s in STRATEGY_ORDER
])

ax.set_yticks(

    np.arange(len(FEATURE_ORDER))
)

ax.set_yticklabels([

    FEATURE_LABELS[s]

    for s in FEATURE_ORDER
])

for i in range(values.shape[0]):

    for j in range(values.shape[1]):

        rgba = image.cmap(

            image.norm(values[i, j])
        )

        luminance = (

            0.2126 * rgba[0]

            + 0.7152 * rgba[1]

            + 0.0722 * rgba[2]
        )

        ax.text(

            j,

            i,

            f"{values[i, j]:.4f}",

            ha="center",

            va="center",

            color=(

                "black"

                if luminance > 0.5

                else "white"
            )
        )

fig.colorbar(

    image,

    ax=ax,

    label="MAE"
)

ax.set_title("Feature Ablation: Nested Model Selection (Lower MAE Is Better)")

fig.tight_layout()

save_publication_figure(

    fig,

    "Figure_03_Feature_Ablation_Heatmap.png"
)

# ------------------------------------------------------------
# 15. Figure 4: Generalization comparison
# ------------------------------------------------------------

generalization_full = generalization_pub[

    generalization_pub["Feature_Set"] == "Full_Features"

].set_index("Strategy").loc[STRATEGY_ORDER]

question_values = [

    static_mae_pub

] + generalization_full[

    "MAE_Cross_Question"

].tolist()

course_static_mae = float(

    baseline_pub.loc[

        (baseline_pub["Protocol"] == "Cross_Course")

        &

        (baseline_pub["Method"] == "Static_Ensemble"),

        "MAE"
    ].iloc[0]
)

course_values = [

    course_static_mae

] + generalization_full[

    "MAE_Cross_Course"

].tolist()

labels = [

    "Static ensemble"

] + [

    STRATEGY_LABELS[s]

    for s in STRATEGY_ORDER
]

positions = np.arange(len(labels))

fig, ax = plt.subplots(

    figsize=(9, 5.5)
)

bars1 = ax.bar(

    positions - 0.18,

    question_values,

    width=0.36,

    label="Cross-question"
)

bars2 = ax.bar(

    positions + 0.18,

    course_values,

    width=0.36,

    label="Cross-course"
)

for bars in [bars1, bars2]:

    ax.bar_label(

        bars,

        fmt="%.4f",

        padding=3,

        fontsize=9
    )

ax.set_xticks(positions)

ax.set_xticklabels(labels)

ax.set_ylabel("MAE")

ax.set_ylim(

    0,

    max(question_values + course_values) * 1.22
)

ax.set_title("Generalization Across Questions and Courses (28 ML Features)")

ax.legend()

ax.grid(

    axis="y",

    alpha=0.2
)

fig.tight_layout()

save_publication_figure(

    fig,

    "Figure_04_Generalization_Performance.png"
)

# ------------------------------------------------------------
# 16. Figure 5: Statistical forest plot
# ------------------------------------------------------------

forest = planned_pub.sort_values(

    "MAE_Gain"
).reset_index(drop=True)

fig, ax = plt.subplots(

    figsize=(10, 6)
)

positions = np.arange(len(forest))

for i, row in forest.iterrows():

    gain = row["MAE_Gain"]

    lower = row["CI95_Lower"]

    upper = row["CI95_Upper"]

    significant = (

        row["Bootstrap_P_Holm"] < ALPHA
    )

    ax.errorbar(

        gain,

        i,

        xerr=np.array([[

            gain - lower

        ], [

            upper - gain
        ]]),

        fmt="s" if significant else "o",

        markersize=6,

        capsize=4,

        linewidth=1.5,
        color=("#0072B2" if gain > 0 else "#D55E00") if significant else "#666666"
    )

    ax.text(

        1.02,

        i,

        f'p = {row["Bootstrap_P_Holm"]:.4f}',

        transform=ax.get_yaxis_transform(),

        va="center",

        fontsize=9
    )

ax.axvline(

    0,

    linestyle="--",

    linewidth=1
)

ax.set_yticks(positions)

ax.set_yticklabels(

    forest["Candidate"].map(METHOD_LABELS)
)

ax.set_xlabel(

    "MAE gain relative to static ensemble"
)

ax.set_title(

    "Paired MAE Gains with 95% Bootstrap Confidence Intervals"
)

ax.grid(

    axis="x",

    alpha=0.2
)

fig.text(

    0.5,

    0.015,

    "Squares: Holm-adjusted p < 0.05; circles: not significant. "

    "Confidence intervals are unadjusted.",

    ha="center",

    fontsize=8
)

fig.tight_layout(

    rect=[0, 0.06, 0.91, 1]
)

save_publication_figure(

    fig,

    "Figure_05_Statistical_Forest_Plot.png"
)

# ------------------------------------------------------------
# 17. Figure 6: Question-level heatmap
# ------------------------------------------------------------

question_matrix = (

    question_stats_pub[

        question_stats_pub["Family"]

        == "Planned_Comparisons"
    ]

    .pivot(

        index="Candidate",

        columns="Question_ID",

        values="MAE_Gain"
    )
)

question_order = [

    "Direct_ML",

    "Residual_ML",

    "Adaptive_Fusion",

    "Linear_Calibration",

    "Mean_Residual_Correction",

    "Median_Residual_Correction",

    "Global_Weighted_Fusion"
]

question_matrix = question_matrix.loc[

    question_order,

    sorted(question_matrix.columns)
]

values = question_matrix.to_numpy()

limit = np.max(np.abs(values))

norm = TwoSlopeNorm(

    vmin=-limit,

    vcenter=0,

    vmax=limit
)

fig, ax = plt.subplots(

    figsize=(9, 6)
)

image = ax.imshow(

    values,

    cmap="RdBu",

    norm=norm,

    aspect="auto"
)

ax.set_xticks(

    np.arange(values.shape[1])
)

ax.set_xticklabels(

    question_matrix.columns
)

ax.set_yticks(

    np.arange(values.shape[0])
)

ax.set_yticklabels([

    METHOD_LABELS[s]

    for s in question_matrix.index
])

for i in range(values.shape[0]):

    for j in range(values.shape[1]):

        rgba = image.cmap(

            image.norm(values[i, j])
        )

        luminance = (

            0.2126 * rgba[0]

            + 0.7152 * rgba[1]

            + 0.0722 * rgba[2]
        )

        ax.text(

            j,

            i,

            f"{values[i, j]:+.3f}",

            ha="center",

            va="center",

            fontsize=9,

            color=(

                "black"

                if luminance > 0.5

                else "white"
            )
        )

fig.colorbar(

    image,

    ax=ax,

    label="MAE gain"
)

ax.set_title("Question-Level MAE Gains")

fig.tight_layout()

save_publication_figure(

    fig,

    "Figure_06_Question_Level_Improvement.png"
)

# ------------------------------------------------------------
# 18. Figure 7: Correction outcomes
# ------------------------------------------------------------

outcome_order = [

    "Direct_ML",

    "Residual_ML",

    "Adaptive_Fusion",

    "Mean_Residual_Correction",

    "Median_Residual_Correction"
]

outcome_frame = planned_pub.set_index(

    "Candidate"

).loc[outcome_order]

outcome_columns = [

    "Improved_Percent",

    "Unchanged_Percent",

    "Worsened_Percent"
]

np.testing.assert_allclose(

    outcome_frame[outcome_columns].sum(axis=1),

    100,

    atol=1e-8
)

fig, ax = plt.subplots(

    figsize=(9, 5)
)

left = np.zeros(len(outcome_frame))

for column, label in [

    ("Improved_Percent", "Improved"),

    ("Unchanged_Percent", "Unchanged"),

    ("Worsened_Percent", "Worsened")
]:

    values = outcome_frame[column].to_numpy()

    bars = ax.barh(

        [

            METHOD_LABELS[s]

            for s in outcome_order
        ],

        values,

        left=left,
        color={"Improved":"#0072B2", "Unchanged":"#D9D9D9", "Worsened":"#D55E00"}[label],
        label=label
    )

    labels = [

        f"{v:.1f}%"

        if v >= 5 else ""

        for v in values
    ]

    ax.bar_label(

        bars,

        labels=labels,

        label_type="center",
        color="black" if label == "Unchanged" else "white",
        fontsize=9
    )

    left += values

ax.set_xlim(0, 100)

ax.set_xlabel("Responses (%)")

ax.set_title("Response-Level Correction Outcomes")

ax.legend(

    loc="upper center",

    bbox_to_anchor=(0.5, -0.13),

    ncol=3
)

fig.tight_layout()

save_publication_figure(

    fig,

    "Figure_07_Response_Level_Outcomes.png"
)

# ------------------------------------------------------------
# 19. Figure 8: Course-level performance
# ------------------------------------------------------------

course_method_order = [

    "Static_Ensemble",

    "Mean_Residual_Correction",

    "Direct_ML",

    "Residual_ML",

    "Adaptive_Fusion"
]

course_matrix = (

    course_stats_pub[

        course_stats_pub["Method"].isin(

            course_method_order
        )
    ]

    .pivot(

        index="Method",

        columns="Course_Name",

        values="MAE"
    )

    .loc[course_method_order]
)

fig, ax = plt.subplots(

    figsize=(12, 6)
)

positions = np.arange(len(course_method_order))

for i, course in enumerate(course_matrix.columns):

    bars = ax.bar(

        positions + (i - 0.5) * 0.36,

        course_matrix[course],

        width=0.36,

        label=course
    )

    ax.bar_label(

        bars,

        fmt="%.3f",

        padding=3,

        fontsize=8
    )

ax.set_xticks(positions)

ax.set_xticklabels(

    [

        METHOD_LABELS[s].replace("Mean residual correction", "Mean residual\ncorrection")

        for s in course_method_order
    ],

    rotation=0,

    ha="center"
)

ax.set_ylabel("MAE")

ax.set_ylim(

    0,

    course_matrix.to_numpy().max() * 1.25
)

ax.set_title("Cross-Course Performance by Held-Out Course")

ax.legend(fontsize=8)

ax.grid(

    axis="y",

    alpha=0.2
)

fig.tight_layout()

save_publication_figure(

    fig,

    "Figure_08_Course_Level_Performance.png"
)

