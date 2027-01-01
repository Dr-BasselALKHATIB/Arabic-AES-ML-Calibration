"""
Reconstruct the 28 RARL features from stored model outputs.

No LLM inference, GPU, or human grading features are required.
The original rubric parser and feature formulas are preserved.
"""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


EPS = 1e-8
ATOL = 1e-8

RUBRIC_MAX = {
    "Q1": [1, 1, 2, 1],
    "Q2": [2, 2, 1],
    "Q3": [2.5, 2.5],
    "Q4": [3, 4, 3],
    "Q5": [4, 3, 3],
    "Q6": [3, 2]
}

RUBRIC_FEATURES = [
    "Zero_Rubric_Ratio",
    "Full_Rubric_Ratio",
    "Partial_Rubric_Ratio",
    "Rubric_Score_Std",
    "Min_Rubric_Score",
    "Max_Rubric_Score",
    "Arithmetic_Error"
]

PARSER_FEATURES = [
    "Qwen_Score"
] + RUBRIC_FEATURES

DIFFERENCE_FEATURES = [
    f"Model_Difference_{col}"
    for col in RUBRIC_FEATURES
    if col != "Arithmetic_Error"
]

FEATURES = (
    [
        "Qwen_Score",
        "ASL_Score",
        "Ensemble_Score"
    ]
    + RUBRIC_FEATURES
    + [f"ASL_{col}" for col in RUBRIC_FEATURES]
    + [
        "Model_Score_Disagreement",
        "Model_Score_Signed_Difference"
    ]
    + DIFFERENCE_FEATURES
    + [
        "Potential Mark",
        "Word_Count",
        "Character_Count"
    ]
)

assert len(FEATURES) == 28
assert len(set(FEATURES)) == 28


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


# Original parser:
# Arabic_AES_Final_Research.ipynb, cell index 7.

def parse_grade(text, qid):

    s = re.sub(
        r'^```(?:json)?\s*',
        '',
        text.strip(),
        flags=re.I
    )

    s = re.sub(
        r'\s*```$',
        '',
        s
    ).strip()

    try:

        obj = json.loads(s)

        strict = True

    except json.JSONDecodeError:

        obj, _ = json.JSONDecoder().raw_decode(
            s[s.index('{'):]
        )

        strict = False

    maxima = np.array(
        RUBRIC_MAX[qid],
        float
    )

    keys = [
        f'R{i+1}'
        for i in range(len(maxima))
    ]

    assert set(obj['rubric_scores']) == set(keys)

    values = [
        obj['rubric_scores'][k]
        for k in keys
    ]

    total = obj['total_score']

    assert all(
        type(x) in (int, float)
        and math.isfinite(x)
        for x in values + [total]
    )

    scores = np.array(values, float)

    assert (
        (scores >= 0)
        & (scores <= maxima)
    ).all()

    z = scores / maxima

    zero = np.isclose(
        z, 0, atol=EPS, rtol=0
    )

    full = np.isclose(
        z, 1, atol=EPS, rtol=0
    )

    score = scores.sum() / maxima.sum()

    err = int(
        abs(total - scores.sum()) > 1e-6
    )

    features = dict(zip(
        PARSER_FEATURES,
        [
            score,
            zero.mean(),
            full.mean(),
            (~(zero | full)).mean(),
            z.std(),
            z.min(),
            z.max(),
            err
        ]
    ))

    return features, strict


def read_csv(path):

    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        float_precision="round_trip"
    )


def reconstruct_model(
    checkpoint,
    target,
    model_name
):

    assert checkpoint["Response_ID"].is_unique

    assert target["Response_ID"].is_unique

    assert set(target["Response_ID"]).issubset(
        set(checkpoint["Response_ID"])
    )

    aligned = (
        checkpoint
        .set_index("Response_ID")
        .loc[target["Response_ID"]]
        .reset_index()
    )

    assert aligned["Response_ID"].tolist() == (
        target["Response_ID"].tolist()
    )

    assert aligned["Valid"].eq(True).all()

    rows = []

    strict_results = []

    for text, qid in zip(
        aligned["Final"],
        target["Question_ID"]
    ):

        features, strict = parse_grade(
            text,
            qid
        )

        rows.append(features)

        strict_results.append(strict)

    reconstructed = pd.DataFrame(rows)

    # Validate parser against the original checkpoint.
    for col in PARSER_FEATURES:

        np.testing.assert_allclose(
            reconstructed[col],
            aligned[col],
            atol=ATOL,
            rtol=0,
            err_msg=f"{model_name}: {col}"
        )

    np.testing.assert_allclose(
        reconstructed["Qwen_Score"],
        aligned["Score"],
        atol=ATOL,
        rtol=0
    )

    assert np.array_equal(
        np.asarray(strict_results),
        aligned["Strict_JSON"].to_numpy()
    )

    reconstructed.insert(
        0,
        "Response_ID",
        aligned["Response_ID"]
    )

    if model_name == "ASL":

        rename_map = {
            col: f"ASL_{col}"
            for col in RUBRIC_FEATURES
        }

        rename_map["Qwen_Score"] = "ASL_Score"

        reconstructed = reconstructed.rename(
            columns=rename_map
        )

    return reconstructed


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        required=True
    )

    parser.add_argument(
        "--qwen",
        required=True
    )

    parser.add_argument(
        "--asl",
        required=True
    )

    parser.add_argument(
        "--essays",
        required=True
    )

    parser.add_argument(
        "--rubrics",
        required=True
    )

    parser.add_argument(
        "--output",
        required=True
    )

    args = parser.parse_args()

    output = Path(args.output)

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    target = read_csv(args.target)

    qwen = read_csv(args.qwen)

    asl = read_csv(args.asl)

    essays = read_csv(args.essays)

    rubrics = read_csv(args.rubrics)

    essays.columns = essays.columns.str.strip()

    rubrics.columns = rubrics.columns.str.strip()

    print("=" * 70)
    print("RARL — NUMERICAL FEATURE RECONSTRUCTION")
    print("=" * 70)

    print("Target responses:", len(target))
    print("Original Qwen responses:", len(qwen))
    print("Original ASL responses:", len(asl))
    print("Original essays:", len(essays))

    assert len(target) == 1356
    assert len(qwen) == 1380
    assert len(asl) == 1380
    assert len(essays) == 2046

    assert target["Response_ID"].is_unique

    # Original response identity convention.
    essays["Response_ID"] = [
        f"AR_{i:04d}"
        for i in range(len(essays))
    ]

    aligned_essays = (
        essays
        .set_index("Response_ID")
        .loc[target["Response_ID"]]
        .reset_index()
    )

    assert aligned_essays["Response_ID"].tolist() == (
        target["Response_ID"].tolist()
    )

    assert aligned_essays["Question_ID"].tolist() == (
        target["Question_ID"].tolist()
    )

    assert aligned_essays["Essay"].notna().all()

    assert aligned_essays["Essay"].astype(str).tolist() == (
        target["Essay"].astype(str).tolist()
    )

    print("Original response identity: PASS")
    print("Original question identity: PASS")
    print("Original essay text identity: PASS")

    # Reconstruct both model feature groups.

    q_features = reconstruct_model(
        qwen,
        target,
        "Qwen"
    )

    print("Qwen JSON parser reconstruction: PASS")

    a_features = reconstruct_model(
        asl,
        target,
        "ASL"
    )

    print("ASL JSON parser reconstruction: PASS")

    rebuilt = q_features.merge(
        a_features,
        on="Response_ID",
        validate="one_to_one"
    )

    assert rebuilt["Response_ID"].tolist() == (
        target["Response_ID"].tolist()
    )

    # Original cross-model feature formulas.

    rebuilt["Ensemble_Score"] = (
        rebuilt["Qwen_Score"]
        + rebuilt["ASL_Score"]
    ) / 2

    rebuilt["Model_Score_Disagreement"] = abs(
        rebuilt["Qwen_Score"]
        - rebuilt["ASL_Score"]
    )

    rebuilt["Model_Score_Signed_Difference"] = (
        rebuilt["Qwen_Score"]
        - rebuilt["ASL_Score"]
    )

    for col in RUBRIC_FEATURES:

        if col == "Arithmetic_Error":
            continue

        rebuilt[f"Model_Difference_{col}"] = abs(
            rebuilt[col]
            - rebuilt[f"ASL_{col}"]
        )

    # Original question maximum marks.

    assert rubrics["Question ID"].is_unique

    potential_marks = rubrics.set_index(
        "Question ID"
    )["Potential Mark"]

    rebuilt["Potential Mark"] = (
        aligned_essays["Question_ID"]
        .map(potential_marks)
        .astype(float)
    )

    expected_maxima = (
        aligned_essays["Question_ID"]
        .map({
            qid: sum(weights)
            for qid, weights in RUBRIC_MAX.items()
        })
    )

    np.testing.assert_allclose(
        rebuilt["Potential Mark"],
        expected_maxima,
        atol=ATOL,
        rtol=0
    )

    # Original response text features.

    rebuilt["Word_Count"] = (
        aligned_essays["Essay"]
        .astype(str)
        .str.split()
        .str.len()
    )

    rebuilt["Character_Count"] = (
        aligned_essays["Essay"]
        .astype(str)
        .str.len()
    )

    rebuilt = rebuilt[
        ["Response_ID"] + FEATURES
    ]

    assert rebuilt.shape == (1356, 29)

    assert np.isfinite(
        rebuilt[FEATURES].to_numpy(dtype=float)
    ).all()

    # Compare every reconstructed value with the
    # dataset actually used in the RARL experiments.

    reports = []

    mismatches = []

    for feature in FEATURES:

        expected = target[feature].to_numpy(
            dtype=float
        )

        observed = rebuilt[feature].to_numpy(
            dtype=float
        )

        errors = np.abs(
            expected - observed
        )

        matches = np.isclose(
            expected,
            observed,
            atol=ATOL,
            rtol=0
        )

        reports.append({
            "Feature": feature,
            "Values_Checked": len(matches),
            "Matched": int(matches.sum()),
            "Mismatched": int((~matches).sum()),
            "Maximum_Absolute_Difference": float(
                errors.max()
            ),
            "Mean_Absolute_Difference": float(
                errors.mean()
            ),
            "Status": (
                "PASS"
                if matches.all()
                else "FAIL"
            )
        })

        for i in np.flatnonzero(~matches):

            mismatches.append({
                "Response_ID": target.iloc[i]["Response_ID"],
                "Feature": feature,
                "Expected": expected[i],
                "Reconstructed": observed[i],
                "Absolute_Difference": errors[i]
            })

    report = pd.DataFrame(reports)

    mismatch_report = pd.DataFrame(
        mismatches,
        columns=[
            "Response_ID",
            "Feature",
            "Expected",
            "Reconstructed",
            "Absolute_Difference"
        ]
    )

    report.to_csv(
        output / "Feature_Reconstruction_Report.csv",
        index=False
    )

    mismatch_report.to_csv(
        output / "Feature_Reconstruction_Mismatches.csv",
        index=False
    )

    rebuilt.to_csv(
        output / "Reconstructed_Features.csv",
        index=False,
        float_format="%.17g"
    )

    total_checked = int(
        report["Values_Checked"].sum()
    )

    total_matched = int(
        report["Matched"].sum()
    )

    total_mismatched = int(
        report["Mismatched"].sum()
    )

    status = (
        "PASS"
        if total_mismatched == 0
        else "FAIL"
    )

    # Record actual model identities from checkpoints.

    model_metadata = {}

    for name, frame in [
        ("Qwen", qwen),
        ("ASL", asl)
    ]:

        model_metadata[name] = {
            "models": sorted(
                frame["Model"].astype(str).unique()
            ),
            "revisions": sorted(
                frame["Revision"].astype(str).unique()
            ),
            "signature_count": int(
                frame["Signature"].nunique()
            ),
            "valid_responses": int(
                frame["Valid"].eq(True).sum()
            )
        }

    manifest = {
        "step": "15.2.C",
        "status": status,
        "responses": len(target),
        "features": len(FEATURES),
        "values_checked": total_checked,
        "values_matched": total_matched,
        "values_mismatched": total_mismatched,
        "absolute_tolerance": ATOL,
        "relative_tolerance": 0,
        "maximum_absolute_difference": float(
            report["Maximum_Absolute_Difference"].max()
        ),
        "source_sha256": {
            "target": sha256(args.target),
            "qwen": sha256(args.qwen),
            "asl": sha256(args.asl),
            "essays": sha256(args.essays),
            "rubrics": sha256(args.rubrics),
            "rebuild_script": sha256(__file__)
        },
        "model_metadata": model_metadata,
        "new_llm_calls": 0,
        "gpu_required": False,
        "outputs": {
            filename: sha256(output / filename)
            for filename in [
                "Feature_Reconstruction_Report.csv",
                "Feature_Reconstruction_Mismatches.csv",
                "Reconstructed_Features.csv"
            ]
        }
    }

    (
        output / "Feature_Reconstruction_Manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nFEATURE RECONSTRUCTION REPORT")
    print("-" * 70)

    print(
        report[
            [
                "Feature",
                "Values_Checked",
                "Mismatched",
                "Maximum_Absolute_Difference",
                "Status"
            ]
        ].to_string(index=False)
    )

    print("\nMODEL PROVENANCE")

    print(
        json.dumps(
            model_metadata,
            indent=4
        )
    )

    print("\n" + "=" * 70)

    print("STEP 15.2.C — NUMERICAL RECONSTRUCTION")

    print("=" * 70)

    print("Responses:", len(target))
    print("Features:", len(FEATURES))
    print("Values checked:", total_checked)
    print("Values matched:", total_matched)
    print("Values mismatched:", total_mismatched)

    print(
        "Maximum absolute difference:",
        manifest["maximum_absolute_difference"]
    )

    print("Numerical reconstruction:", status)
    print("New LLM calls: 0")
    print("GPU required: False")
    print("Audit directory:", output)

    print("=" * 70)

    assert total_checked == 37968

    assert total_mismatched == 0, (
        "Feature mismatches detected. "
        "Inspect the saved mismatch report."
    )


if __name__ == "__main__":
    main()
