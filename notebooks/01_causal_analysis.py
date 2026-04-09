"""
Simplified Causal Inference for Climate Risk Assessment
========================================================
A beginner-friendly pipeline that uses DoWhy + causal-learn to:
  1. Load & clean weather data
  2. Discover causal structure (PC algorithm)
  3. Define a manual causal DAG
  4. Estimate the Average Treatment Effect (ATE) of Humidity on Rainfall
  5. Validate with refutation tests

Requirements:
    pip install -r requirements.txt

Dataset:
    Place 'weatherAUS.csv' in the data/ folder, or run:
    python data/download_data.py

Author: Climate Causal AI Project
"""

import warnings
warnings.filterwarnings("ignore")

import os
import sys

# Fix Windows console encoding — DoWhy prints Unicode math symbols internally
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (works without display)
import matplotlib.pyplot as plt

from dowhy import CausalModel
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.GraphUtils import GraphUtils

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "weatherAUS.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Variables of interest
COLUMNS = [
    "MaxTemp", "MinTemp", "Rainfall", "Humidity3pm",
    "Pressure9am", "WindGustSpeed", "Cloud3pm", "Sunshine",
]

# Causal question
TREATMENT = "Humidity3pm"
OUTCOME = "Rainfall"
SAMPLE_SIZE = 5000  # Subsample for speed; set to None for full data


def banner(step_num, title):
    """Print a formatted step banner."""
    print(f"\n{'=' * 65}")
    print(f"  STEP {step_num}: {title}")
    print(f"{'=' * 65}\n")


# ===================================================================
# STEP 1: Load & Clean Data
# ===================================================================
def load_and_clean_data(path, columns, sample_size=None):
    """Load the CSV, select columns, drop NaN, and optionally subsample."""
    banner(1, "Loading and Cleaning Data")

    if not os.path.exists(path):
        print(f"[ERROR] Dataset not found at: {path}")
        print("   Run 'python data/download_data.py' first to get the data.")
        sys.exit(1)

    df = pd.read_csv(path)

    # If all our columns exist, select them; otherwise use what's available
    available = [c for c in columns if c in df.columns]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        print(f"[WARN] Columns not in dataset (skipped): {missing}")
    df = df[available]

    # Drop rows with missing values
    before = len(df)
    df = df.dropna().reset_index(drop=True)
    print(f"Rows loaded:  {before:,}")
    print(f"After dropna: {len(df):,}  (dropped {before - len(df):,} rows)")

    # Subsample for faster computation
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        print(f"Subsampled:   {len(df):,} rows (for speed)")

    print(f"\nColumns: {list(df.columns)}")
    print(f"\n{df.describe().round(2)}\n")
    return df


# ===================================================================
# STEP 2: Causal Discovery (PC Algorithm)
# ===================================================================
def run_causal_discovery(df):
    """Use the PC algorithm to discover a causal skeleton from data."""
    banner(2, "Causal Discovery (PC Algorithm)")

    data_array = df.to_numpy().astype(float)
    labels = df.columns.tolist()

    print("Running the PC algorithm (alpha=0.05)...")
    print("This performs conditional independence tests to find causal edges.\n")

    cg = pc(data_array, alpha=0.05, indep_test="fisherz")

    # Save the discovered graph as an image
    try:
        pyd = GraphUtils.to_pydot(cg.G, labels=labels)
        graph_path = os.path.join(OUTPUT_DIR, "causal_graph_discovered.png")
        pyd.write_png(graph_path)
        print(f"[SAVED] Discovered graph saved to: {graph_path}")
    except Exception as e:
        print(f"[WARN] Could not save graph image (Graphviz not installed?): {e}")
        print("   The analysis will continue without the graph image.")

    # Print discovered edges
    print("\nDiscovered causal edges:")
    print("-" * 40)
    nodes = cg.G.get_nodes()
    edge_count = 0
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            edge = cg.G.get_edge(nodes[i], nodes[j])
            if edge is not None:
                e1 = edge.get_endpoint1()
                e2 = edge.get_endpoint2()
                # Determine arrow direction
                if hasattr(e1, 'name') and hasattr(e2, 'name'):
                    arrow = " --- "
                    if e2.name == "ARROW":
                        arrow = " --> "
                    elif e1.name == "ARROW":
                        arrow = " <-- "
                else:
                    arrow = " --- "
                print(f"  {labels[i]}{arrow}{labels[j]}")
                edge_count += 1
    print(f"\nTotal edges discovered: {edge_count}")
    return cg


# ===================================================================
# STEP 3: Define Manual Causal DAG
# ===================================================================
def get_causal_dag():
    """
    Return a DOT-format causal DAG based on meteorological domain knowledge.

    The DAG encodes these causal assumptions:
      - Sunshine heats the air -> Temperature rises
      - Temperature affects moisture levels -> Humidity
      - Low atmospheric Pressure -> stronger Wind gusts
      - Pressure also affects Humidity (weather systems)
      - Humidity drives Cloud formation
      - Humidity, Clouds, Wind, and Pressure all contribute to Rainfall
    """
    banner(3, "Defining Manual Causal DAG")

    causal_graph = """
    digraph {
        Sunshine -> MaxTemp;
        Sunshine -> MinTemp;
        MaxTemp -> Humidity3pm;
        MinTemp -> Humidity3pm;
        Pressure9am -> Humidity3pm;
        Pressure9am -> WindGustSpeed;
        Humidity3pm -> Cloud3pm;
        Humidity3pm -> Rainfall;
        Cloud3pm -> Rainfall;
        WindGustSpeed -> Rainfall;
        Pressure9am -> Rainfall;
    }
    """

    assumptions = [
        ("Sunshine", "->", "MaxTemp, MinTemp", "Solar radiation heats the air"),
        ("MaxTemp, MinTemp", "->", "Humidity3pm", "Temperature governs evaporation"),
        ("Pressure9am", "->", "Humidity3pm", "Pressure systems carry moisture"),
        ("Pressure9am", "->", "WindGustSpeed", "Pressure gradients drive wind"),
        ("Humidity3pm", "->", "Cloud3pm", "Moisture condenses into clouds"),
        ("Humidity3pm", "->", "Rainfall", "** THE CAUSAL LINK WE'RE TESTING **"),
        ("Cloud3pm", "->", "Rainfall", "Clouds produce precipitation"),
        ("WindGustSpeed", "->", "Rainfall", "Wind transports weather systems"),
        ("Pressure9am", "->", "Rainfall", "Low pressure = storm conditions"),
    ]

    print("Causal assumptions encoded in the DAG:\n")
    print(f"  {'Cause':<22} {'':^3} {'Effect':<18} {'Reasoning'}")
    print(f"  {'-' * 22} {'':^3} {'-' * 18} {'-' * 40}")
    for cause, arrow, effect, reason in assumptions:
        print(f"  {cause:<22} {arrow:^3} {effect:<18} {reason}")

    print(f"\n  DAG definition (DOT format):")
    for line in causal_graph.strip().split("\n"):
        line = line.strip()
        if line and not line.startswith("digraph") and line != "}":
            print(f"    {line}")

    return causal_graph


# ===================================================================
# STEP 4: Estimate the Average Treatment Effect (ATE)
# ===================================================================
def estimate_ate(df, causal_graph, treatment, outcome):
    """
    Use DoWhy's 4-step framework:
      Model -> Identify -> Estimate -> Return
    """
    banner(4, f"Estimating ATE ({treatment} -> {outcome})")

    print(f"  Treatment (cause):  {treatment}")
    print(f"  Outcome (effect):   {outcome}")
    print(f"  Method:             Backdoor / Linear Regression")
    print(f"  Sample size:        {len(df):,}\n")

    # --- 4a: MODEL ---
    print("  [4a] Creating CausalModel with DAG...")
    model = CausalModel(
        data=df,
        treatment=treatment,
        outcome=outcome,
        graph=causal_graph,
    )

    # Save the model's DAG visualization
    try:
        model.view_model()
        # DoWhy saves to causal_model.png by default
        dag_src = "causal_model.png"
        dag_dst = os.path.join(OUTPUT_DIR, "causal_dag_manual.png")
        if os.path.exists(dag_src):
            os.replace(dag_src, dag_dst)
            print(f"  [SAVED] DAG image saved to: {dag_dst}")
    except Exception:
        pass  # Visualization is optional

    # --- 4b: IDENTIFY ---
    print("  [4b] Identifying causal estimand (backdoor criterion)...")
    identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
    print(f"\n{identified_estimand}")

    # --- 4c: ESTIMATE ---
    print("  [4c] Estimating effect with linear regression...\n")
    estimate = model.estimate_effect(
        identified_estimand,
        method_name="backdoor.linear_regression",
        confidence_intervals=True,
        test_significance=True,
    )

    print("-" * 50)
    print("  >>> AVERAGE TREATMENT EFFECT (ATE) RESULT")
    print("─" * 50)
    print(f"  Treatment:   {treatment}")
    print(f"  Outcome:     {outcome}")
    print(f"  ATE:         {estimate.value:.6f}")
    print(f"")
    print(f"  Interpretation:")
    print(f"    A 1-unit (1%) increase in {treatment}")
    print(f"    causes a {estimate.value:.4f} mm change in {outcome}.")
    if estimate.value > 0:
        print(f"    -> Higher humidity INCREASES rainfall [YES]")
    else:
        print(f"    -> Higher humidity DECREASES rainfall")
    print("-" * 50)

    return model, identified_estimand, estimate


# ===================================================================
# STEP 5: Refutation Tests
# ===================================================================
def run_refutation_tests(model, identified_estimand, estimate):
    """Run refutation tests to validate the causal estimate."""
    banner(5, "Refutation Tests (Robustness Checks)")

    original_ate = estimate.value
    results = {}

    # ---- Test 1: Random Common Cause ----
    print("+---------------------------------------------------+")
    print("|  Test 1: Random Common Cause Refuter              |")
    print("|  (Adding a random noise confounder)               |")
    print("|  Expected: ATE should NOT change significantly    |")
    print("+---------------------------------------------------+\n")

    ref1 = model.refute_estimate(
        identified_estimand,
        estimate,
        method_name="random_common_cause",
        random_seed=42,
    )
    print(ref1)
    results["random_common_cause"] = ref1

    # ---- Test 2: Placebo Treatment ----
    print("\n+---------------------------------------------------+")
    print("|  Test 2: Placebo Treatment Refuter                |")
    print("|  (Replacing treatment with random noise)          |")
    print("|  Expected: ATE should drop to ~0                  |")
    print("+---------------------------------------------------+\n")

    ref2 = model.refute_estimate(
        identified_estimand,
        estimate,
        method_name="placebo_treatment_refuter",
        placebo_type="permute",
        random_seed=42,
    )
    print(ref2)
    results["placebo_treatment"] = ref2

    # ---- Test 3: Data Subset ----
    print("\n+---------------------------------------------------+")
    print("|  Test 3: Data Subset Refuter                      |")
    print("|  (Re-estimating on 80% of data)                   |")
    print("|  Expected: ATE should remain stable               |")
    print("+---------------------------------------------------+\n")

    ref3 = model.refute_estimate(
        identified_estimand,
        estimate,
        method_name="data_subset_refuter",
        subset_fraction=0.8,
        random_seed=42,
    )
    print(ref3)
    results["data_subset"] = ref3

    # ---- Summary ----
    print("\n" + "=" * 55)
    print("  REFUTATION SUMMARY")
    print("=" * 55)
    print(f"  Original ATE: {original_ate:.6f}\n")
    print(f"  {'Test':<28} {'Result':<12} {'Status'}")
    print(f"  {'-' * 28} {'-' * 12} {'-' * 10}")

    for name, ref in results.items():
        new_effect = ref.new_effect if hasattr(ref, "new_effect") else None
        if new_effect is not None:
            if name == "placebo_treatment":
                # For placebo: effect should be near 0
                status = "[PASS]" if abs(new_effect) < abs(original_ate) * 0.3 else "[FAIL]"
            else:
                # For others: effect should be close to original
                change_pct = abs(original_ate - new_effect) / abs(original_ate) * 100 if original_ate != 0 else 0
                if change_pct < 5:
                    status = "[PASS]"
                elif change_pct < 15:
                    status = "[MARGINAL]"
                else:
                    status = "[FAIL]"
            print(f"  {name:<28} {new_effect:<12.6f} {status}")
        else:
            print(f"  {name:<28} {'N/A':<12} {'-'}")

    print("=" * 55)
    return results


# ===================================================================
# STEP 6: Save Results & Visualizations
# ===================================================================
def save_results(df, estimate, refutation_results):
    """Save a summary report and a correlation heatmap."""
    banner(6, "Saving Results & Visualizations")

    # ---- Save text report ----
    report_path = os.path.join(OUTPUT_DIR, "results.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Climate Causal Inference - Results Summary\n")
        f.write("=" * 55 + "\n\n")
        f.write(f"Dataset:    weatherAUS.csv\n")
        f.write(f"Samples:    {len(df):,}\n")
        f.write(f"Treatment:  {TREATMENT}\n")
        f.write(f"Outcome:    {OUTCOME}\n\n")
        f.write(f"ATE ({TREATMENT} -> {OUTCOME}): {estimate.value:.6f}\n")
        f.write(f"Interpretation: A 1% increase in {TREATMENT} causes\n")
        f.write(f"  a {estimate.value:.4f} mm change in {OUTCOME}.\n\n")
        f.write("Refutation Tests:\n")
        f.write("-" * 40 + "\n")
        for name, ref in refutation_results.items():
            f.write(f"\n{name}:\n{ref}\n")
    print(f"[SAVED] Report saved to: {report_path}")

    # ---- Save correlation heatmap ----
    try:
        fig, ax = plt.subplots(figsize=(10, 8))
        corr = df.corr()
        cmap = plt.cm.RdBu_r
        im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=10)
        ax.set_yticklabels(corr.columns, fontsize=10)

        # Add correlation values
        for i in range(len(corr)):
            for j in range(len(corr)):
                val = corr.iloc[i, j]
                color = "white" if abs(val) > 0.5 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=9, color=color, fontweight="bold")

        plt.colorbar(im, ax=ax, label="Pearson Correlation", shrink=0.8)
        ax.set_title("Weather Variable Correlations", fontsize=14, fontweight="bold", pad=15)
        fig.tight_layout()
        heatmap_path = os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
        fig.savefig(heatmap_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] Heatmap saved to: {heatmap_path}")
    except Exception as e:
        print(f"[WARN] Could not save heatmap: {e}")

    # ---- Save variable distributions ----
    try:
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.flatten()
        for i, col in enumerate(df.columns[:8]):
            ax = axes[i]
            ax.hist(df[col], bins=40, color="#4A90D9", edgecolor="white", alpha=0.85)
            ax.set_title(col, fontsize=11, fontweight="bold")
            ax.set_ylabel("Count", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        fig.suptitle("Variable Distributions", fontsize=14, fontweight="bold", y=1.02)
        fig.tight_layout()
        dist_path = os.path.join(OUTPUT_DIR, "variable_distributions.png")
        fig.savefig(dist_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] Distributions saved to: {dist_path}")
    except Exception as e:
        print(f"[WARN] Could not save distributions: {e}")


# ===================================================================
# MAIN
# ===================================================================
def main():
    print("\n" + "+" + "=" * 63 + "+")
    print("|  SIMPLIFIED CAUSAL INFERENCE FOR CLIMATE RISK ASSESSMENT      |")
    print("|  Using DoWhy + causal-learn | CPU-only | Beginner-friendly    |")
    print("+" + "=" * 63 + "+")

    # Step 1
    df = load_and_clean_data(DATA_PATH, COLUMNS, SAMPLE_SIZE)

    # Step 2
    run_causal_discovery(df)

    # Step 3
    causal_graph = get_causal_dag()

    # Step 4
    model, identified_estimand, estimate = estimate_ate(
        df, causal_graph, TREATMENT, OUTCOME
    )

    # Step 5
    refutation_results = run_refutation_tests(model, identified_estimand, estimate)

    # Step 6
    save_results(df, estimate, refutation_results)

    # Final summary
    print("\n" + "+" + "=" * 63 + "+")
    print("|  ANALYSIS COMPLETE!                                          |")
    print("+" + "=" * 63 + "+")
    print(f"|  ATE ({TREATMENT} -> {OUTCOME}):  {estimate.value:.6f}".ljust(65) + "|")
    print(f"|  Check the 'outputs/' folder for results and visualizations.".ljust(65) + "|")
    print("+" + "=" * 63 + "+\n")


if __name__ == "__main__":
    main()
