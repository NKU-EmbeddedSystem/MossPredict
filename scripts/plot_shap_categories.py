"""Plot normalized SHAP contributions for eight descriptor categories in Figure 6.

Ligand electronegativity is included in the "Other descriptors" category.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT / "data/features/figure6_inputs"
OUT = REPO_ROOT / "results/figure6"
PREFIX = "uma_noDFT_fig6_stacked_eight_categories"

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 26,
        "axes.labelsize": 26,
        "xtick.labelsize": 26,
        "ytick.labelsize": 26,
        "axes.linewidth": 1.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
        "savefig.dpi": 400,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

PAPER_BLUE_EDGE = "#6f7fb1"
PAPER_RED = "#f59790"
PAPER_TAUPE = "#b59b7c"
PAPER_MAUVE = "#c9a7be"
PAPER_GREEN = "#b7d6a3"
PAPER_PEACH = "#e6ad83"
PAPER_GRAY = "#b8b8b8"
PAPER_OTHER = "#f6eac5"

# Reserve blue for the shared relative Fe-L signal; use warm/neutral colors elsewhere.
CATEGORIES = {
    "RELATIVE_FE_L_BOND_LENGTH": ("Relative Fe–L bond length", PAPER_BLUE_EDGE),
    "oxidation_state": ("Fe oxidation state", PAPER_RED),
    "spin_per_fe": ("Fe spin state", PAPER_GREEN),
    "mbparam_is": ("Experimental IS", PAPER_MAUVE),
    "coord_atom_counts": ("Donor-atom composition", PAPER_PEACH),
    "soap_pca": ("SOAP fingerprint", PAPER_GRAY),
    "OTHER_COORDINATION_GEOMETRY": ("Other coordination geometry", PAPER_TAUPE),
    "OTHER_SMALL_DESCRIPTORS": ("Other descriptors", PAPER_OTHER),
}


def category_for(group: str) -> str:
    """Map displayed groups, including electronegativity in Other descriptors."""
    if group in CATEGORIES:
        return group
    if (group in {"coordination_sphericity", "coordination_shell_volume"}
            or group.startswith(("rmsd_", "cshm_", "csm_"))
            or (group.startswith("coord_bond_") and group.endswith("_distance"))):
        return "OTHER_COORDINATION_GEOMETRY"
    return "OTHER_SMALL_DESCRIPTORS"


def is_relative(group: str) -> bool:
    return group.startswith("coord_bond_deviation")


def load_uma_rows(root: Path) -> pd.DataFrame:
    files = [
        ("IS", root / "IS" / "UMA.npz"),
        ("QS", root / "QS" / "UMA.npz"),
        ("OS", root / "OS" / "UMA.npz"),
        ("SP", root / "SP" / "UMA_even.npz"),
        ("SP", root / "SP" / "UMA_odd.npz"),
        ("SPFE", root / "SPFE" / "UMA.npz"),
    ]

    rows = []
    for task, path in files:
        z = np.load(path, allow_pickle=False)
        names = [str(x) for x in z["group_names"]]
        shap_values = z["group_shap_values"]
        if shap_values.ndim == 2:
            contexts = [("reg", shap_values)]
        else:
            contexts = [(str(c), shap_values[:, :, i]) for i, c in enumerate(z["class_names"])]

        for cls, arr in contexts:
            imp = np.abs(arr).mean(axis=0)
            total = imp.sum() + 1e-12
            for name, value in zip(names, imp):
                stack_group = "RELATIVE_FE_L_BOND_LENGTH" if is_relative(name) else name
                rows.append(
                    {
                        "task": task,
                        "class": cls,
                        "raw_group": name,
                        "stack_group": stack_group,
                        "norm": value / total,
                    }
                )
    return pd.DataFrame(rows)


def make_plot(root: Path = ROOT, output_dir: Path = OUT) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_uma_rows(root)

    # Sum only relative Fe-L descriptors within each task/class. All other descriptors
    # remain individual groups. SP even/odd are merged by averaging all SP class contexts.
    context_stack = df.groupby(["task", "class", "stack_group"], as_index=False)["norm"].sum()
    stack_avg = context_stack.groupby(["task", "stack_group"], as_index=False)["norm"].mean()

    tasks = ["IS", "QS", "OS", "SPFE", "SP"]
    task_labels = ["IS", "QS", "Ox. State", "Fe Spin", "Mol. Spin"]
    max_by_group = stack_avg.groupby("stack_group")["norm"].max().sort_values(ascending=False)

    selected = ["RELATIVE_FE_L_BOND_LENGTH"]
    for group, value in max_by_group.items():
        if group != "RELATIVE_FE_L_BOND_LENGTH" and value >= 0.035:
            selected.append(group)

    selected_set = set(selected)
    stack_avg["original_display_group"] = stack_avg["stack_group"].where(
        stack_avg["stack_group"].isin(selected_set), "OTHER_SMALL_DESCRIPTORS")
    stack_avg["group"] = stack_avg["original_display_group"].map(category_for)
    stack_avg["label"] = stack_avg["group"].map(lambda group: CATEGORIES[group][0])
    stack_avg.to_csv(output_dir / f"{PREFIX}_mapping.csv", index=False, encoding="utf-8-sig")
    plot_df = stack_avg.groupby(["task", "group"], as_index=False)["norm"].sum()
    order = list(CATEGORIES)
    values = plot_df.pivot(index="task", columns="group", values="norm").reindex(
        index=tasks, columns=order).fillna(0)
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("Category contributions must sum to one for each task")
    values.rename(columns={group: info[0] for group, info in CATEGORIES.items()}).to_csv(
        output_dir / f"{PREFIX}_values.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(12, 12))
    x = np.arange(len(tasks))
    bottom = np.zeros(len(tasks))

    for group in order:
        vals = values[group].to_numpy()

        ax.bar(
            x,
            vals,
            width=0.50,
            bottom=bottom,
            color=CATEGORIES[group][1],
            edgecolor="white",
            linewidth=0.35,
            label=CATEGORIES[group][0],
        )
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(task_labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean normalized SHAP contribution", fontsize=26, labelpad=12)
    ax.grid(axis="y", color="#DDD7CF", linewidth=0.6, alpha=0.65)
    ax.set_axisbelow(True)

    handles, labs = ax.get_legend_handles_labels()
    fig.subplots_adjust(left=0.14, right=0.98, top=0.96, bottom=0.28)
    axes_position = ax.get_position()
    legend_center = axes_position.x0 + axes_position.width / 2
    fig.legend(
        handles,
        labs,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(legend_center, 0.025),
        frameon=False,
        fontsize=23,
        columnspacing=3.0,
        handlelength=1.3,
        handletextpad=0.55,
    )

    # Include the legend within the square canvas in every exported format.
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(output_dir / f"{PREFIX}.{ext}")
    plt.close(fig)

    pd.DataFrame(
        {
            "group": order,
            "label": [CATEGORIES[g][0] for g in order],
            "color": [CATEGORIES[g][1] for g in order],
        }
    ).to_csv(output_dir / f"{PREFIX}_legend.csv", index=False, encoding="utf-8-sig")
    print(f"Saved PNG/PDF/SVG and values/mapping/legend CSVs to {output_dir}")
    print(f"Categories: {len(order)}; normalized totals: {values.sum(axis=1).to_dict()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    make_plot(args.input_dir, args.output_dir)
