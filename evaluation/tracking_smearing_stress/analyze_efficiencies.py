"""Calculate tracking-smearing efficiency and migration changes."""
import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import uproot

REPO_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_DIR))

from analysis.categorization import (
    TAG_INDEX, _assign_tag_indices, _pair_labels, _pair_lookup, compute_epsilons_and_rhos,
)
from analysis.eventselection import get_selection_mask, get_variable_names, load_eventselection
from analysis.objectselection import apply_objectselection, load_objectselection
from analysis.thrust import add_thrust_variables


OUT = None
SAMPLE_LABEL = "full-sample"
STRENGTHS = [0, 100, 200, 300]
DISPLAY_STRENGTHS = [100, 200, 300]
TAGS = ["Q", "S", "L", "C", "X"]
FLAVOR_LABELS = {"b": "b", "c": "c", "x": "uds"}
SMEARING_PARAMETERS = {
    0: {"label": "Nominal", "sip2d_scale": 1.0, "sip2d_core": 0.0, "sip2d_tail_fraction": 0.0, "sip2d_tail_width": 0.0,
        "sip3d_scale": 1.0, "sip3d_core": 0.0, "sip3d_tail_fraction": 0.0, "sip3d_tail_width": 0.0,
        "dxy_gaussian": 0.0, "dxy_core": 0.0, "dxy_tail_fraction": 0.0, "dxy_tail_width": 0.0,
        "dz_gaussian": 0.0, "dz_core": 0.0, "dz_tail_fraction": 0.0, "dz_tail_width": 0.0},
    100: {"label": "Standard", "sip2d_scale": 1.02, "sip2d_core": 0.15, "sip2d_tail_fraction": 0.005, "sip2d_tail_width": 5.0,
          "sip3d_scale": 1.08, "sip3d_core": 0.0, "sip3d_tail_fraction": 0.015, "sip3d_tail_width": 2.0,
          "dxy_gaussian": 0.001, "dxy_core": 0.00025, "dxy_tail_fraction": 0.0025, "dxy_tail_width": 0.005,
          "dz_gaussian": 0.00125, "dz_core": 0.001, "dz_tail_fraction": 0.015, "dz_tail_width": 0.0125},
    200: {"label": "Double width", "sip2d_scale": 1.04, "sip2d_core": 0.30, "sip2d_tail_fraction": 0.005, "sip2d_tail_width": 10.0,
          "sip3d_scale": 1.16, "sip3d_core": 0.0, "sip3d_tail_fraction": 0.015, "sip3d_tail_width": 4.0,
          "dxy_gaussian": 0.002, "dxy_core": 0.0005, "dxy_tail_fraction": 0.0025, "dxy_tail_width": 0.010,
          "dz_gaussian": 0.0025, "dz_core": 0.002, "dz_tail_fraction": 0.015, "dz_tail_width": 0.025},
    300: {"label": "Triple width", "sip2d_scale": 1.06, "sip2d_core": 0.45, "sip2d_tail_fraction": 0.005, "sip2d_tail_width": 15.0,
          "sip3d_scale": 1.24, "sip3d_core": 0.0, "sip3d_tail_fraction": 0.015, "sip3d_tail_width": 6.0,
          "dxy_gaussian": 0.003, "dxy_core": 0.00075, "dxy_tail_fraction": 0.0025, "dxy_tail_width": 0.015,
          "dz_gaussian": 0.00375, "dz_core": 0.003, "dz_tail_fraction": 0.015, "dz_tail_width": 0.0375},
}
DOUBLE_TAGS = [
    ("QQ", "Q,Q"), ("SS", "S,S"), ("LL", "L,L"), ("CC", "C,C"), ("XX", "X,X"),
    ("QS", "Q,S"), ("LQ", "Q,L"), ("CQ", "Q,C"), ("QX", "Q,X"),
    ("LS", "S,L"), ("CS", "S,C"), ("SX", "S,X"),
    ("CL", "L,C"), ("LX", "L,X"), ("CX", "X,C"),
]


def compact_smearing_label(strength):
    parameters = SMEARING_PARAMETERS[strength]
    if strength == 0:
        return "Nominal"
    return (
        f'{parameters["label"]}\n'
        f'SIP2D x{parameters["sip2d_scale"]:.2f}, SIP3D x{parameters["sip3d_scale"]:.2f}\n'
        f'dxy sigmaG={parameters["dxy_gaussian"]:.5f}, dz sigmaG={parameters["dz_gaussian"]:.5f}'
    )


def migration_smearing_label(strength):
    parameters = SMEARING_PARAMETERS[strength]
    if strength == 0:
        return "Nominal"
    return (
        f'{parameters["label"]}\n'
        f'SIP scales {parameters["sip2d_scale"]:.2f}/{parameters["sip3d_scale"]:.2f}\n'
        f'dxy/dz sigmaG {parameters["dxy_gaussian"]:.5f}/{parameters["dz_gaussian"]:.5f}'
    )


def file_index(path):
    return int(path.stem.rsplit("_", 1)[-1])


def read_pickle(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def find_score_file(directory, index):
    direct = directory / f"output_qqb_{index}.pkl"
    if direct.exists():
        return direct
    matches = sorted(directory.glob(f"*output_qqb_{index}.pkl"))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        return direct
    raise ValueError(f"Multiple score files match output_qqb_{index}.pkl in {directory}")


def read_selected_arrays(args):
    """Apply the Rb object/event selections (analysis/selections) and keep 2-jet events."""
    objectselection = load_objectselection(args.objectselection)
    eventselection = load_eventselection(args.eventselection, nexpect=1)
    eventselection = list(eventselection.values())[0]

    pieces = {strength: {"B": [], "C": []} for strength in STRENGTHS}
    gen_pieces = []
    audits = []
    root_files = sorted(args.mc_dir.glob("output_qqb_*.root"), key=file_index)
    if args.limit_files is not None:
        root_files = root_files[:args.limit_files]
    if not root_files:
        raise FileNotFoundError(f"No output_qqb_*.root files found in {args.mc_dir}")
    branches = sorted(set(
        get_variable_names(objectselection[0]) + get_variable_names(eventselection)
        + ["genEventType", "JetsConstituents_px", "JetsConstituents_py", "JetsConstituents_pz"]
    ) - {"Event_costhrust"})
    for number, root_path in enumerate(root_files, 1):
        index = file_index(root_path)
        score_paths = {0: find_score_file(args.nominal_score_dir, index)}
        score_paths.update({
            strength: find_score_file(args.stress_score_dir / f"{strength:03d}pct", index)
            for strength in [100, 200, 300]
        })
        missing = [path for path in score_paths.values() if not path.exists()]
        if missing:
            raise FileNotFoundError("Missing full-stress input:\n" + "\n".join(map(str, missing)))
        with uproot.open(root_path) as handle:
            events = handle[args.tree].arrays(branches)
        initial = len(events)
        events = add_thrust_variables(events)
        for strength, score_path in score_paths.items():
            scores = read_pickle(score_path)
            for short in ["B", "C"]:
                values = scores[f"Jets_score_is{short}"]
                if not ak.all(ak.num(values) == ak.num(events.Jets_pt)):
                    raise ValueError(f"Score alignment mismatch: {score_path}")
                # Jets_* name so the object selection is applied to the scores too
                events = ak.with_field(events, values, f"Jets_{strength}_{short}")
        events = apply_objectselection(events, *objectselection)
        events = events[get_selection_mask(events, eventselection)]
        baseline = len(events)
        events = events[ak.num(events.Jets_pt) == 2]
        gen_pieces.append(ak.to_numpy(events.genEventType))
        for strength in STRENGTHS:
            pieces[strength]["B"].append(ak.to_numpy(events[f"Jets_{strength}_B"]))
            pieces[strength]["C"].append(ak.to_numpy(events[f"Jets_{strength}_C"]))
        audits.append({
            "file_index": index, "initial_events": initial,
            "baseline_events": baseline, "exactly_two_events": len(events),
        })
        print(f"Loaded {number}/{len(root_files)} files", flush=True)

    arrays = {"gen": np.concatenate(gen_pieces)}
    for strength in STRENGTHS:
        arrays[strength] = (
            np.concatenate(pieces[strength]["B"]),
            np.concatenate(pieces[strength]["C"]),
        )
    return arrays, audits


def efficiency_tables(arrays):
    """Efficiencies, pair probabilities and rhos per strength, as in the Rb analysis."""
    tables = {}
    for strength in STRENGTHS:
        b_score, c_score = arrays[strength]
        events = ak.Array({
            "Jets_score_isB": b_score, "Jets_score_isC": c_score, "genEventType": arrays["gen"],
        })
        eps, pair_prob, rho, counts, *_ = compute_epsilons_and_rhos(
            events, n_bootstrap=0, verbose=False, optimize=False,
        )
        tables[strength] = {"eps": eps, "pair_prob": pair_prob, "rho": rho, "counts": counts}
    return tables


def flavor_masks(gen):
    return {"b": gen == 5, "c": gen == 4, "x": (gen != 5) & (gen != 4)}


def calculate_single(arrays, tables):
    rows, migrations = [], []
    tags_by_strength = {
        strength: _assign_tag_indices(*arrays[strength]) for strength in STRENGTHS
    }
    nominal = tables[0]
    for flavor, mask in flavor_masks(arrays["gen"]).items():
        nominal_tags = tags_by_strength[0][mask]
        for strength in STRENGTHS:
            table = tables[strength]
            tags = tags_by_strength[strength][mask]
            accepted = int(table["counts"]["n_events"][flavor])
            migrations.append({
                "flavor": FLAVOR_LABELS[flavor],
                "smearing_strength_percent": strength,
                "selected_events": len(tags),
                "accepted_events_no_uu": accepted,
                "uu_events_omitted": len(tags) - accepted,
                "jets_changing_tag": int(np.sum(tags != nominal_tags)),
                "jet_tag_migration_percent": 100.0 * float(np.mean(tags != nominal_tags)),
            })
            for tag in TAGS:
                efficiency = table["eps"][flavor][tag]
                nominal_efficiency = nominal["eps"][flavor][tag]
                rows.append({
                    "flavor": FLAVOR_LABELS[flavor],
                    "tag": tag,
                    "smearing_strength_percent": strength,
                    "tagged_jet_count": int(table["counts"]["jet_tag_counts"][flavor][tag]),
                    "jet_denominator_no_uu": int(table["counts"]["n_jets"][flavor]),
                    "efficiency": efficiency,
                    "nominal_count": int(nominal["counts"]["jet_tag_counts"][flavor][tag]),
                    "nominal_efficiency": nominal_efficiency,
                    "relative_shift_percent": (
                        100.0 * (efficiency - nominal_efficiency) / nominal_efficiency
                        if nominal_efficiency else float("nan")
                    ),
                })
    return rows, migrations


def calculate_double(arrays, tables):
    pair_lookup = _pair_lookup(tuple(TAG_INDEX), _pair_labels())
    pairs_by_strength = {}
    for strength in STRENGTHS:
        tags = _assign_tag_indices(*arrays[strength])
        pairs_by_strength[strength] = pair_lookup[tags[:, 0], tags[:, 1]]
    nominal = tables[0]
    rows, migrations = [], []
    for flavor, mask in flavor_masks(arrays["gen"]).items():
        nominal_pairs = pairs_by_strength[0][mask]
        for strength in STRENGTHS:
            table = tables[strength]
            pairs = pairs_by_strength[strength][mask]
            denominator = int(table["counts"]["n_events"][flavor])
            migrations.append({
                "flavor": FLAVOR_LABELS[flavor],
                "smearing_strength_percent": strength,
                "selected_events": len(pairs),
                "tagged_events": denominator,
                "untagged_uu_events_omitted": len(pairs) - denominator,
                "events_changing_category": int(np.sum(pairs != nominal_pairs)),
                "category_migration_percent_all_events": (
                    100.0 * float(np.mean(pairs != nominal_pairs))
                ),
            })
            for pair, label in DOUBLE_TAGS:
                efficiency = table["pair_prob"][flavor][pair]
                nominal_efficiency = nominal["pair_prob"][flavor][pair]
                rows.append({
                    "flavor": FLAVOR_LABELS[flavor],
                    "pair": pair,
                    "display_label": label,
                    "smearing_strength_percent": strength,
                    "count": int(table["counts"]["pair_counts"][flavor][pair]),
                    "tagged_event_denominator": denominator,
                    "efficiency": efficiency,
                    "nominal_count": int(nominal["counts"]["pair_counts"][flavor][pair]),
                    "nominal_efficiency": nominal_efficiency,
                    "relative_shift_percent": (
                        100.0 * (efficiency - nominal_efficiency) / nominal_efficiency
                        if nominal_efficiency else float("nan")
                    ),
                })
    return rows, migrations


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_efficiency_json(name, tables):
    """Efficiency (relative) and rho (absolute) shifts per strength for the Rb analysis."""
    nominal = tables[0]
    shifts, rho_shifts = {}, {}
    for strength in DISPLAY_STRENGTHS:
        table = tables[strength]
        for flavor in FLAVOR_LABELS:
            for tag in TAGS:
                value, nom = table["eps"][flavor][tag], nominal["eps"][flavor][tag]
                shifts.setdefault(str(strength), {}).setdefault(flavor, {})[tag] = {
                    "nominal": nom,
                    "varied": value,
                    "relative_shift": (value - nom) / nom if nom else None,
                }
            for pair, _ in DOUBLE_TAGS:
                value, nom = table["rho"][flavor][pair], nominal["rho"][flavor][pair]
                rho_shifts.setdefault(str(strength), {}).setdefault(flavor, {})[pair] = {
                    "nominal": nom,
                    "varied": value,
                    "absolute_shift": value - nom if value is not None and nom is not None else None,
                }
    output = {
        "description": "Single-jet tag efficiencies and hemisphere correlations after "
                       "tracking smearing, keyed by smearing strength [%] -> flavor -> tag/pair.",
        "smearing_parameters": {str(k): v for k, v in SMEARING_PARAMETERS.items() if k != 0},
        "shifts": shifts,
        "rho_shifts": rho_shifts,
    }
    with (OUT / name).open("w") as handle:
        json.dump(output, handle, indent=2)


def parameter_rows():
    rows = []
    for strength in STRENGTHS:
        row = {"variation_code": strength, **SMEARING_PARAMETERS[strength]}
        rows.append(row)
    return rows


def make_parameter_table():
    cells = []
    for strength in STRENGTHS:
        p = SMEARING_PARAMETERS[strength]
        if strength == 0:
            cells.append(["Nominal", "none", "none", "none", "none"])
            continue
        cells.append([
            p["label"],
            f'scale={p["sip2d_scale"]:.2f}; core={p["sip2d_core"]:.2f}\ntail={100*p["sip2d_tail_fraction"]:.2f}% x {p["sip2d_tail_width"]:g}',
            f'scale={p["sip3d_scale"]:.2f}; core={p["sip3d_core"]:.2f}\ntail={100*p["sip3d_tail_fraction"]:.2f}% x {p["sip3d_tail_width"]:g}',
            f'sigmaG={p["dxy_gaussian"]:.5f}; core={p["dxy_core"]:.5f}\ntail={100*p["dxy_tail_fraction"]:.2f}% x {p["dxy_tail_width"]:.5f}',
            f'sigmaG={p["dz_gaussian"]:.5f}; core={p["dz_core"]:.5f}\ntail={100*p["dz_tail_fraction"]:.2f}% x {p["dz_tail_width"]:.5f}',
        ])
    fig, axis = plt.subplots(figsize=(17.5, 3.8))
    axis.axis("off")
    axis.set_title("Tracking-smearing parameters used in the stress test", fontsize=13, pad=12)
    table = axis.table(cellText=cells, colLabels=["Variation", "SIP2D", "SIP3D", "dxy", "dz"],
                       cellLoc="center", colWidths=[0.10, 0.225, 0.225, 0.225, 0.225],
                       bbox=[0.0, 0.02, 1.0, 0.84])
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#c8d0d8")
        cell.set_facecolor("#e6eef5" if row == 0 else "#f6f7f8" if row % 2 == 0 else "white")
    fig.savefig(OUT / "smearing_parameter_table.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def make_heatmaps(rows, key, categories, flavor_names, prefix):
    for flavor in flavor_names:
        lookup = {
            (row[key], row["smearing_strength_percent"]): row
            for row in rows if row["flavor"] == flavor
        }
        values = np.array([
            [lookup[(category, strength)]["relative_shift_percent"] for category, _ in categories]
            for strength in DISPLAY_STRENGTHS
        ])
        nominal_counts = np.array([
            lookup[(category, 0)]["nominal_count"] for category, _ in categories
        ])
        display = values.copy()
        display[:, nominal_counts < 20] = np.nan
        finite = np.abs(display[np.isfinite(display)])
        color_limit = max(0.5, min(20.0, float(np.percentile(finite, 90))))
        width = 7.4 if prefix == "single_tag" else 12
        fig, axis = plt.subplots(figsize=(width + 2.2, 5.3), layout="constrained")
        color_map = plt.get_cmap("RdBu_r").copy()
        color_map.set_bad("#dddddd")
        image = axis.imshow(display, aspect="auto", cmap=color_map,
                            vmin=-color_limit, vmax=color_limit)
        axis.set_xticks(np.arange(len(categories)), [label for _, label in categories], rotation=0)
        axis.set_yticks(np.arange(len(DISPLAY_STRENGTHS)),
                        [compact_smearing_label(strength) for strength in DISPLAY_STRENGTHS])
        axis.set_xlabel("Single-jet tag" if prefix == "single_tag" else "Double-tag category")
        axis.set_ylabel("Applied tracking variation")
        axis.set_title(f"{flavor}: {prefix.replace('_', '-')} efficiency change")
        for row_index in range(len(DISPLAY_STRENGTHS)):
            for column_index in range(len(categories)):
                value = display[row_index, column_index]
                label = "<20" if nominal_counts[column_index] < 20 else (
                    "n/a" if not np.isfinite(value) else f"{value:+.2f}%"
                )
                axis.text(column_index, row_index, label, ha="center", va="center", fontsize=7.5,
                          color="white" if np.isfinite(value)
                          and abs(value) > 0.65 * color_limit else "black")
        fig.colorbar(image, ax=axis, label="100 x (efficiency / nominal - 1) [%]")
        fig.savefig(OUT / f"{flavor}_{prefix}_full_stress_heatmap.png", dpi=190)
        plt.close(fig)


def make_migration_plot(single_rows, double_rows):
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.8), layout="constrained")
    colors = {"b": "#8e44ad", "c": "#5b5bd6", "uds": "#168aad"}
    for flavor in ["b", "c", "uds"]:
        single = [row for row in single_rows if row["flavor"] == flavor]
        double = [row for row in double_rows if row["flavor"] == flavor]
        axes[0].plot(np.arange(len(single)),
                     [row["jet_tag_migration_percent"] for row in single],
                     marker="o", label=flavor, color=colors[flavor])
        axes[1].plot(np.arange(len(double)),
                     [row["category_migration_percent_all_events"] for row in double],
                     marker="o", label=flavor, color=colors[flavor])
    for axis, title, ylabel in [
        (axes[0], "Single-tag migration", "Jets changing tag [%]"),
        (axes[1], "Double-tag migration", "Events changing category [%]"),
    ]:
        axis.axvline(1, color="gray", linestyle=":", linewidth=1, label="standard parameters")
        axis.set_xticks(np.arange(len(STRENGTHS)),
                        [migration_smearing_label(strength) for strength in STRENGTHS])
        axis.tick_params(axis="x", labelsize=8)
        axis.set_xlabel("Applied tracking variation")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(alpha=0.2)
        axis.legend()
    fig.suptitle(f"{SAMPLE_LABEL.capitalize()} tracking-smearing stress test")
    fig.savefig(OUT / "full_sample_migration_vs_smearing_strength.png", dpi=190)
    plt.close(fig)


def main():
    global OUT, SAMPLE_LABEL
    parser = argparse.ArgumentParser(
        description="Calculate tag efficiencies after tracking smearing."
    )
    parser.add_argument("--mc-dir", type=Path, required=True,
                        help="Directory containing output_qqb_*.root")
    parser.add_argument("--nominal-score-dir", type=Path, required=True,
                        help="Directory containing nominal MC score files")
    parser.add_argument("--stress-score-dir", type=Path, required=True,
                        help="Directory containing 100pct, 200pct, and 300pct folders")
    parser.add_argument("--objectselection", type=Path,
                        default=REPO_DIR / "analysis/selections/selection_jets.json",
                        help="Jet selection used by the Rb analysis")
    parser.add_argument("--eventselection", type=Path,
                        default=REPO_DIR / "analysis/selections/selection.json",
                        help="Event selection used by the Rb analysis")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Directory for CSV tables and plots")
    parser.add_argument("--tree", default="events",
                        help="ROOT tree name; default: events")
    parser.add_argument("--limit-files", type=int, default=None,
                        help="Optional smoke-test limit; omit for the full sample")
    parser.add_argument("--make-heatmaps", action="store_true",
                        help="Also create single- and double-tag heatmaps")
    args = parser.parse_args()
    OUT = args.output_dir
    SAMPLE_LABEL = (
        f"{args.limit_files}-file preview" if args.limit_files else "full-sample"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    arrays, audits = read_selected_arrays(args)
    tables = efficiency_tables(arrays)
    single, single_migration = calculate_single(arrays, tables)
    double, double_migration = calculate_double(arrays, tables)
    write_csv("selection_audit_by_file.csv", audits)
    write_csv("single_tag_efficiency_stress_scan.csv", single)
    write_efficiency_json("tracking_efficiency_shifts.json", tables)
    write_csv("single_tag_migration_stress_scan.csv", single_migration)
    write_csv("double_tag_efficiency_stress_scan.csv", double)
    write_csv("double_tag_migration_stress_scan.csv", double_migration)
    write_csv("smearing_parameter_values.csv", parameter_rows())
    make_parameter_table()
    if args.make_heatmaps:
        flavors = ["b", "c", "uds"]
        make_heatmaps(
            single, "tag", [(tag, tag) for tag in TAGS], flavors, "single_tag"
        )
        make_heatmaps(double, "pair", DOUBLE_TAGS, flavors, "double_tag")
    make_migration_plot(single_migration, double_migration)
    total_initial = sum(row["initial_events"] for row in audits)
    total_baseline = sum(row["baseline_events"] for row in audits)
    total_exact = sum(row["exactly_two_events"] for row in audits)
    heatmap_status = "created" if args.make_heatmaps else "disabled"
    (OUT / "README.md").write_text(
        f"# {SAMPLE_LABEL.capitalize()} tracking-smearing stress test\n\n"
        f"This analysis uses {len(audits)} MC files and the corrected Rb selection.\n\n"
        "- Variations: nominal, standard, double-width, and triple-width.\n"
        "- Exact SIP2D, SIP3D, dxy, and dz values are in smearing_parameter_values.csv.\n"
        "- UU events are excluded from the efficiency denominators.\n"
        f"- Heatmaps: {heatmap_status}.\n"
        "- U-containing categories are omitted from the reported tables.\n"
        f"- Selection audit: initial={total_initial}, baseline={total_baseline}, exactly_two={total_exact}.\n",
        encoding="utf-8",
    )
    print(f"Complete: initial={total_initial}, baseline={total_baseline}, exactly_two={total_exact}")
    for label, rows in [("single", single_migration), ("double", double_migration)]:
        print(label)
        for row in rows:
            if row["smearing_strength_percent"] in [100, 200, 300]:
                print(row)


if __name__ == "__main__":
    main()
