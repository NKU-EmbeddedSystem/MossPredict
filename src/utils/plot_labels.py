"""Publication-style labels for feature and feature-group names."""

from __future__ import annotations

import re


_STAT_LABELS = {
    "mean": "Mean",
    "max": "Max.",
    "min": "Min.",
    "std": "Std.",
    "sum": "Sum",
    "count": "Count",
    "missing": "Missing",
}


FEATURE_LABELS = {
    "RELATIVE_FE_L_BOND_LENGTH": "Relative Fe-L Bond Length",
    "OTHER_SMALL_DESCRIPTORS": "Other Descriptors",
    "cshm_all": "Coord. Geometry CShM",
    "rmsd_all": "Coord. Geometry RMSD",
    "cn_sigma_pi_total": "Sigma/Pi Coord. Numbers",
    "sigma_cn": "Sigma Coord. Number",
    "pi_cn": "Pi Coord. Number",
    "total_cn": "Total Coord. Number",
    "coord_atom_counts": "Donor-Atom Composition",
    "coord_bond_count": "Fe-L Bond Count",
    "coord_bond_min_distance": "Min. Fe-L Bond Length",
    "coord_bond_mean_distance": "Mean Fe-L Bond Length",
    "coord_bond_max_distance": "Max. Fe-L Bond Length",
    "coord_bond_std_distance": "Std. Fe-L Bond Length",
    "coord_bond_deviation_pct_min": "Min. Relative Fe-L Bond Length",
    "coord_bond_deviation_pct_mean": "Mean Relative Fe-L Bond Length",
    "coord_bond_deviation_pct_max": "Max. Relative Fe-L Bond Length",
    "coord_bond_deviation_pct_std": "Std. Relative Fe-L Bond Length",
    "coordination_sphericity": "Coord. Sphere Sphericity",
    "coordination_atom_sphericity": "Coord. Sphere Sphericity",
    "coordination_shell_volume": "Coord. Sphere Volume",
    "coord_charge_max": "Max. Donor-Atom Charge",
    "coord_charge_min": "Min. Donor-Atom Charge",
    "coord_charge_mean": "Mean Donor-Atom Charge",
    "coord_charge_std": "Std. Donor-Atom Charge",
    "coord_charge_range": "Donor-Atom Charge Range",
    "csm_symmetry": "Coord. Geometry CSM",
    "mbparam_is": "Exp. IS",
    "mbparam_qs": "Exp. QS",
    "mbparam_IS": "Exp. IS",
    "mbparam_QS": "Exp. QS",
    "spin_per_fe": "Fe Spin State",
    "spin": "Molecular Spin State",
    "oxidation_state": "Fe Oxidation State",
    "spin_oxidation_SP": "Molecular Spin State",
    "spin_oxidation_SPFE": "Fe Spin State",
    "spin_oxidation_OS": "Fe Oxidation State",
    "soap_pca": "SOAP Fingerprint",
    "dft_efg": "DFT Electric Field Gradient",
    "dft_rho0": "DFT Electron Density at Fe Nucleus",
    "dft_vxx": "DFT EFG Vxx",
    "dft_vyy": "DFT EFG Vyy",
    "dft_vzz": "DFT EFG Vzz",
    "dft_e2qq": "DFT Quadrupole Coupling Constant",
    "uma_efg": "UMA Electric Field Gradient",
    "uma_rho0": "UMA Electron Density at Fe Nucleus",
    "uma_vxx": "UMA EFG Vxx",
    "uma_vyy": "UMA EFG Vyy",
    "uma_vzz": "UMA EFG Vzz",
    "uma_e2qq": "UMA Quadrupole Coupling Constant",
    "dipole_fe_only": "Fe-Centered Dipole Moment",
    "dipole_fe_coord": "Fe-Coord. Dipole Moment",
    "dipole_molecule": "Molecular Dipole Moment",
    "dipole_ligand_only": "Ligand Dipole Moment",
    "quadrupole_fe_only": "Fe-Centered Quadrupole Moment",
    "quadrupole_fe_coord": "Fe-Coord. Quadrupole Moment",
    "quadrupole_ligand_only": "Ligand Quadrupole Moment",
    "quadrupole_molecule": "Molecular Quadrupole Moment",
    "octupole_fe_only": "Fe-Centered Octupole Moment",
    "octupole_fe_coord": "Fe-Coord. Octupole Moment",
    "octupole_ligand_only": "Ligand Octupole Moment",
    "octupole_molecule": "Molecular Octupole Moment",
    "mpi": "Molecular Polarity Index",
    "mpi_eV": "Molecular Polarity Index",
    "mpi_kcal_mol": "Molecular Polarity Index",
    "esp_overall_avg": "Mean Molecular ESP",
    "esp_overall_variance": "Molecular ESP Variance",
    "esp_positive_avg": "Mean Molecular Positive ESP",
    "esp_positive_variance": "Molecular Positive ESP Variance",
    "esp_maxima_distance": "Molecular ESP Maxima Distances",
    "esp_minima_distance": "Molecular ESP Minima Distances",
    "esp_negative_avg": "Mean Molecular Negative ESP",
    "esp_negative_variance": "Molecular Negative ESP Variance",
    "esp_charge_balance": "ESP Charge Balance",
    "esp_maxima_points": "ESP Maxima",
    "esp_minima_points": "ESP Minima",
    "esp_extrema_angle": "ESP Extrema Angle",
    "esp_coord_maxima": "Coord. Sphere ESP Maxima",
    "esp_coord_minima": "Coord. Sphere ESP Minima",
    "esp_coord_maxima_distance": "Coord. Sphere ESP Maxima Distances",
    "esp_coord_minima_distance": "Coord. Sphere ESP Minima Distances",
    "esp_coord_positive_avg": "Mean Positive Coord. Sphere ESP",
    "esp_coord_negative_avg": "Mean Negative Coord. Sphere ESP",
    "esp_coord_negative_variance": "Coord. Sphere Negative ESP Variance",
    "esp_coord_overall_avg": "Mean Coord. Sphere ESP",
    "esp_coord_overall_variance": "Coord. Sphere ESP Variance",
    "esp_coord_positive_variance": "Coord. Sphere Positive ESP Variance",
    "esp_coord_extrema_angle": "Coord. Sphere ESP Extrema Angle",
    "negative_avg_au": "Mean Molecular Negative ESP",
    "negative_avg_kcal_mol": "Mean Molecular Negative ESP",
    "coord_overall_average_au": "Mean Coord. Sphere ESP",
    "coord_overall_variance_au2": "Coord. Sphere ESP Variance",
    "coord_positive_variance_au2": "Coord. Sphere Positive ESP Variance",
    "coord_negative_variance_au2": "Coord. Sphere Negative ESP Variance",
    "basin_minima_values": "Basin-Minimum ESP Values",
    "basin_minima_distances": "Basin-Minimum Distances",
}


_GEOMETRY_LABELS = {
    "linear": "Linear",
    "bent": "Bent",
    "trigonal_planar": "Trigonal Planar",
    "t_shape": "T-Shape",
    "trigonal_pyramidal": "Trigonal Pyramidal",
    "tetrahedral": "Tetrahedral",
    "square_planar": "Square Planar",
    "seesaw": "Seesaw",
    "trigonal_bipyramidal": "Trigonal Bipyramidal",
    "square_pyramidal": "Square Pyramidal",
    "pentagonal_planar": "Pentagonal Planar",
    "octahedral": "Octahedral",
    "pentagonal_pyramidal": "Pentagonal Pyramidal",
    "trigonal_prismatic": "Trigonal Prismatic",
    "pentagonal_bipyramidal": "Pentagonal Bipyramidal",
    "square_antiprismatic": "Square Antiprismatic",
    "tricapped_trigonal_prismatic": "Tricapped Trigonal Prismatic",
}


def _pretty_en_label(name: str) -> str | None:
    match = re.fullmatch(
        r"en_(pauling|allen|ghosh|gunnarsson|gunnarsson_lundqvist|miedema|robles|robles_bartolotti)_"
        r"(mean|max|min|std|sum|count|missing)",
        name,
    )
    if match is None:
        return None

    source, stat = match.groups()
    source_label = {
        "pauling": "Pauling",
        "allen": "Allen",
        "ghosh": "Ghosh",
        "gunnarsson": "Gunnarsson",
        "gunnarsson_lundqvist": "Gunnarsson",
        "miedema": "Miedema",
        "robles": "Robles",
        "robles_bartolotti": "Robles",
    }[source]
    if stat == "missing":
        return f"{source_label} EN Miss"
    if stat == "count":
        return f"{source_label} EN Count"
    return f"{_STAT_LABELS[stat]} {source_label} EN"


def _pretty_coord_atom_label(name: str) -> str | None:
    match = re.fullmatch(r"coord_([a-z]+)", name)
    if match is None:
        return None

    atom = match.group(1)
    atom_labels = {
        "n": "N",
        "c": "C",
        "o": "O",
        "p": "P",
        "s": "S",
        "h": "H",
        "si": "Si",
        "te": "Te",
        "se": "Se",
        "as": "As",
        "b": "B",
        "metal": "Metal",
        "halogen": "Halogen",
    }
    if atom not in atom_labels:
        return None
    return f"{atom_labels[atom]}-Donor Count"


def _pretty_geometry_label(name: str) -> str | None:
    for prefix, label in (("cshm_", "CShM"), ("csm_", "CShM"), ("rmsd_", "RMSD")):
        if name.startswith(prefix):
            geometry = name.removeprefix(prefix)
            if geometry in _GEOMETRY_LABELS:
                return f"{_GEOMETRY_LABELS[geometry]} {label}"
    return None


def _pretty_csm_label(name: str) -> str | None:
    match = re.fullmatch(r"csm_(c2|c4|c6|ci)", name)
    if match is None:
        return None

    symmetry = match.group(1).upper()
    if symmetry == "CI":
        symmetry = "Ci"
    return f"{symmetry} Continuous Symmetry Measure"


def _pretty_soap_label(name: str) -> str | None:
    match = re.fullmatch(r"soapv2_(\d+)", name)
    if match is None:
        return None

    return f"SOAP PC {int(match.group(1)) + 1}"


def _pretty_esp_extrema_label(name: str) -> str | None:
    match = re.fullmatch(r"(coord_)?(maxima|minima)_p(\d+)_(dist|value|x|y|z)", name)
    if match is None:
        return None

    coord_prefix, kind, index, quantity = match.groups()
    scope = "Coord. Sphere " if coord_prefix else ""
    kind_label = "Maximum" if kind == "maxima" else "Minimum"
    quantity_label = {
        "dist": "Distance",
        "value": "Value",
        "x": "X Coordinate",
        "y": "Y Coordinate",
        "z": "Z Coordinate",
    }[quantity]
    return f"{scope}ESP {kind_label} {index} {quantity_label}"


def _pretty_multipole_label(name: str) -> str | None:
    match = re.fullmatch(
        r"(fe_only|fe_coord|ligand_only|molecule)_"
        r"(dipole|quadrupole|octupole)_(dipole_|Q_)?(.+)",
        name,
    )
    if match is None:
        return None

    scope, order, _, component = match.groups()
    scope_label = {
        "fe_only": "Fe-Centered",
        "fe_coord": "Fe-Coord.",
        "ligand_only": "Ligand",
        "molecule": "Molecular",
    }[scope]
    order_label = {
        "dipole": "Dipole",
        "quadrupole": "Quadrupole",
        "octupole": "Octupole",
    }[order]
    component = component.replace("_au", "")
    if component in {"x", "y", "z"}:
        component_label = f"{component.upper()} Component"
    elif component == "magnitude":
        component_label = "Magnitude"
    elif component.startswith("2_"):
        q_component = component.removeprefix("2_")
        component_label = (
            "Magnitude" if q_component == "magnitude"
            else f"Q2,{q_component} Component"
        )
    else:
        component_label = component.replace("_", " ").title()
    return f"{scope_label} {order_label} {component_label}"


def pretty_feature_label(name: str) -> str:
    """Return a publication-style label for a raw feature or group name."""
    raw = str(name)

    for resolver in (
        FEATURE_LABELS.get,
        _pretty_en_label,
        _pretty_coord_atom_label,
        _pretty_geometry_label,
        _pretty_csm_label,
        _pretty_soap_label,
        _pretty_esp_extrema_label,
        _pretty_multipole_label,
    ):
        label = resolver(raw)
        if label is not None:
            return label

    if raw.startswith("Sum of ") and raw.endswith(" other features"):
        return raw.replace("other features", "Other Features")

    return raw.replace("_", " ").title()
