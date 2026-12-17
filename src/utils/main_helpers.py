import argparse
import json
from pathlib import Path
from typing import Any, Dict

import yaml


BASE_DIR = Path(__file__).resolve().parents[2]
RESULT_DIR = BASE_DIR / "result"
COORDINATION_EN_SCALE_SUFFIXES = {
    "allen": "Allen",
    "ghosh": "Ghosh",
    "gunnarsson_lundqvist": "GunnarssonLundqvist",
    "miedema": "Miedema",
    "pauling": "Pauling",
    "robles_bartolotti": "RoblesBartolotti",
}
COORDINATION_CHARGE_SCALE_SUFFIXES = {
    "adch": "Adch",
}
COORDINATION_EN_STAT_SUFFIXES = {
    "mean": "Mean",
    "std": "Std",
    "min": "Min",
    "max": "Max",
    "sum": "Sum",
    "count": "Count",
    "missing": "Missing",
    "summary": "Summary",
}
COORDINATION_EN_TYPE_TO_CLASS = {
    f"coordination_en_{scale_key}_{stat_key}": (
        f"CoordinationElectronegativity{scale_suffix}{stat_suffix}"
    )
    for scale_key, scale_suffix in COORDINATION_EN_SCALE_SUFFIXES.items()
    for stat_key, stat_suffix in COORDINATION_EN_STAT_SUFFIXES.items()
}


COORDINATION_EN_PROJECTION_TYPE_TO_CLASS = {
    f"coordination_en_{scale_key}_projection": (
        f"CoordinationElectronegativity{scale_suffix}Projection"
    )
    for scale_key, scale_suffix in COORDINATION_EN_SCALE_SUFFIXES.items()
}
COORDINATION_EN_PROJECTION_2D_TYPE_TO_CLASS = {
    f"coordination_en_{scale_key}_projection_2d": (
        f"CoordinationElectronegativity{scale_suffix}Projection2D"
    )
    for scale_key, scale_suffix in COORDINATION_EN_SCALE_SUFFIXES.items()
}
COORDINATION_CHARGE_PROJECTION_TYPE_TO_CLASS = {
    f"coordination_charge_{scale_key}_projection": (
        f"CoordinationCharge{scale_suffix}Projection"
    )
    for scale_key, scale_suffix in COORDINATION_CHARGE_SCALE_SUFFIXES.items()
}
COORDINATION_CHARGE_PROJECTION_2D_TYPE_TO_CLASS = {
    f"coordination_charge_{scale_key}_projection_2d": (
        f"CoordinationCharge{scale_suffix}Projection2D"
    )
    for scale_key, scale_suffix in COORDINATION_CHARGE_SCALE_SUFFIXES.items()
}
ESP_EXTREMA_PROJECTION_TYPE_TO_CLASS = {
    "esp_maxima_projection_au": "ESPExtremaMaxAuProjection",
    "esp_maxima_projection_ev": "ESPExtremaMaxEVProjection",
    "esp_maxima_projection_kcal": "ESPExtremaMaxKcalProjection",
    "esp_minima_projection_au": "ESPExtremaMinAuProjection",
    "esp_minima_projection_ev": "ESPExtremaMinEVProjection",
    "esp_minima_projection_kcal": "ESPExtremaMinKcalProjection",
}
ESP_EXTREMA_PROJECTION_2D_TYPE_TO_CLASS = {
    "esp_maxima_projection_au_2d": "ESPExtremaMaxAuProjection2D",
    "esp_maxima_projection_ev_2d": "ESPExtremaMaxEVProjection2D",
    "esp_maxima_projection_kcal_2d": "ESPExtremaMaxKcalProjection2D",
    "esp_minima_projection_au_2d": "ESPExtremaMinAuProjection2D",
    "esp_minima_projection_ev_2d": "ESPExtremaMinEVProjection2D",
    "esp_minima_projection_kcal_2d": "ESPExtremaMinKcalProjection2D",
}
ESP_COORD_EXTREMA_PROJECTION_TYPE_TO_CLASS = {
    "esp_coord_maxima_projection": "CoordESPExtremaMaxProjection",
    "esp_coord_minima_projection": "CoordESPExtremaMinProjection",
}
ESP_COORD_EXTREMA_PROJECTION_2D_TYPE_TO_CLASS = {
    "esp_coord_maxima_projection_2d": "CoordESPExtremaMaxProjection2D",
    "esp_coord_minima_projection_2d": "CoordESPExtremaMinProjection2D",
}
BASIN_ATTRACTOR_PROJECTION_TYPE_TO_CLASS = {
    "basin_attractor_projection": "BasinAttractorValueProjection",
}
BASIN_ATTRACTOR_PROJECTION_2D_TYPE_TO_CLASS = {
    "basin_attractor_projection_2d": "BasinAttractorValueProjection2D",
}


def get_feature_type_to_class_name_mapping() -> Dict[str, str]:
    """
    Build a mapping from feature type (as used in YAML config) to the actual
    class name (as used in TaskData.features keys).

    This mapping is derived from the logic in init_feature_extractor().

    Returns:
        Dict mapping type string to class name string
    """
    mapping = {
        # Geometry
        "geometry": "GeometryFeatureExtractor",

        # SOAP
        "soap": "SOAPFeatureExtractor",
        "soapv2": "SOAPV2FeatureExtractor",

        # MBPA
        "mbparam": "MBParamFeatureExtractor",
        "mbparam_is": "MBParamISFeatureExtractor",
        "mbparam_qs": "MBParamQSFeatureExtractor",
        "mbparam_IS": "MBParamISFeatureExtractor",
        "mbparam_QS": "MBParamQSFeatureExtractor",

        # Spin and oxidation state
        "spin_oxidation": "SpinOxidationFeatureExtractor",
        "spin": "SpinFeatureExtractor",
        "spin_per_fe": "SpinPerFeFeatureExtractor",
        "oxidation_state": "OxidationStateFeatureExtractor",
        "complex_charge": "ComplexChargeFeatureExtractor",

        # Distortion
        "distortion_cshm": "CshmFeatureExtractor",
        "distortion_cshm_v2": "CshmFeatureExtractorV2",
        "distortion_rmsd": "RmsdFeatureExtractor",
        "distortion_rmsd_v2": "RmsdFeatureExtractorV2",

        # CSM
        "csm_c2": "CSMC2FeatureExtractor",
        "csm_c4": "CSMC4FeatureExtractor",
        "csm_c6": "CSMC6FeatureExtractor",
        "csm_ci": "CSMCiFeatureExtractor",

        # Coordination
        "coordination_cn": "CoordinationNumberFeatureExtractor",
        "coordination_atoms": "CoordinationAtomFeatureExtractor",
        "coordination_bond_length": "CoordinationBondLengthStatsFeatureExtractor",
        "coordination_bond_deviation": "CoordinationBondDeviationFeatureExtractor",
        "coordination_sphericity": "CoordinationSphericityFeatureExtractor",
        "coordination_shell_volume": "CoordinationShellVolumeFeatureExtractor",

        # Coordination bond length - fine-grained extractors (Group 7.1-7.5)
        "coord_bond_min_distance": "CoordBondMinDistanceFeatureExtractor",
        "coord_bond_max_distance": "CoordBondMaxDistanceFeatureExtractor",
        "coord_bond_mean_distance": "CoordBondMeanDistanceFeatureExtractor",
        "coord_bond_std_distance": "CoordBondStdDistanceFeatureExtractor",
        "coord_bond_count": "CoordBondCountFeatureExtractor",

        # Coordination bond deviation - fine-grained extractors (Group 7.6-7.9)
        "coord_bond_deviation_pct_min": "CoordBondDeviationPctMinFeatureExtractor",
        "coord_bond_deviation_pct_max": "CoordBondDeviationPctMaxFeatureExtractor",
        "coord_bond_deviation_pct_mean": "CoordBondDeviationPctMeanFeatureExtractor",
        "coord_bond_deviation_pct_std": "CoordBondDeviationPctStdFeatureExtractor",

        # Dipole moments
        "fe_only_dipole": "FeOnlyDipoleFeatureExtractor",
        "fe_coord_dipole": "FeCoordDipoleFeatureExtractor",
        "molecule_dipole": "MoleculeDipoleFeatureExtractor",
        "ligand_only_dipole": "LigandOnlyDipoleFeatureExtractor",

        # Quadrupole moments
        "fe_only_quadrupole": "FeOnlyQuadrupoleFeatureExtractor",
        "fe_coord_quadrupole": "FeCoordQuadrupoleFeatureExtractor",
        "molecule_quadrupole": "MoleculeQuadrupoleFeatureExtractor",
        "ligand_only_quadrupole": "LigandOnlyQuadrupoleFeatureExtractor",

        # Octupole moments
        "fe_only_octupole": "FeOnlyOctupoleFeatureExtractor",
        "fe_coord_octupole": "FeCoordOctupoleFeatureExtractor",
        "molecule_octupole": "MoleculeOctupoleFeatureExtractor",
        "ligand_only_octupole": "LigandOnlyOctupoleFeatureExtractor",

        # MPI
        "mpi": "MPIFeatureExtractor",

        # Coordination charge
        "coordination_charge_max": "CoordinationChargeMaxFeatureExtractor",
        "coordination_charge_min": "CoordinationChargeMinFeatureExtractor",
        "coordination_charge_mean": "CoordinationChargeMeanFeatureExtractor",
        "coordination_charge_std": "CoordinationChargeStdFeatureExtractor",
        "coordination_charge_range": "CoordinationChargeRangeFeatureExtractor",

        # Surface ESP
        "overall_esp_avg": "OverallESPAvgFeatureExtractor",
        "overall_esp_variance": "OverallESPVarianceFeatureExtractor",
        "positive_esp_avg": "PositiveESPAvgFeatureExtractor",
        "positive_esp_variance": "PositiveESPVarianceFeatureExtractor",
        "negative_esp_avg": "NegativeESPAvgFeatureExtractor",
        "negative_esp_variance": "NegativeESPVarianceFeatureExtractor",
        "charge_balance": "ChargeBalanceFeatureExtractor",

        # Surface ESP coordination
        "overall_esp_coord_avg": "OverallESPCoordAvgFeatureExtractor",
        "overall_esp_coord_variance": "OverallESPCoordVarianceFeatureExtractor",
        "positive_esp_coord_avg": "PositiveESPCoordAvgFeatureExtractor",
        "positive_esp_coord_variance": "PositiveESPCoordVarianceFeatureExtractor",
        "negative_esp_coord_avg": "NegativeESPCoordAvgFeatureExtractor",
        "negative_esp_coord_variance": "NegativeESPCoordVarianceFeatureExtractor",

        # ESP extrema
        "esp_maxima": "ESPMaximaFeatureExtractor",
        "esp_minima": "ESPMinimaFeatureExtractor",
        "esp_maxima_distance": "ESPMaximaDistanceFeatureExtractor",
        "esp_minima_distance": "ESPMinimaDistanceFeatureExtractor",
        "esp_extrema_angle": "ESPExtremaAngleFeatureExtractor",

        # Basin attractor minima (3D space ESP minima)
        "basin_attractor_minima": "BasinAttractorMinimaFeatureExtractor",
        "basin_attractor_minima_distance": "BasinAttractorMinimaDistanceFeatureExtractor",
        "basin_attractor_projection": "BasinAttractorValueProjection",

        # ESP coordination extrema
        "esp_coord_maxima": "ESPCoordMaximaFeatureExtractor",
        "esp_coord_minima": "ESPCoordMinimaFeatureExtractor",
        "esp_coord_maxima_distance": "ESPCoordMaximaDistanceFeatureExtractor",
        "esp_coord_minima_distance": "ESPCoordMinimaDistanceFeatureExtractor",
        "esp_coord_extrema_angle": "ESPCoordExtremaAngleFeatureExtractor",

        # DFT Mössbauer parameters
        "dft_rho0": "DFTRho0FeatureExtractor",
        "dft_vxx": "DFTVxxFeatureExtractor",
        "dft_vyy": "DFTVyyFeatureExtractor",
        "dft_vzz": "DFTVzzFeatureExtractor",
        "dft_e2qq": "DFTE2qQFeatureExtractor",

        # UMA Mössbauer parameters
        "uma_rho0": "UMARho0FeatureExtractor",
        "uma_vxx": "UMAVxxFeatureExtractor",
        "uma_vyy": "UMAVyyFeatureExtractor",
        "uma_vzz": "UMAVzzFeatureExtractor",
        "uma_e2qq": "UMAE2qQFeatureExtractor",

        # ESP spherical projections
        "esp_maxima_projection_au": "ESPExtremaMaxAuProjection",
        "esp_maxima_projection_ev": "ESPExtremaMaxEVProjection",
        "esp_maxima_projection_kcal": "ESPExtremaMaxKcalProjection",
        "esp_minima_projection_au": "ESPExtremaMinAuProjection",
        "esp_minima_projection_ev": "ESPExtremaMinEVProjection",
        "esp_minima_projection_kcal": "ESPExtremaMinKcalProjection",
        "esp_coord_maxima_projection": "CoordESPExtremaMaxProjection",
        "esp_coord_minima_projection": "CoordESPExtremaMinProjection",
    }
    mapping.update(COORDINATION_EN_TYPE_TO_CLASS)
    mapping.update(COORDINATION_EN_PROJECTION_TYPE_TO_CLASS)
    mapping.update(COORDINATION_EN_PROJECTION_2D_TYPE_TO_CLASS)
    mapping.update(COORDINATION_CHARGE_PROJECTION_TYPE_TO_CLASS)
    mapping.update(COORDINATION_CHARGE_PROJECTION_2D_TYPE_TO_CLASS)
    mapping.update(ESP_COORD_EXTREMA_PROJECTION_TYPE_TO_CLASS)
    mapping.update(ESP_COORD_EXTREMA_PROJECTION_2D_TYPE_TO_CLASS)
    mapping.update(ESP_EXTREMA_PROJECTION_2D_TYPE_TO_CLASS)
    mapping.update(BASIN_ATTRACTOR_PROJECTION_TYPE_TO_CLASS)
    mapping.update(BASIN_ATTRACTOR_PROJECTION_2D_TYPE_TO_CLASS)
    return mapping


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for experiment arguments."""
    parser = argparse.ArgumentParser(
        description="Run Mössbauer ML experiments with a specified YAML config.",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the experiment YAML configuration file.",
    )
    parser.add_argument(
        "--name",
        required=True,
        help="Name of this experiment (will be combined with timestamp for result filename).",
    )
    parser.add_argument(
        "--model-type",
        default=None,
        choices=[
            'rf',
            'adaboost',
            'xgboost',
            'svm',
            'mlp',
            'gb',
            'gradient_boosting',
            'svr',
        ],
        help=(
            "ML model type override for ML tasks. "
            "Classification: rf, adaboost, xgboost, svm, mlp. "
            "Regression: gb/gradient_boosting, rf, adaboost, xgboost, svr, mlp."
        ),
    )
    return parser


class _IncludeLoader(yaml.SafeLoader):
    """YAML loader that supports !include tag for importing external files.

    Syntax:
        field: !include relative/path.yaml          # include entire file
        field: !include relative/path.yaml:key_name  # include a specific key
    """
    pass


def _include_constructor(loader: _IncludeLoader, node: yaml.ScalarNode):
    """Resolve !include tag: load referenced file, optionally extract a key."""
    raw = loader.construct_scalar(node)

    # Split "path:key" if present (only split on the last colon to allow
    # Windows-style paths or colons in directory names, though unlikely)
    if ':' in raw:
        path_part, key_part = raw.rsplit(':', 1)
        # Guard against Windows absolute paths like C:\foo being split
        if key_part and not key_part.startswith(('/', '\\')):
            file_rel, extract_key = path_part, key_part
        else:
            file_rel, extract_key = raw, None
    else:
        file_rel, extract_key = raw, None

    base_dir = Path(loader.name).parent
    include_path = (base_dir / file_rel).resolve()

    with open(include_path, 'r') as f:
        data = yaml.load(f, _IncludeLoader)

    if extract_key is not None:
        if not isinstance(data, dict) or extract_key not in data:
            raise yaml.YAMLError(
                f"!include {raw}: key '{extract_key}' not found in {include_path}"
            )
        return data[extract_key]
    return data


_IncludeLoader.add_constructor('!include', _include_constructor)


def parse_yaml(file_path: str) -> Dict[str, Any]:
    """
    Parse a YAML file and return the data as a dictionary.
    Supports !include tag for importing external YAML files.

    Args:
        file_path (str): Path to the YAML file.

    Returns:
        dict: Parsed data from the YAML file.
    """
    try:
        with open(file_path, "r") as file:
            data = yaml.load(file, _IncludeLoader)
        return data
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return {}
    except yaml.YAMLError as exc:
        print(f"Error parsing YAML file: {exc}")
        return {}


def init_feature_extractor(extractor_config: Dict[str, Any], data_loader):
    """Instantiate a feature extractor based on the config."""
    extractor_type = extractor_config["type"]
    extractor_params = extractor_config.get("params", {})

    if extractor_type == "geometry":
        from src.feature.geometry import GeometryFeatureExtractor

        return GeometryFeatureExtractor(data_loader=data_loader)
    if extractor_type == "soap":
        from src.feature.soap import SOAPFeatureExtractor

        return SOAPFeatureExtractor(
            data_loader=data_loader,
            pca_variance=extractor_params.get("pca_variance", 0.95),
        )
    if extractor_type == "soapv2":
        from src.feature.soapv2 import SOAPV2FeatureExtractor

        return SOAPV2FeatureExtractor(
            data_loader=data_loader,
            pca_variance=extractor_params.get("pca_variance", 0.95),
        )
    if extractor_type == "mbparam":
        from src.feature.mbparam import MBParamFeatureExtractor

        return MBParamFeatureExtractor(data_loader=data_loader)
    if extractor_type in {"mbparam_is", "mbparam_IS"}:
        from src.feature.mbparam import MBParamISFeatureExtractor

        return MBParamISFeatureExtractor(data_loader=data_loader)
    if extractor_type in {"mbparam_qs", "mbparam_QS"}:
        from src.feature.mbparam import MBParamQSFeatureExtractor

        return MBParamQSFeatureExtractor(data_loader=data_loader)
    if extractor_type == "spin_oxidation":
        from src.feature.spin_oxidation import SpinOxidationFeatureExtractor

        return SpinOxidationFeatureExtractor(data_loader=data_loader)
    if extractor_type == "spin":
        from src.feature.spin_oxidation import SpinFeatureExtractor

        return SpinFeatureExtractor(data_loader=data_loader)
    if extractor_type == "spin_per_fe":
        from src.feature.spin_oxidation import SpinPerFeFeatureExtractor

        return SpinPerFeFeatureExtractor(data_loader=data_loader)
    if extractor_type == "oxidation_state":
        from src.feature.spin_oxidation import OxidationStateFeatureExtractor

        return OxidationStateFeatureExtractor(data_loader=data_loader)
    if extractor_type == "complex_charge":
        from src.feature.complex_charge import ComplexChargeFeatureExtractor

        return ComplexChargeFeatureExtractor(
            data_loader=data_loader,
            csv_path=extractor_params.get("csv_path"),
        )
    if extractor_type == "distortion_cshm":
        from src.feature.distortion import CshmFeatureExtractor

        return CshmFeatureExtractor(data_loader=data_loader)
    if extractor_type == "distortion_cshm_v2":
        from src.feature.distortion_v2 import CshmFeatureExtractorV2

        return CshmFeatureExtractorV2(data_loader=data_loader)
    if extractor_type == "distortion_rmsd":
        from src.feature.distortion import RmsdFeatureExtractor

        return RmsdFeatureExtractor(data_loader=data_loader)
    if extractor_type == "distortion_rmsd_v2":
        from src.feature.distortion_v2 import RmsdFeatureExtractorV2

        return RmsdFeatureExtractorV2(data_loader=data_loader)
    if extractor_type == "csm_c2":
        from src.feature.csm import CSMC2FeatureExtractor

        return CSMC2FeatureExtractor(
            data_loader=data_loader,
            csv_path=extractor_params.get("csv_path"),
        )
    if extractor_type == "csm_c4":
        from src.feature.csm import CSMC4FeatureExtractor

        return CSMC4FeatureExtractor(
            data_loader=data_loader,
            csv_path=extractor_params.get("csv_path"),
        )
    if extractor_type == "csm_c6":
        from src.feature.csm import CSMC6FeatureExtractor

        return CSMC6FeatureExtractor(
            data_loader=data_loader,
            csv_path=extractor_params.get("csv_path"),
        )
    if extractor_type == "csm_ci":
        from src.feature.csm import CSMCiFeatureExtractor

        return CSMCiFeatureExtractor(
            data_loader=data_loader,
            csv_path=extractor_params.get("csv_path"),
        )
    if extractor_type == "coordination_cn":
        from src.feature.coordination import CoordinationNumberFeatureExtractor

        return CoordinationNumberFeatureExtractor(data_loader=data_loader)
    if extractor_type == "coordination_atoms":
        from src.feature.coordination import CoordinationAtomFeatureExtractor

        return CoordinationAtomFeatureExtractor(data_loader=data_loader)
    if extractor_type == "coordination_bond_length":
        from src.feature.coordination_bond_length import (
            CoordinationBondLengthStatsFeatureExtractor,
        )

        return CoordinationBondLengthStatsFeatureExtractor(data_loader=data_loader)
    if extractor_type == "coordination_bond_deviation":
        from src.feature.coordination_bond_length import (
            CoordinationBondDeviationFeatureExtractor,
        )

        return CoordinationBondDeviationFeatureExtractor(data_loader=data_loader)

    # Fine-grained coordination bond length extractors (Group 7.1-7.5)
    if extractor_type == "coord_bond_min_distance":
        from src.feature.coordination_bond_length import CoordBondMinDistanceFeatureExtractor
        return CoordBondMinDistanceFeatureExtractor(data_loader=data_loader)
    if extractor_type == "coord_bond_max_distance":
        from src.feature.coordination_bond_length import CoordBondMaxDistanceFeatureExtractor
        return CoordBondMaxDistanceFeatureExtractor(data_loader=data_loader)
    if extractor_type == "coord_bond_mean_distance":
        from src.feature.coordination_bond_length import CoordBondMeanDistanceFeatureExtractor
        return CoordBondMeanDistanceFeatureExtractor(data_loader=data_loader)
    if extractor_type == "coord_bond_std_distance":
        from src.feature.coordination_bond_length import CoordBondStdDistanceFeatureExtractor
        return CoordBondStdDistanceFeatureExtractor(data_loader=data_loader)
    if extractor_type == "coord_bond_count":
        from src.feature.coordination_bond_length import CoordBondCountFeatureExtractor
        return CoordBondCountFeatureExtractor(data_loader=data_loader)

    # Fine-grained coordination bond deviation extractors (Group 7.6-7.9)
    if extractor_type == "coord_bond_deviation_pct_min":
        from src.feature.coordination_bond_length import CoordBondDeviationPctMinFeatureExtractor
        return CoordBondDeviationPctMinFeatureExtractor(data_loader=data_loader)
    if extractor_type == "coord_bond_deviation_pct_max":
        from src.feature.coordination_bond_length import CoordBondDeviationPctMaxFeatureExtractor
        return CoordBondDeviationPctMaxFeatureExtractor(data_loader=data_loader)
    if extractor_type == "coord_bond_deviation_pct_mean":
        from src.feature.coordination_bond_length import CoordBondDeviationPctMeanFeatureExtractor
        return CoordBondDeviationPctMeanFeatureExtractor(data_loader=data_loader)
    if extractor_type == "coord_bond_deviation_pct_std":
        from src.feature.coordination_bond_length import CoordBondDeviationPctStdFeatureExtractor
        return CoordBondDeviationPctStdFeatureExtractor(data_loader=data_loader)

    if extractor_type == "coordination_sphericity":
        from src.feature.coordination_shell import CoordinationSphericityFeatureExtractor

        return CoordinationSphericityFeatureExtractor(data_loader=data_loader)
    if extractor_type == "coordination_shell_volume":
        from src.feature.coordination_shell import CoordinationShellVolumeFeatureExtractor

        return CoordinationShellVolumeFeatureExtractor(data_loader=data_loader)

    if extractor_type in COORDINATION_EN_TYPE_TO_CLASS:
        # Use direct import to avoid loading all extractors via src/feature/__init__.py
        import src.feature.coordination_electronegativity as ce

        class_name = COORDINATION_EN_TYPE_TO_CLASS[extractor_type]
        try:
            extractor_cls = getattr(ce, class_name)
        except AttributeError as exc:
            raise ValueError(
                f"Electronegativity extractor class `{class_name}` not found."
            ) from exc
        return extractor_cls(
            data_loader=data_loader,
            csv_path=extractor_params.get("csv_path"),
        )

    if extractor_type in COORDINATION_EN_PROJECTION_TYPE_TO_CLASS:
        from src.feature.feature2D.spherical_projection_base import SphericalProjectionConfig
        import src.feature.feature2D.coordination_electronegativity_projection as ce_proj

        class_name = COORDINATION_EN_PROJECTION_TYPE_TO_CLASS[extractor_type]
        try:
            extractor_cls = getattr(ce_proj, class_name)
        except AttributeError as exc:
            raise ValueError(
                f"Electronegativity projection class `{class_name}` not found."
            ) from exc

        projection_params = extractor_params.get("projection_config")
        projection_config = (
            SphericalProjectionConfig(**projection_params)
            if projection_params
            else None
        )
        output_dir = extractor_params.get("output_dir")
        output_path = (
            Path(output_dir).expanduser().resolve()
            if output_dir
            else None
        )
        return extractor_cls(
            data_loader=data_loader,
            projection_config=projection_config,
            csv_path=extractor_params.get("csv_path"),
            visualize=extractor_params.get("visualize", False),
            save_matrix=extractor_params.get("save_matrix", False),
            output_dir=output_path,
        )

    if extractor_type in COORDINATION_EN_PROJECTION_2D_TYPE_TO_CLASS:
        from src.feature.feature2D.spherical_projection_base import SphericalProjectionConfig
        import src.feature.feature2D.coordination_electronegativity_projection as ce_proj

        class_name = COORDINATION_EN_PROJECTION_2D_TYPE_TO_CLASS[extractor_type]
        try:
            extractor_cls = getattr(ce_proj, class_name)
        except AttributeError as exc:
            raise ValueError(
                f"Electronegativity 2D projection class `{class_name}` not found."
            ) from exc

        projection_params = extractor_params.get("projection_config")
        projection_config = (
            SphericalProjectionConfig(**projection_params)
            if projection_params
            else None
        )
        output_dir = extractor_params.get("output_dir")
        output_path = (
            Path(output_dir).expanduser().resolve()
            if output_dir
            else None
        )
        return extractor_cls(
            data_loader=data_loader,
            projection_config=projection_config,
            csv_path=extractor_params.get("csv_path"),
            visualize=extractor_params.get("visualize", False),
            save_matrix=extractor_params.get("save_matrix", False),
            output_dir=output_path,
        )

    if extractor_type in COORDINATION_CHARGE_PROJECTION_TYPE_TO_CLASS:
        from src.feature.feature2D.spherical_projection_base import SphericalProjectionConfig
        import src.feature.feature2D.coordination_charge_projection as cc_proj

        class_name = COORDINATION_CHARGE_PROJECTION_TYPE_TO_CLASS[extractor_type]
        try:
            extractor_cls = getattr(cc_proj, class_name)
        except AttributeError as exc:
            raise ValueError(
                f"Coordination charge projection class `{class_name}` not found."
            ) from exc

        projection_params = extractor_params.get("projection_config")
        projection_config = (
            SphericalProjectionConfig(**projection_params)
            if projection_params
            else None
        )
        output_dir = extractor_params.get("output_dir")
        output_path = (
            Path(output_dir).expanduser().resolve()
            if output_dir
            else None
        )
        return extractor_cls(
            data_loader=data_loader,
            projection_config=projection_config,
            charge_json_path=extractor_params.get("charge_json_path"),
            visualize=extractor_params.get("visualize", False),
            save_matrix=extractor_params.get("save_matrix", False),
            output_dir=output_path,
        )

    if extractor_type in COORDINATION_CHARGE_PROJECTION_2D_TYPE_TO_CLASS:
        from src.feature.feature2D.spherical_projection_base import SphericalProjectionConfig
        import src.feature.feature2D.coordination_charge_projection as cc_proj

        class_name = COORDINATION_CHARGE_PROJECTION_2D_TYPE_TO_CLASS[extractor_type]
        try:
            extractor_cls = getattr(cc_proj, class_name)
        except AttributeError as exc:
            raise ValueError(
                f"Coordination charge 2D projection class `{class_name}` not found."
            ) from exc

        projection_params = extractor_params.get("projection_config")
        projection_config = (
            SphericalProjectionConfig(**projection_params)
            if projection_params
            else None
        )
        output_dir = extractor_params.get("output_dir")
        output_path = (
            Path(output_dir).expanduser().resolve()
            if output_dir
            else None
        )
        return extractor_cls(
            data_loader=data_loader,
            projection_config=projection_config,
            charge_json_path=extractor_params.get("charge_json_path"),
            visualize=extractor_params.get("visualize", False),
            save_matrix=extractor_params.get("save_matrix", False),
            output_dir=output_path,
        )

    if extractor_type in ESP_EXTREMA_PROJECTION_TYPE_TO_CLASS:
        from src.feature.feature2D.spherical_projection_base import SphericalProjectionConfig
        import src.feature.feature2D.esp_extrema_projection as esp_proj

        class_name = ESP_EXTREMA_PROJECTION_TYPE_TO_CLASS[extractor_type]
        try:
            extractor_cls = getattr(esp_proj, class_name)
        except AttributeError as exc:
            raise ValueError(f"ESP extrema projection class `{class_name}` not found.") from exc

        projection_params = extractor_params.get("projection_config")
        projection_config = (
            SphericalProjectionConfig(**projection_params)
            if projection_params
            else None
        )
        output_dir = extractor_params.get("output_dir")
        output_path = (
            Path(output_dir).expanduser().resolve()
            if output_dir
            else None
        )
        return extractor_cls(
            data_loader=data_loader,
            projection_config=projection_config,
            esp_json_path=extractor_params.get("esp_json_path"),
            max_points=extractor_params.get("max_points"),
            visualize=extractor_params.get("visualize", False),
            save_matrix=extractor_params.get("save_matrix", False),
            output_dir=output_path,
        )

    if extractor_type in ESP_EXTREMA_PROJECTION_2D_TYPE_TO_CLASS:
        from src.feature.feature2D.spherical_projection_base import SphericalProjectionConfig
        import src.feature.feature2D.esp_extrema_projection as esp_proj

        class_name = ESP_EXTREMA_PROJECTION_2D_TYPE_TO_CLASS[extractor_type]
        try:
            extractor_cls = getattr(esp_proj, class_name)
        except AttributeError as exc:
            raise ValueError(
                f"ESP extrema 2D projection class `{class_name}` not found."
            ) from exc

        projection_params = extractor_params.get("projection_config")
        projection_config = (
            SphericalProjectionConfig(**projection_params)
            if projection_params
            else None
        )
        output_dir = extractor_params.get("output_dir")
        output_path = (
            Path(output_dir).expanduser().resolve()
            if output_dir
            else None
        )
        return extractor_cls(
            data_loader=data_loader,
            projection_config=projection_config,
            esp_json_path=extractor_params.get("esp_json_path"),
            max_points=extractor_params.get("max_points"),
            visualize=extractor_params.get("visualize", False),
            save_matrix=extractor_params.get("save_matrix", False),
            output_dir=output_path,
        )

    if extractor_type in ESP_COORD_EXTREMA_PROJECTION_TYPE_TO_CLASS:
        from src.feature.feature2D.spherical_projection_base import SphericalProjectionConfig
        import src.feature.feature2D.esp_coord_extrema_projection as coord_proj

        class_name = ESP_COORD_EXTREMA_PROJECTION_TYPE_TO_CLASS[extractor_type]
        try:
            extractor_cls = getattr(coord_proj, class_name)
        except AttributeError as exc:
            raise ValueError(
                f"Coordination ESP projection class `{class_name}` not found."
            ) from exc

        projection_params = extractor_params.get("projection_config")
        projection_config = (
            SphericalProjectionConfig(**projection_params)
            if projection_params
            else None
        )
        output_dir = extractor_params.get("output_dir")
        output_path = (
            Path(output_dir).expanduser().resolve()
            if output_dir
            else None
        )
        return extractor_cls(
            data_loader=data_loader,
            projection_config=projection_config,
            coord_json_path=extractor_params.get("coord_json_path"),
            max_points=extractor_params.get("max_points"),
            visualize=extractor_params.get("visualize", False),
            save_matrix=extractor_params.get("save_matrix", False),
            output_dir=output_path,
        )

    if extractor_type in ESP_COORD_EXTREMA_PROJECTION_2D_TYPE_TO_CLASS:
        from src.feature.feature2D.spherical_projection_base import SphericalProjectionConfig
        import src.feature.feature2D.esp_coord_extrema_projection as coord_proj

        class_name = ESP_COORD_EXTREMA_PROJECTION_2D_TYPE_TO_CLASS[extractor_type]
        try:
            extractor_cls = getattr(coord_proj, class_name)
        except AttributeError as exc:
            raise ValueError(
                f"Coordination ESP 2D projection class `{class_name}` not found."
            ) from exc

        projection_params = extractor_params.get("projection_config")
        projection_config = (
            SphericalProjectionConfig(**projection_params)
            if projection_params
            else None
        )
        output_dir = extractor_params.get("output_dir")
        output_path = (
            Path(output_dir).expanduser().resolve()
            if output_dir
            else None
        )
        return extractor_cls(
            data_loader=data_loader,
            projection_config=projection_config,
            coord_json_path=extractor_params.get("coord_json_path"),
            max_points=extractor_params.get("max_points"),
            visualize=extractor_params.get("visualize", False),
            save_matrix=extractor_params.get("save_matrix", False),
            output_dir=output_path,
        )

    # Basin attractor projection extractors (1D)
    if extractor_type in BASIN_ATTRACTOR_PROJECTION_TYPE_TO_CLASS:
        from src.feature.feature2D.spherical_projection_base import SphericalProjectionConfig
        import src.feature.feature2D.basin_attractor_projection as basin_proj

        class_name = BASIN_ATTRACTOR_PROJECTION_TYPE_TO_CLASS[extractor_type]
        try:
            extractor_cls = getattr(basin_proj, class_name)
        except AttributeError as exc:
            raise ValueError(
                f"Basin attractor projection class `{class_name}` not found."
            ) from exc

        projection_params = extractor_params.get("projection_config")
        projection_config = (
            SphericalProjectionConfig(**projection_params)
            if projection_params
            else None
        )
        output_dir = extractor_params.get("output_dir")
        output_path = (
            Path(output_dir).expanduser().resolve()
            if output_dir
            else None
        )
        return extractor_cls(
            data_loader=data_loader,
            projection_config=projection_config,
            basin_json_path=extractor_params.get("basin_json_path"),
            max_points=extractor_params.get("max_points"),
            visualize=extractor_params.get("visualize", False),
            save_matrix=extractor_params.get("save_matrix", False),
            output_dir=output_path,
        )

    # Basin attractor projection extractors (2D)
    if extractor_type in BASIN_ATTRACTOR_PROJECTION_2D_TYPE_TO_CLASS:
        from src.feature.feature2D.spherical_projection_base import SphericalProjectionConfig
        import src.feature.feature2D.basin_attractor_projection as basin_proj

        class_name = BASIN_ATTRACTOR_PROJECTION_2D_TYPE_TO_CLASS[extractor_type]
        try:
            extractor_cls = getattr(basin_proj, class_name)
        except AttributeError as exc:
            raise ValueError(
                f"Basin attractor 2D projection class `{class_name}` not found."
            ) from exc

        projection_params = extractor_params.get("projection_config")
        projection_config = (
            SphericalProjectionConfig(**projection_params)
            if projection_params
            else None
        )
        output_dir = extractor_params.get("output_dir")
        output_path = (
            Path(output_dir).expanduser().resolve()
            if output_dir
            else None
        )
        return extractor_cls(
            data_loader=data_loader,
            projection_config=projection_config,
            basin_json_path=extractor_params.get("basin_json_path"),
            max_points=extractor_params.get("max_points"),
            visualize=extractor_params.get("visualize", False),
            save_matrix=extractor_params.get("save_matrix", False),
            output_dir=output_path,
        )

    # Dipole moment extractors
    if extractor_type == "fe_only_dipole":
        from src.feature.multipole import FeOnlyDipoleFeatureExtractor

        return FeOnlyDipoleFeatureExtractor(data_loader=data_loader)
    if extractor_type == "fe_coord_dipole":
        from src.feature.multipole import FeCoordDipoleFeatureExtractor

        return FeCoordDipoleFeatureExtractor(data_loader=data_loader)
    if extractor_type == "molecule_dipole":
        from src.feature.multipole import MoleculeDipoleFeatureExtractor

        return MoleculeDipoleFeatureExtractor(data_loader=data_loader)
    if extractor_type == "ligand_only_dipole":
        from src.feature.multipole import LigandOnlyDipoleFeatureExtractor

        return LigandOnlyDipoleFeatureExtractor(data_loader=data_loader)

    # Quadrupole moment extractors
    if extractor_type == "fe_only_quadrupole":
        from src.feature.multipole import FeOnlyQuadrupoleFeatureExtractor

        return FeOnlyQuadrupoleFeatureExtractor(data_loader=data_loader)
    if extractor_type == "fe_coord_quadrupole":
        from src.feature.multipole import FeCoordQuadrupoleFeatureExtractor

        return FeCoordQuadrupoleFeatureExtractor(data_loader=data_loader)
    if extractor_type == "molecule_quadrupole":
        from src.feature.multipole import MoleculeQuadrupoleFeatureExtractor

        return MoleculeQuadrupoleFeatureExtractor(data_loader=data_loader)
    if extractor_type == "ligand_only_quadrupole":
        from src.feature.multipole import LigandOnlyQuadrupoleFeatureExtractor

        return LigandOnlyQuadrupoleFeatureExtractor(data_loader=data_loader)

    # Octupole moment extractors
    if extractor_type == "fe_only_octupole":
        from src.feature.multipole import FeOnlyOctupoleFeatureExtractor

        return FeOnlyOctupoleFeatureExtractor(data_loader=data_loader)
    if extractor_type == "fe_coord_octupole":
        from src.feature.multipole import FeCoordOctupoleFeatureExtractor

        return FeCoordOctupoleFeatureExtractor(data_loader=data_loader)
    if extractor_type == "molecule_octupole":
        from src.feature.multipole import MoleculeOctupoleFeatureExtractor

        return MoleculeOctupoleFeatureExtractor(data_loader=data_loader)
    if extractor_type == "ligand_only_octupole":
        from src.feature.multipole import LigandOnlyOctupoleFeatureExtractor

        return LigandOnlyOctupoleFeatureExtractor(data_loader=data_loader)

    # MPI (Molecular Polarity Index) extractor
    if extractor_type == "mpi":
        from src.feature.mpi import MPIFeatureExtractor

        return MPIFeatureExtractor(data_loader=data_loader)

    # Coordination charge extractors
    if extractor_type == "coordination_charge_max":
        from src.feature.coordination_charge import CoordinationChargeMaxFeatureExtractor

        return CoordinationChargeMaxFeatureExtractor(data_loader=data_loader)
    if extractor_type == "coordination_charge_min":
        from src.feature.coordination_charge import CoordinationChargeMinFeatureExtractor

        return CoordinationChargeMinFeatureExtractor(data_loader=data_loader)
    if extractor_type == "coordination_charge_mean":
        from src.feature.coordination_charge import CoordinationChargeMeanFeatureExtractor

        return CoordinationChargeMeanFeatureExtractor(data_loader=data_loader)
    if extractor_type == "coordination_charge_std":
        from src.feature.coordination_charge import CoordinationChargeStdFeatureExtractor

        return CoordinationChargeStdFeatureExtractor(data_loader=data_loader)
    if extractor_type == "coordination_charge_range":
        from src.feature.coordination_charge import CoordinationChargeRangeFeatureExtractor

        return CoordinationChargeRangeFeatureExtractor(data_loader=data_loader)

    # Surface ESP extractors
    if extractor_type == "overall_esp_avg":
        from src.feature.surface_esp import OverallESPAvgFeatureExtractor

        return OverallESPAvgFeatureExtractor(data_loader=data_loader)
    if extractor_type == "overall_esp_variance":
        from src.feature.surface_esp import OverallESPVarianceFeatureExtractor

        return OverallESPVarianceFeatureExtractor(data_loader=data_loader)
    if extractor_type == "positive_esp_avg":
        from src.feature.surface_esp import PositiveESPAvgFeatureExtractor

        return PositiveESPAvgFeatureExtractor(data_loader=data_loader)
    if extractor_type == "positive_esp_variance":
        from src.feature.surface_esp import PositiveESPVarianceFeatureExtractor

        return PositiveESPVarianceFeatureExtractor(data_loader=data_loader)
    if extractor_type == "negative_esp_avg":
        from src.feature.surface_esp import NegativeESPAvgFeatureExtractor

        return NegativeESPAvgFeatureExtractor(data_loader=data_loader)
    if extractor_type == "negative_esp_variance":
        from src.feature.surface_esp import NegativeESPVarianceFeatureExtractor

        return NegativeESPVarianceFeatureExtractor(data_loader=data_loader)
    if extractor_type == "charge_balance":
        from src.feature.surface_esp import ChargeBalanceFeatureExtractor

        return ChargeBalanceFeatureExtractor(data_loader=data_loader)

    # Surface ESP coordination extractors (AU units only)
    if extractor_type == "overall_esp_coord_avg":
        from src.feature.surface_esp_coord import OverallESPCoordAvgFeatureExtractor

        return OverallESPCoordAvgFeatureExtractor(data_loader=data_loader)
    if extractor_type == "overall_esp_coord_variance":
        from src.feature.surface_esp_coord import OverallESPCoordVarianceFeatureExtractor

        return OverallESPCoordVarianceFeatureExtractor(data_loader=data_loader)
    if extractor_type == "positive_esp_coord_avg":
        from src.feature.surface_esp_coord import PositiveESPCoordAvgFeatureExtractor

        return PositiveESPCoordAvgFeatureExtractor(data_loader=data_loader)
    if extractor_type == "positive_esp_coord_variance":
        from src.feature.surface_esp_coord import PositiveESPCoordVarianceFeatureExtractor

        return PositiveESPCoordVarianceFeatureExtractor(data_loader=data_loader)
    if extractor_type == "negative_esp_coord_avg":
        from src.feature.surface_esp_coord import NegativeESPCoordAvgFeatureExtractor

        return NegativeESPCoordAvgFeatureExtractor(data_loader=data_loader)
    if extractor_type == "negative_esp_coord_variance":
        from src.feature.surface_esp_coord import NegativeESPCoordVarianceFeatureExtractor

        return NegativeESPCoordVarianceFeatureExtractor(data_loader=data_loader)

    # Basin attractor minima extractors (3D space ESP minima)
    if extractor_type == "basin_attractor_minima":
        from src.feature.basin_attractor import BasinAttractorMinimaFeatureExtractor

        return BasinAttractorMinimaFeatureExtractor(data_loader=data_loader)
    if extractor_type == "basin_attractor_minima_distance":
        from src.feature.basin_attractor import BasinAttractorMinimaDistanceFeatureExtractor

        return BasinAttractorMinimaDistanceFeatureExtractor(data_loader=data_loader)

    # ESP extrema extractors
    if extractor_type == "esp_maxima":
        from src.feature.esp_extrema import ESPMaximaFeatureExtractor

        return ESPMaximaFeatureExtractor(data_loader=data_loader)
    if extractor_type == "esp_minima":
        from src.feature.esp_extrema import ESPMinimaFeatureExtractor

        return ESPMinimaFeatureExtractor(data_loader=data_loader)
    if extractor_type == "esp_maxima_distance":
        from src.feature.esp_extrema import ESPMaximaDistanceFeatureExtractor

        return ESPMaximaDistanceFeatureExtractor(data_loader=data_loader)
    if extractor_type == "esp_minima_distance":
        from src.feature.esp_extrema import ESPMinimaDistanceFeatureExtractor

        return ESPMinimaDistanceFeatureExtractor(data_loader=data_loader)
    if extractor_type == "esp_extrema_angle":
        from src.feature.esp_extrema import ESPExtremaAngleFeatureExtractor

        return ESPExtremaAngleFeatureExtractor(data_loader=data_loader)

    # ESP coordination extrema extractors
    if extractor_type == "esp_coord_maxima":
        from src.feature.esp_extrema_coord import ESPCoordMaximaFeatureExtractor

        return ESPCoordMaximaFeatureExtractor(data_loader=data_loader)
    if extractor_type == "esp_coord_minima":
        from src.feature.esp_extrema_coord import ESPCoordMinimaFeatureExtractor

        return ESPCoordMinimaFeatureExtractor(data_loader=data_loader)
    if extractor_type == "esp_coord_maxima_distance":
        from src.feature.esp_extrema_coord import ESPCoordMaximaDistanceFeatureExtractor

        return ESPCoordMaximaDistanceFeatureExtractor(data_loader=data_loader)
    if extractor_type == "esp_coord_minima_distance":
        from src.feature.esp_extrema_coord import ESPCoordMinimaDistanceFeatureExtractor

        return ESPCoordMinimaDistanceFeatureExtractor(data_loader=data_loader)
    if extractor_type == "esp_coord_extrema_angle":
        from src.feature.esp_extrema_coord import ESPCoordExtremaAngleFeatureExtractor

        return ESPCoordExtremaAngleFeatureExtractor(data_loader=data_loader)

    # DFT Mössbauer parameter extractors
    _DFT_MOSSBAUER_TYPES = {
        "dft_rho0": "DFTRho0FeatureExtractor",
        "dft_vxx": "DFTVxxFeatureExtractor",
        "dft_vyy": "DFTVyyFeatureExtractor",
        "dft_vzz": "DFTVzzFeatureExtractor",
        "dft_e2qq": "DFTE2qQFeatureExtractor",
        "uma_rho0": "UMARho0FeatureExtractor",
        "uma_vxx": "UMAVxxFeatureExtractor",
        "uma_vyy": "UMAVyyFeatureExtractor",
        "uma_vzz": "UMAVzzFeatureExtractor",
        "uma_e2qq": "UMAE2qQFeatureExtractor",
    }
    if extractor_type in _DFT_MOSSBAUER_TYPES:
        import src.feature.dft_mossbauer as dft_mb

        class_name = _DFT_MOSSBAUER_TYPES[extractor_type]
        extractor_cls = getattr(dft_mb, class_name)
        return extractor_cls(
            data_loader=data_loader,
            csv_path=extractor_params.get("csv_path"),
        )

    raise ValueError(f"Unknown feature extractor type: {extractor_type}")


def save_experiment_result(config_path, config_data, train_result, experiment_name, config_subdir=None):
    """Save model parameters, the feature mask and cross-validation metrics.

    Args:
        config_path: Path to the config file
        config_data: Configuration dictionary
        train_result: Training results dictionary
        experiment_name: Name for this experiment (already includes timestamp)
        config_subdir: Optional subdirectory name based on config location
    """

    def _to_float(value):
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return value

    def _to_float_list(values):
        if values is None:
            return None
        return [_to_float(v) for v in values]

    # Add config subdirectory if provided
    if config_subdir:
        result_dir = RESULT_DIR / config_subdir
    else:
        result_dir = RESULT_DIR

    result_dir.mkdir(parents=True, exist_ok=True)
    result_file = result_dir / f"{experiment_name}.json"

    payload = {
        "config_path": str(config_path),
        "config": config_data,
        "method": "machine_learning",
        "feature_names": train_result.get("feature_names", []),
        "selected_features": train_result.get("selected_features"),
        "n_features": train_result.get("n_features"),
        "feature_mask": train_result.get("feature_mask"),
        "best_params": train_result.get("best_params"),
    }

    # Classification metrics
    if "fold_accuracies" in train_result:
        payload["fold_accuracies"] = _to_float_list(
            train_result.get("fold_accuracies")
        )
        payload["mean_fold_accuracy"] = _to_float(
            train_result.get("mean_fold_accuracy")
        )
        payload["best_score"] = _to_float(train_result.get("best_score"))
    if "fold_f1_scores" in train_result:
        payload["fold_f1_scores"] = _to_float_list(
            train_result.get("fold_f1_scores")
        )
        payload["mean_fold_f1"] = _to_float(train_result.get("mean_fold_f1"))
    if "fold_precisions" in train_result:
        payload["fold_precisions"] = _to_float_list(
            train_result.get("fold_precisions")
        )
        payload["mean_fold_precision"] = _to_float(
            train_result.get("mean_fold_precision")
        )
    if "fold_recalls" in train_result:
        payload["fold_recalls"] = _to_float_list(train_result.get("fold_recalls"))
        payload["mean_fold_recall"] = _to_float(
            train_result.get("mean_fold_recall")
        )

    # Regression metrics
    if "fold_rmse" in train_result:
        payload["fold_rmse"] = _to_float_list(train_result.get("fold_rmse"))
        payload["fold_r2"] = _to_float_list(train_result.get("fold_r2"))
        payload["mean_fold_rmse"] = _to_float(train_result.get("mean_fold_rmse"))
        payload["mean_fold_r2"] = _to_float(train_result.get("mean_fold_r2"))
        if "fold_mae" in train_result:
            payload["fold_mae"] = _to_float_list(train_result.get("fold_mae"))
            payload["mean_fold_mae"] = _to_float(train_result.get("mean_fold_mae"))
        payload["best_cv_neg_mse"] = _to_float(train_result.get("best_cv_neg_mse"))
        payload["best_cv_rmse"] = _to_float(train_result.get("best_cv_rmse"))
        payload["fold_predictions"] = train_result.get("fold_predictions", [])

    with open(result_file, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Experiment result saved to {result_file}")
