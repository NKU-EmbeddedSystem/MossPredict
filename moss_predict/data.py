"""Load and validate precomputed features, labels, and fold assignments."""
from __future__ import annotations
import csv
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
from sklearn.model_selection import PredefinedSplit
from src.task import TaskData, TargetType

TOKEN = re.compile(r"^[A-Za-z0-9_.+-]+$")
SCHEMA = "moss-predict-derived-features-v1"


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def identifier(value):
    if not TOKEN.fullmatch(value) or value in {".", ".."}:
        raise ValueError("Invalid experiment or subset identifier")
    return value


def relative(root, name):
    root = Path(root).resolve()
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Unsafe dataset member path")
    path = root / name
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("Dataset symlink or escaping path")
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def load_npz(path):
    with np.load(path, allow_pickle=False) as saved:
        values = {key: saved[key].copy() for key in saved.files}
    if any(value.dtype.hasobject for value in values.values()):
        raise ValueError("Object arrays are forbidden")
    return values


def validate(root):
    root = Path(root).resolve()
    manifest = read_json(root / "manifest.json")
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Unsupported data schema")
    expected = manifest["files"]
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    if actual != set(expected) | {"manifest.json", "SHA256SUMS.sha256"}:
        raise ValueError("Dataset file inventory differs from its manifest")
    allowed = {".json", ".csv", ".npz", ".md", ".sha256"}
    for name, digest in expected.items():
        path = relative(root, name)
        if path.suffix not in allowed or sha256(path) != digest:
            raise ValueError("Unexpected or changed dataset file: " + name)
        if path.suffix == ".npz":
            load_npz(path)
    with (root / "SHA256SUMS.sha256").open() as handle:
        checksums = dict((name, digest) for digest, name in
                         (line.rstrip("\n").split("  ", 1) for line in handle))
    if checksums != {**expected, "manifest.json": sha256(root / "manifest.json")}:
        raise ValueError("Dataset checksum sidecar differs from manifest")
    validate_external(root)
    for item in manifest["experiments"]:
        experiment(root, item["id"], manifest)
    return manifest


def unpack(archive, destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Refusing to overwrite an existing data directory")
    with zipfile.ZipFile(archive) as zipped:
        members = zipped.infolist()
        for item in members:
            name = Path(item.filename)
            if name.is_absolute() or ".." in name.parts or not name.parts or name.parts[0] != "moss_predict_features":
                raise ValueError("Unsafe archive member")
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Archive symlinks are forbidden")
            relative(destination, str(Path(*name.parts[1:])))
        destination.mkdir(parents=True)
        for item in members:
            name = Path(*Path(item.filename).parts[1:])
            if item.is_dir():
                continue
            target = relative(destination, str(name))
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(item) as source, target.open("wb") as output:
                import shutil
                shutil.copyfileobj(source, output)
    return validate(destination)


def validate_external(root):
    root = Path(root)
    history_path = root / "external/historical_cases.json"
    if not history_path.exists():
        return
    history = read_json(history_path)
    by_id = {row["paper_id"]: row for row in history}
    if len(history) != 31 or len(by_id) != 31:
        raise ValueError("External paper case IDs must be unique and complete")
    observed_sets = {}
    for path in (root / "external/features").glob("*/*/*/features.npz"):
        source, target = path.parent.parent.parent.name, path.parent.parent.name
        arrays = load_npz(path)
        meta = read_json(path.with_name("metadata.json"))
        ids = arrays["paper_id"].tolist()
        if len(set(ids)) != len(ids) or set(ids)-set(by_id):
            raise ValueError("External sample IDs are duplicated or unmapped")
        if arrays["X"].shape != (len(ids), len(meta["feature_names"])):
            raise ValueError("External feature matrix/name shape mismatch")
        if arrays["reference_fold_predictions"].shape != (len(ids), 5):
            raise ValueError("External fold-prediction shape mismatch")
        if arrays["y_observed"].tolist() != [by_id[cid][target] for cid in ids] or arrays[
                "compound_id"].tolist() != [by_id[cid]["compound_id"] for cid in ids]:
            raise ValueError("External labels or compound IDs disagree with the case mapping")
        mapping = meta["label_mapping"]
        if mapping is None:
            encoded = arrays["y_observed"]
        else:
            lookup = {item["label"]: item["encoded"] for item in mapping}
            encoded = np.asarray([lookup.get(value, -1) for value in arrays["y_observed"]])
        if not np.array_equal(encoded, arrays["y_encoded"]):
            raise ValueError("External encoded-label mapping mismatch")
        observed_sets.setdefault((source, target), set()).update(ids)
    info = read_json(root / "external/metadata.json")
    if not info["blocked_parts"]:
        for target in ["IS", "QS", "OS", "SPFE", "SP"]:
            if observed_sets.get(("UMA", target)) != set(by_id):
                raise ValueError("Incomplete 31-case UMA input contract")
            overlaps = {r["paper_id"] for r in history if r["IS_pred_SCXRD"] is not None}
            if observed_sets.get(("SCXRD", target)) != overlaps:
                raise ValueError("SC-XRD overlap input contract differs from historical case mapping")


class SampleIndex:
    def __init__(self, ids, fe_idx):
        self.meta_data = [{"compound_id": str(cid), "fe_idx": int(fe)}
                          for cid, fe in zip(ids, fe_idx)]
    def get_compound_ids(self, index):
        return self.meta_data[index]["compound_id"]
    def __len__(self):
        return len(self.meta_data)


class PrecomputedTaskData(TaskData):
    """Expose precomputed features, labels, and splits through the TaskData interface."""
    def __init__(self, folder, target, augmentation_order=None):
        folder = Path(folder)
        self.folder = folder
        self.arrays = load_npz(folder / "features.npz")
        self.manifest = read_json(folder / "feature_manifest.json")
        label_doc = read_json(folder / "labels.json")
        self._target = TargetType[target]
        self._method_type = "ml"
        self._feature_extractors = ()
        self.labels = self.arrays["y"]
        self.label_mapping = (None if label_doc["mapping"] is None else
                              {item["label"]: item["encoded"] for item in label_doc["mapping"]})
        self._data_loader = SampleIndex(self.arrays["compound_id"], self.arrays["fe_idx"])
        self.features = self._features(self.arrays, self.manifest)
        self.split_folds = PredefinedSplit(self.arrays["test_fold"])
        self.train_test_split = PredefinedSplit(self.arrays["train_val_fold"])
        self.rare_sample_indices = np.flatnonzero(self.arrays["test_fold"] == -1).tolist()
        splits = read_json(folder / "splits.json")
        n = len(self.labels)
        ids = self.arrays["compound_id"].tolist()
        with (folder / "samples.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if ids != [row["compound_id"] for row in rows] or len(set(ids)) != n:
            raise ValueError("Sample identity/order mismatch")
        if [int(row["fe_idx"]) for row in rows] != self.arrays["fe_idx"].tolist():
            raise ValueError("Fe-site index mismatch")
        encoded = self.labels if self.label_mapping is None else np.asarray(
            [self.label_mapping[value] for value in self.labels])
        if not np.array_equal(encoded, self.arrays["y_encoded"]):
            raise ValueError("Label mapping differs from encoded labels")
        expected = self.selected_matrix()
        if expected.dtype != self.arrays["X_selected"].dtype or not np.array_equal(
                expected, self.arrays["X_selected"], equal_nan=True):
            raise ValueError("Selected feature matrix/order mismatch")
        if len(splits["folds"]) != 5:
            raise ValueError("Exactly five historical folds are required")
        for reference, (train, test) in zip(splits["folds"], self.split_folds.split()):
            if reference["train_indices"] != train.tolist() or reference["test_indices"] != test.tolist():
                raise ValueError("Saved folds differ from test_fold array")
            if reference["test_ids"] != [ids[i] for i in test]:
                raise ValueError("Saved fold IDs differ from sample IDs")
        self.augmentor_features, self.augmentor_labels = {}, {}
        augmentors = []
        paths = {p.parent.name: p for p in (folder / "augmentations").glob("*/features.npz")}
        order = sorted(paths) if augmentation_order is None else augmentation_order
        if set(order) != set(paths) or len(order) != len(paths):
            raise ValueError("Augmentation sources differ from the experiment manifest")
        for source_name in order:
            path = paths[source_name]
            source = path.parent.name
            arrays = load_npz(path)
            meta = read_json(path.with_name("feature_manifest.json"))
            parents = arrays["parent_indices"]
            if parents.dtype.kind not in "iu" or (parents < 0).any() or (parents >= n).any():
                raise ValueError("Invalid augmentation parent indices")
            if arrays["compound_id"].tolist() != [ids[i] for i in parents] or not np.array_equal(
                    arrays["y"], self.labels[parents]):
                raise ValueError("Augmentation parent identity/label mismatch")
            if [m["feature_names"] for m in meta["blocks"]] != [
                    m["feature_names"] for m in self.manifest["blocks"]]:
                raise ValueError("Augmentation feature schema mismatch")
            membership = load_npz(path.with_name("fold_membership.npz"))
            for k, (train, _) in enumerate(self.split_folds.split()):
                if not np.array_equal(membership["train_" + str(k)],
                                      np.flatnonzero(np.isin(parents, train))):
                    raise ValueError("Augmentation train-fold membership mismatch")
            key = str(len(augmentors)) + ":" + source
            self.augmentor_features[key] = self._features(arrays, meta)
            self.augmentor_labels[key] = arrays["y"]
            augmentors.append(SimpleNamespace(name=source, original_indices=parents.tolist()))
        self._augmentors = tuple(augmentors)

    def _features(self, arrays, manifest):
        result = {}
        for block in manifest["blocks"]:
            values = arrays[block["key"]]
            if (values.ndim != 2 or values.shape[1] != len(block["feature_names"])
                    or values.shape[0] != len(arrays["compound_id"])
                    or ("shape" in block and list(values.shape) != block["shape"])
                    or ("dtype" in block and values.dtype.str != block["dtype"])):
                raise ValueError("Feature block shape/name/dtype mismatch")
            result[block["extractor"]] = {"features": values,
                                         "feature_names": block["feature_names"]}
        return result

    def feature_mask(self):
        return [int(name in self.manifest["selected_extractors"]) for name in self.features]

    def selected_matrix(self):
        return np.hstack([payload["features"] for name, payload in self.features.items()
                          if name in self.manifest["selected_extractors"]])


def experiment(root, name, manifest=None):
    name = identifier(name)
    folder = relative(root, "experiments/" + name)
    contract = read_json(folder / "experiment.json")
    manifest = read_json(Path(root) / "manifest.json") if manifest is None else manifest
    entry = next(item for item in manifest["experiments"] if item["id"] == name)
    subset_info = {part["subset"]: part for part in entry["subsets"]}
    tasks = {p.name: PrecomputedTaskData(p, contract["target"],
                [a["source"] for a in subset_info[p.name].get("augmentations", [])])
             for p in sorted(folder.iterdir()) if p.is_dir()}
    if not tasks:
        raise ValueError("Experiment has no subsets")
    return contract, tasks
