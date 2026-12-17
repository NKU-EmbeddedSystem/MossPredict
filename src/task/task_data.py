"""Task data configuration for ML tasks."""
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
from sklearn.model_selection import StratifiedKFold, PredefinedSplit, KFold, train_test_split

from src.data.base import BaseDataLoader
from .target_type import TargetType


class TaskData:
    """Defines inputs and outputs for a machine learning task.

    A TaskData instance encapsulates:
    - The data source (data loader)
    - Feature extraction pipeline (feature extractors)
    - The prediction target (target type)

    Each TaskData instance is associated with a single prediction target.

    Attributes:
        data_loader: Instance of BaseDataLoader or its subclasses
        feature_extractors: List of feature extractor instances (immutable after init)
        target: The property to predict (IS, QS, OS, SP, or SPFE)
        method_type: Training ("ml") or inference ("inference")
    """

    def __init__(
        self,
        data_loader: BaseDataLoader,
        target: TargetType,
        feature_extractors: Optional[List[Any]] = None,
        method_type: str = "ml",
        cache_configs: Optional[List[Dict[str, Any]]] = None,
        augmentor_configs: Optional[List[Dict[str, Any]]] = None,
        feature_extractor_configs: Optional[List[Dict[str, Any]]] = None,
    ):
        """Initialize TaskData.

        Args:
            data_loader: Data loader instance for loading raw data
            target: The prediction target (must be a TargetType enum member)
            feature_extractors: List of feature extractor instances.
                Defaults to empty list if not provided.
            method_type: Use "ml" for training or "inference" for prediction.
                Defaults to "ml".
            cache_configs: List of cache configuration dicts, one per feature extractor.
                Each dict contains 'use_cache' (0/1) and 'params' (dict).
            augmentor_configs: List of augmentor configuration dicts. Each dict
                must provide a ``type`` field and the corresponding constructor
                parameters. Built augmentors are initialized from the filtered
                ``data_loader`` after missing-target samples are removed.
            feature_extractor_configs: Raw YAML ``features`` configs used to
                instantiate per-augmentor feature extractors.

        Raises:
            TypeError: If data_loader is not a BaseDataLoader instance
            TypeError: If target is not a TargetType enum member
            TypeError: If feature_extractors is not a list
        """
        if not isinstance(data_loader, BaseDataLoader):
            raise TypeError(
                f"data_loader must be a BaseDataLoader instance, "
                f"got {type(data_loader).__name__}"
            )

        if not isinstance(target, TargetType):
            raise TypeError(
                f"target must be a TargetType enum member, "
                f"got {type(target).__name__}"
            )

        if feature_extractors is None:
            feature_extractors = []

        if not isinstance(feature_extractors, list):
            raise TypeError(
                f"feature_extractors must be a list, "
                f"got {type(feature_extractors).__name__}"
            )

        if feature_extractor_configs is None:
            feature_extractor_configs = []

        if not isinstance(feature_extractor_configs, list):
            raise TypeError(
                f"feature_extractor_configs must be a list, "
                f"got {type(feature_extractor_configs).__name__}"
            )

        if not isinstance(method_type, str):
            raise TypeError(
                f"method_type must be a string, "
                f"got {type(method_type).__name__}"
            )

        if augmentor_configs is None:
            augmentor_configs = []

        if not isinstance(augmentor_configs, list):
            raise TypeError(
                f"augmentor_configs must be a list, "
                f"got {type(augmentor_configs).__name__}"
            )

        normalized_method_type = method_type.lower().strip()
        if normalized_method_type not in {"ml", "inference"}:
            raise ValueError(
                f"method_type must be 'ml' or 'inference', got {method_type!r}"
            )

        self._data_loader = data_loader
        self._target = target
        self._feature_extractors = tuple(feature_extractors)
        self._feature_extractor_configs = tuple(feature_extractor_configs)
        self._method_type = normalized_method_type
        self._cache_configs = cache_configs or []
        self._augmentor_configs = augmentor_configs
        self._augmentors: tuple[Any, ...] = tuple()

        # Remove samples missing the requested target before extracting features
        self._filter_missing_target_samples()
        self._build_augmentors_from_config()

        # Build cache paths before extracting features
        self._cache_paths = self._build_cache_paths()

        self.features = self.extract_all_features()
        self.augmentor_features = self._extract_all_augmentor_features()
        self.labels = self.get_all_labels()
        self.augmentor_labels = self._collect_all_augmentor_labels()

        # Create label mapping for classification tasks
        self.label_mapping = self._create_label_mapping()

        from collections import Counter
        print("\n" + "="*60)
        print("Label Mapping and Distribution")
        print("="*60)

        if self.label_mapping is not None:
            # For classification tasks
            print("\nLabel mapping (original -> integer):")
            for orig_label, int_label in sorted(self.label_mapping.items(), key=lambda x: x[1]):
                print(f"  {orig_label} -> {int_label}")

            # Count original labels
            counter_orig = Counter(self.labels)
            print("\nOriginal label distribution:")
            for label, count in sorted(counter_orig.items()):
                print(f"  {label}: {count} samples")

            # Count mapped integer labels
            int_labels = [self.label_mapping[label] for label in self.labels]
            counter_mapped = Counter(int_labels)
            print("\nMapped integer label distribution:")
            for int_label, count in sorted(counter_mapped.items()):
                # Find corresponding original label(s)
                orig_labels = [k for k, v in self.label_mapping.items() if v == int_label]
                orig_label_str = ", ".join(str(ol) for ol in orig_labels)
                print(f"  {int_label} (original: {orig_label_str}): {count} samples")
        else:
            # For regression tasks
            print("\nThis is a regression task (no label mapping)")
            print(f"Label statistics: min={np.min(self.labels):.4f}, "
                  f"max={np.max(self.labels):.4f}, "
                  f"mean={np.mean(self.labels):.4f}, "
                  f"std={np.std(self.labels):.4f}")

        print("="*60 + "\n")

        self.split_folds = self.create_5fold_split()
        self.train_test_split = self.create_train_val_split()


    def _filter_missing_target_samples(self) -> None:
        """Drop loader entries lacking the configured target value."""
        target_key = self._target.value

        filtered_meta: List[Any] = []
        filtered_feature: List[Any] = []
        filtered_struct: List[Any] = []

        removed = 0
        meta_data = self._data_loader.meta_data
        features = self._data_loader.feature
        struct_paths = self._data_loader.struct_path

        for idx, feature in enumerate(features):
            target_value = feature.get(target_key)
            if self._is_missing_target(target_value):
                removed += 1
                continue

            filtered_feature.append(feature)
            if idx < len(meta_data):
                filtered_meta.append(meta_data[idx])
            if idx < len(struct_paths):
                filtered_struct.append(struct_paths[idx])

        if removed:
            # Keep loader lists aligned after removing invalid samples
            self._data_loader.feature = filtered_feature
            self._data_loader.meta_data = filtered_meta
            self._data_loader.struct_path = filtered_struct

    @staticmethod
    def _is_missing_target(value: Any) -> bool:
        """Return True when a target value is considered missing."""
        if value is None:
            return True

        if isinstance(value, float) and np.isnan(value):
            return True

        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return True
            lowered = stripped.lower()
            if lowered in {"nan", "null", "none"}:
                return True

        return False

    def _build_augmentors_from_config(self) -> None:
        """Build configured augmentors using the filtered data loader."""
        if not self._augmentor_configs:
            self._augmentors = tuple()
            return

        from src.data.augmentor import MetaFieldAugmentor

        augmentor_registry = {
            "meta_field": MetaFieldAugmentor,
            "metafieldaugmentor": MetaFieldAugmentor,
            "MetaFieldAugmentor": MetaFieldAugmentor,
        }

        built_augmentors: List[Any] = []
        for cfg_idx, cfg in enumerate(self._augmentor_configs):
            if not isinstance(cfg, dict):
                raise TypeError(
                    f"augmentor_configs[{cfg_idx}] must be a dict, "
                    f"got {type(cfg).__name__}"
                )

            if cfg.get("enabled", True) is False:
                continue

            aug_type_raw = cfg.get("type", "meta_field")
            if not isinstance(aug_type_raw, str):
                raise TypeError(
                    f"augmentor_configs[{cfg_idx}]['type'] must be a string, "
                    f"got {type(aug_type_raw).__name__}"
                )

            aug_type = aug_type_raw.strip()
            aug_type_norm = aug_type.lower().replace("-", "_")
            aug_cls = augmentor_registry.get(aug_type_norm) or augmentor_registry.get(aug_type)
            if aug_cls is None:
                supported = ", ".join(sorted(augmentor_registry))
                raise ValueError(
                    f"Unknown augmentor type '{aug_type}' in augmentor_configs[{cfg_idx}]. "
                    f"Supported types: {supported}"
                )

            if aug_cls is MetaFieldAugmentor:
                field = cfg.get("field")
                name = cfg.get("name")
                if not isinstance(field, str) or not field.strip():
                    raise ValueError(
                        f"augmentor_configs[{cfg_idx}] requires non-empty "
                        "'field'"
                    )
                augmentor = MetaFieldAugmentor(
                    original_loader=self._data_loader,
                    field=field.strip(),
                    name=name,
                )
            else:
                raise ValueError(
                    f"Unsupported augmentor class for type '{aug_type}' in "
                    f"augmentor_configs[{cfg_idx}]"
                )

            built_augmentors.append(augmentor)
            print(f"[Augmentor] Built {augmentor!r}")

        self._augmentors = tuple(built_augmentors)

    def _build_feature_extractors_for_loader(self, data_loader: BaseDataLoader) -> List[Any]:
        """Instantiate feature extractors for a specific data loader."""
        if not self._feature_extractor_configs:
            raise ValueError(
                "feature_extractor_configs is required when using augmentors. "
                "Pass the YAML 'features' config list to TaskData."
            )

        from src.utils.main_helpers import init_feature_extractor

        return [
            init_feature_extractor(dict(feat_cfg), data_loader=data_loader)
            for feat_cfg in self._feature_extractor_configs
        ]

    def _sync_soap_n_components(self, aug_extractors: List[Any]) -> None:
        """Copy the main data's SOAP PCA n_components to augmentor extractors.

        After the main data extraction, we look up the actual feature
        dimensionality from ``self.features`` (which is already populated,
        even when loaded from cache) and propagate that to the corresponding
        augmentor extractor so the output dimensionality is guaranteed to
        match.
        """
        from src.feature.soapv2 import SOAPV2FeatureExtractor

        # Build a lookup: main extractor class name -> actual n_components
        # from the already-extracted feature arrays in self.features.
        main_soap_dims: Dict[str, int] = {}
        for ext in self._feature_extractors:
            if isinstance(ext, SOAPV2FeatureExtractor):
                ext_name = ext.__class__.__name__
                feat_data = self.features.get(ext_name)
                if feat_data is not None:
                    main_soap_dims[ext_name] = feat_data['features'].shape[1]

        for ext in aug_extractors:
            if isinstance(ext, SOAPV2FeatureExtractor):
                n_comp = main_soap_dims.get(ext.__class__.__name__)
                if n_comp is not None:
                    ext.n_components = n_comp

    def _extract_all_augmentor_features(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Extract features for each configured augmentor with caching support.

        Cache behaviour mirrors ``extract_all_features``:
            - use_cache = 0: Force recompute and save to cache
            - use_cache = 1: Use cache if available, otherwise compute and save

        Cache files are placed under an ``aug_{augmentor.name}`` subdirectory
        to avoid collisions with the original feature cache.
        """
        import warnings

        if not self._augmentors:
            return {}

        augmentor_results: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for aug_idx, augmentor in enumerate(self._augmentors):
            aug_key = f"{aug_idx}:{augmentor.name}"
            print(
                f"[Augmentor] Start feature extraction for {aug_key} "
                f"({len(augmentor)} samples)"
            )
            extractors = self._build_feature_extractors_for_loader(augmentor)
            self._sync_soap_n_components(extractors)
            cache_paths = self._build_cache_paths_for_augmentor(augmentor, extractors)

            aug_features: Dict[str, Dict[str, Any]] = {}
            for ext_idx, extractor in enumerate(extractors):
                extractor_name = extractor.__class__.__name__
                cache_info = cache_paths.get(ext_idx, (None, 0))
                cache_path, use_cache = cache_info

                if cache_path is None:
                    print(f"[Augmentor/{aug_key}][{extractor_name}] No cache path, computing...")
                    features = extractor.extract()
                    features_data = {
                        'features': features,
                        'feature_names': list(extractor.feature_names or []),
                    }
                elif use_cache == 0:
                    print(
                        f"[Augmentor/{aug_key}][{extractor_name}] "
                        f"Force recompute (use_cache=0), computing and saving..."
                    )
                    features = extractor.extract()
                    features_data = {
                        'features': features,
                        'feature_names': list(extractor.feature_names or []),
                    }
                    self._save_to_cache(cache_path, features_data, extractor)
                    print(f"[Augmentor/{aug_key}][{extractor_name}] Saved to cache: {cache_path}")
                else:
                    # use_cache == 1: Try to use cache
                    if cache_path.exists():
                        print(
                            f"[Augmentor/{aug_key}][{extractor_name}] "
                            f"Loading from cache: {cache_path}"
                        )
                        try:
                            features_data = self._load_from_cache(cache_path)
                            # Check dimension consistency for SOAP-like
                            # extractors whose PCA n_components may have
                            # been synced from the main data.
                            if (
                                hasattr(extractor, 'n_components')
                                and extractor.n_components is not None
                                and features_data['features'].shape[1]
                                    != extractor.n_components
                            ):
                                print(
                                    f"[Augmentor/{aug_key}][{extractor_name}] "
                                    f"Cached dim {features_data['features'].shape[1]} "
                                    f"!= expected {extractor.n_components}, recomputing..."
                                )
                                raise ValueError("dimension mismatch")
                        except Exception as e:
                            warnings.warn(
                                f"[Augmentor/{aug_key}][{extractor_name}] "
                                f"Failed to load from cache: {e}. Recomputing..."
                            )
                            features = extractor.extract()
                            features_data = {
                                'features': features,
                                'feature_names': list(extractor.feature_names or []),
                            }
                            self._save_to_cache(cache_path, features_data, extractor)
                            print(
                                f"[Augmentor/{aug_key}][{extractor_name}] "
                                f"Saved to cache: {cache_path}"
                            )
                    else:
                        print(
                            f"[Augmentor/{aug_key}][{extractor_name}] "
                            f"Cache not found, computing and saving..."
                        )
                        features = extractor.extract()
                        features_data = {
                            'features': features,
                            'feature_names': list(extractor.feature_names or []),
                        }
                        self._save_to_cache(cache_path, features_data, extractor)
                        print(
                            f"[Augmentor/{aug_key}][{extractor_name}] "
                            f"Saved to cache: {cache_path}"
                        )

                aug_features[extractor_name] = features_data

            augmentor_results[aug_key] = aug_features
            print(
                f"[Augmentor] Finished feature extraction for {aug_key} "
                f"with {len(aug_features)} extractors"
            )

        return augmentor_results

    def _collect_labels_from_loader(self, data_loader: BaseDataLoader) -> np.ndarray:
        """Collect labels for the configured target from a specific loader."""
        labels: List[Any] = []
        for entry in data_loader.feature:
            value = entry[self._target.value]

            if self._target == TargetType.QS:
                if value is None or (isinstance(value, str) and value.lower() == "null"):
                    value = 0.0
                elif isinstance(value, float) and np.isnan(value):
                    value = 0.0
            elif self._target == TargetType.SPFE:
                # Merge rare class 7.0 into class 4.0
                if value == 7.0:
                    value = 4.0

            labels.append(value)

        return np.array(labels)

    def _collect_all_augmentor_labels(self) -> Dict[str, np.ndarray]:
        """Collect labels for every augmentor using the same target transform."""
        labels_by_augmentor: Dict[str, np.ndarray] = {}
        for aug_idx, augmentor in enumerate(self._augmentors):
            aug_key = f"{aug_idx}:{augmentor.name}"
            labels_by_augmentor[aug_key] = self._collect_labels_from_loader(augmentor)
        return labels_by_augmentor

    def _resample_classification_data(self, random_state: int = 42) -> None:
        """Filter unsupported classification labels while preserving
        the distribution of retained samples.

        Args:
            random_state: Unused. Filtering is deterministic.
        """
        if self._target not in {TargetType.OS, TargetType.SP, TargetType.SPFE}:
            return

        allowed_labels: Set[float]
        if self._target == TargetType.OS:
            allowed_labels = {0.0, 1.0, 2.0, 3.0, 4.0}
        elif self._target == TargetType.SP:
            allowed_labels = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}
        else:  # TargetType.SPFE
            allowed_labels = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}
        label_key = self._target.value

        original_features = self._data_loader.feature
        original_meta = self._data_loader.meta_data
        original_structs = self._data_loader.struct_path

        filtered_meta: List[Any] = []
        filtered_feature: List[Any] = []
        filtered_struct: List[Any] = []
        for idx, feature in enumerate(original_features):
            label_raw = feature.get(label_key)
            try:
                label_value = float(label_raw)
            except (TypeError, ValueError):
                continue

            if label_value not in allowed_labels:
                continue

            if idx >= len(original_meta):
                raise ValueError("Metadata and feature entries are misaligned.")

            filtered_meta.append(original_meta[idx])
            filtered_feature.append(feature)
            struct_entry = original_structs[idx] if idx < len(original_structs) else None
            filtered_struct.append(struct_entry)

        if not filtered_feature:
            raise ValueError(
                f"No samples remain after filtering {self._target.name} "
                f"labels with {allowed_labels}."
            )

        self._data_loader.meta_data = filtered_meta
        self._data_loader.feature = filtered_feature
        self._data_loader.struct_path = filtered_struct


    def extract_all_features(self) -> Dict[str, Dict[str, Any]]:
        """Run all configured feature extractors on the dataset with caching support.

        Cache behavior:
            - use_cache = 0: Force recompute and save to cache
            - use_cache = 1: Use cache if available, otherwise compute and save

        Returns:
            Mapping from extractor name to a result dictionary containing:
                - ``features``: The numpy array returned by the extractor
                - ``feature_names``: List of feature names or an empty list
        """
        import warnings

        results: Dict[str, Dict[str, Any]] = {}

        for idx, extractor in enumerate(self._feature_extractors):
            extractor_name = extractor.__class__.__name__
            cache_info = self._cache_paths.get(idx, (None, 0))
            cache_path, use_cache = cache_info

            if cache_path is None:
                # No cache path generated (error case)
                print(f"[{extractor_name}] No cache path, computing...")
                features = extractor.extract()
                features_data = {
                    'features': features,
                    'feature_names': list(extractor.feature_names or []),
                }
            elif use_cache == 0:
                # Force recompute and save
                print(f"[{extractor_name}] Force recompute (use_cache=0), computing and saving...")
                features = extractor.extract()
                features_data = {
                    'features': features,
                    'feature_names': list(extractor.feature_names or []),
                }
                self._save_to_cache(cache_path, features_data, extractor)
                print(f"[{extractor_name}] Saved to cache: {cache_path}")
            else:
                # use_cache == 1: Try to use cache
                if cache_path.exists():
                    print(f"[{extractor_name}] Loading from cache: {cache_path}")
                    try:
                        features_data = self._load_from_cache(cache_path)
                        # Restore PCA model if saved alongside cache
                        pca_path = cache_path.with_suffix('.pca.joblib')
                        if pca_path.exists() and hasattr(extractor, 'pca_model'):
                            import joblib
                            extractor.pca_model = joblib.load(pca_path)
                    except Exception as e:
                        warnings.warn(
                            f"[{extractor_name}] Failed to load from cache: {e}. Recomputing..."
                        )
                        # Fallback to computation
                        features = extractor.extract()
                        features_data = {
                            'features': features,
                            'feature_names': list(extractor.feature_names or []),
                        }
                        self._save_to_cache(cache_path, features_data, extractor)
                        print(f"[{extractor_name}] Saved to cache: {cache_path}")
                else:
                    print(f"[{extractor_name}] Cache not found, computing and saving...")
                    features = extractor.extract()
                    features_data = {
                        'features': features,
                        'feature_names': list(extractor.feature_names or []),
                    }
                    self._save_to_cache(cache_path, features_data, extractor)
                    print(f"[{extractor_name}] Saved to cache: {cache_path}")

            results[extractor_name] = features_data

        return results

    def _export_features_to_csv(self, output_path: Optional[str] = None) -> None:
        """Persist the concatenated feature matrix to ``result/*.csv``.

        The first column contains compound IDs, including the Fe-site suffix
        when present. The remaining columns contain the features.

        Args:
            output_path: Optional override for the CSV path. When omitted the
                file is created under ``result/`` and uses the dataset folder
                name plus target type to keep files stable across runs.
        """

        if not self.features:
            return

        n_samples = len(self._data_loader)
        if n_samples == 0:
            return

        result_dir = Path("result")
        if output_path is None:
            dataset_name = getattr(self._data_loader, "data_dir", None)
            dataset_suffix = Path(dataset_name).name if dataset_name else "dataset"
            output_path = result_dir / f"{dataset_suffix}_{self._target.value}_features.csv"
        else:
            output_path = Path(output_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Collect compound IDs for the first column
        compound_ids = [
            self._data_loader.get_compound_ids(idx) for idx in range(n_samples)
        ]

        feature_blocks: List[np.ndarray] = []
        column_names: List[str] = []

        for extractor_name, payload in self.features.items():
            block = payload.get('features')
            names = payload.get('feature_names') or []

            block_array = np.asarray(block)
            if block_array.ndim == 1:
                if block_array.shape[0] != n_samples:
                    raise ValueError(
                        f"Feature extractor {extractor_name} returned {block_array.shape[0]} "
                        f"entries; expected {n_samples}."
                    )
                block_array = block_array.reshape(n_samples, 1)
            elif block_array.ndim != 2 or block_array.shape[0] != n_samples:
                raise ValueError(
                    f"Feature extractor {extractor_name} produced array of shape "
                    f"{block_array.shape}, expected ({n_samples}, n_features)."
                )

            if names and len(names) == block_array.shape[1]:
                resolved_names = list(names)
            else:
                resolved_names = [
                    f"{extractor_name}_{idx}" for idx in range(block_array.shape[1])
                ]

            column_names.extend(resolved_names)
            feature_blocks.append(block_array)

        if not feature_blocks:
            return

        feature_matrix = np.hstack(feature_blocks)

        # Persist column manifest before writing the CSV for quick inspection
        all_column_names = ["compound_id"] + column_names
        column_manifest_path = output_path.with_suffix(".txt")
        with open(column_manifest_path, 'w', encoding='utf-8') as f:
            for name in all_column_names:
                f.write(f"{name}\n")
        print(f"Wrote feature column manifest to {column_manifest_path}")

        def _load_column_translations() -> List[str]:
            """Load column -> Chinese description mappings if available."""
            translation_path = output_path.with_name(output_path.stem + "_zh.txt")
            if not translation_path.exists():
                return [""] * len(all_column_names)

            translations: Dict[str, str] = {}
            with translation_path.open(encoding='utf-8') as handle:
                for line in handle:
                    stripped = line.strip()
                    if not stripped or ":" not in stripped:
                        continue
                    key, value = stripped.split(":", 1)
                    translations[key.strip()] = value.strip()

            return [translations.get(name, "") for name in all_column_names]

        column_descriptions = _load_column_translations()

        # Write CSV with compound_id as the first column
        header = ",".join(all_column_names)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(header + '\n')
            if any(entry for entry in column_descriptions):
                f.write(",".join(column_descriptions) + "\n")
            for idx, row in enumerate(feature_matrix):
                row_str = ','.join(map(str, row))
                f.write(f"{compound_ids[idx]},{row_str}\n")

        print(f"Exported features to {output_path}")


    def get_all_labels(self) -> np.ndarray:
        """Get target values (labels) for all compounds in the dataset.

        Extracts the target property values from the data loader's feature list
        based on the configured target type. For QS tasks the dataset currently
        contains ``null`` entries; these are coerced to 0.0 to avoid propagating
        missing values downstream.

        For SPFE tasks, merges rare class 7.0 into class 4.0.

        Returns:
            Numpy array of target values in the same order as samples in the data loader
        """

        return self._collect_labels_from_loader(self._data_loader)

    def _create_label_mapping(self) -> Optional[Dict[float, int]]:
        """Create label mapping for classification tasks.

        For classification tasks (OS, SP, SPFE), creates a mapping from original label
        values to consecutive integers starting from 0.
        For regression tasks (IS, QS), returns None.

        Returns:
            Dictionary mapping original labels to integers for classification tasks,
            or None for regression tasks.

        Example:
            For OS with labels [2.0, 3.0, 2.0, 4.0]:
            Returns {4.0: 0, 2.0: 1, 3.0: 2}
        """
        # Check if this is a classification task
        is_classification = self._target in [TargetType.OS, TargetType.SP, TargetType.SPFE]

        if not is_classification:
            return None

        # Get unique labels and sort them
        unique_labels = sorted(set(self.labels))

        special_label_sets: Dict[TargetType, Set[float]] = {
            TargetType.OS: {
                np.float64(4.0),
                np.float64(3.5),
                np.float64(2.5),
                np.float64(-2.0),
                np.float64(-1.0),
                np.float64(5.0),
                np.float64(6.0),
            },
            TargetType.SP: {
                np.float64(6.0),
                np.float64(9.0),
                np.float64(7.0),
                np.float64(25.0),
                np.float64(11.0),
                np.float64(8.0),
                np.float64(13.0),
                np.float64(10.0),
                np.float64(17.0),
            },
        }

        special_labels = special_label_sets.get(self._target)

        if special_labels:
            label_to_int: Dict[float, int] = {}

            # Assign special labels to 0 first
            special_present = False
            for label in unique_labels:
                if label in special_labels:
                    label_to_int[label] = 0
                    special_present = True

            # Map remaining labels sequentially starting at 1
            next_idx = 1 if special_present else 0
            for label in unique_labels:
                if label in special_labels:
                    continue
                label_to_int[label] = next_idx
                next_idx += 1
        else:
            # Create mapping from original label to integer
            label_to_int = {label: idx for idx, label in enumerate(unique_labels)}

        return label_to_int

    def create_5fold_split(
        self,
        n_splits: int = 5,
        random_state: int = 42,
        shuffle: bool = True,
        min_samples_for_split: Optional[int] = None
    ) -> PredefinedSplit:
        # Get all indices
        n_samples = len(self._data_loader)
        indices = np.arange(n_samples)

        # Set default min_samples_for_split
        if min_samples_for_split is None:
            min_samples_for_split = n_splits

        # Determine if this is a classification task
        is_classification = self._target in [TargetType.OS, TargetType.SP, TargetType.SPFE]

        # Initialize rare_sample_indices
        self.rare_sample_indices = []

        # Choose appropriate splitter
        if is_classification:
            # Get labels as numpy array
            labels = np.array(self.labels)

            # Convert labels to integer classes using label_mapping
            int_labels = np.array([self.label_mapping[label] for label in labels])

            # Count samples per class (using integer labels)
            unique_labels, label_counts = np.unique(int_labels, return_counts=True)

            # Identify rare classes (classes with fewer samples than min_samples_for_split)
            rare_classes = unique_labels[label_counts < min_samples_for_split]
            common_classes = unique_labels[label_counts >= min_samples_for_split]

            # Get indices for rare and common samples (using integer labels)
            rare_mask = np.isin(int_labels, rare_classes)
            common_mask = np.isin(int_labels, common_classes)

            rare_indices = indices[rare_mask]
            common_indices = indices[common_mask]

            # Store rare sample indices (these will always be in training set)
            self.rare_sample_indices = rare_indices.tolist()

            # If there are no common classes, all samples are rare
            if len(common_indices) == 0:
                # Create 5 folds where all samples are in training (as rare samples)
                # Test set is empty for all folds
                fold_indices = []
                fold_compound_ids = []
                for i in range(n_splits):
                    train_indices = rare_indices.tolist()
                    test_indices = []
                    train_compound_ids = [
                        self._data_loader.get_compound_ids(idx) for idx in rare_indices
                    ]
                    test_compound_ids = []

                    fold_indices.append((train_indices, test_indices))
                    fold_compound_ids.append((train_compound_ids, test_compound_ids))
                return fold_indices, fold_compound_ids

            # Use StratifiedKFold for common classes to ensure balanced splits
            # Use integer labels for stratification
            common_labels = int_labels[common_mask]
            skf = StratifiedKFold(
                n_splits=n_splits,
                shuffle=shuffle,
                random_state=random_state
            )

            # Create test_fold array for PredefinedSplit
            # Initialize with zeros (all samples default to fold 0)
            test_fold = np.zeros(n_samples, dtype=int)

            # Set rare samples to -1 (always in training set)
            test_fold[rare_indices] = -1

            # Assign fold numbers to common samples based on StratifiedKFold splits
            for fold_idx, (train_idx, test_idx) in enumerate(skf.split(common_indices, common_labels)):
                # Get actual indices from common_indices
                test_indices_fold = common_indices[test_idx]
                # Assign this fold number to test samples
                test_fold[test_indices_fold] = fold_idx

            # Create PredefinedSplit with the test_fold array
            return PredefinedSplit(test_fold)
        
        else:
            # For regression-like tasks, use a standard KFold split since there
            # are no class balancing concerns.
            if n_samples < 2:
                raise ValueError("At least two samples are required for KFold splitting")

            effective_splits = min(n_splits, n_samples)
            if effective_splits < 2:
                effective_splits = 2

            kf = KFold(
                n_splits=effective_splits,
                shuffle=shuffle,
                random_state=random_state
            )

            test_fold = np.zeros(n_samples, dtype=int)
            for fold_idx, (_, test_idx) in enumerate(kf.split(indices)):
                test_fold[test_idx] = fold_idx

            return PredefinedSplit(test_fold)
        
    
    def get_split_index(self):
        # Generate fold_indices and fold_compound_ids from PredefinedSplit
        fold_indices = []
        fold_compound_ids = []

        for train_idx, test_idx in self.split_folds.split():
            # Store indices for this fold as (train, test) tuple
            fold_indices.append((train_idx.tolist(), test_idx.tolist()))

            # Store compound IDs for this fold as (train_ids, test_ids) tuple
            train_compound_ids = [
                self._data_loader.get_compound_ids(idx) for idx in train_idx
            ]
            test_compound_ids = [
                self._data_loader.get_compound_ids(idx) for idx in test_idx
            ]
            fold_compound_ids.append((train_compound_ids, test_compound_ids))

        return fold_indices, fold_compound_ids

    def create_train_val_split(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        shuffle: bool = True
    ) -> PredefinedSplit:
        """Create a single train/val split with 80/20 ratio.

        For classification tasks (OS, SP, SPFE), uses stratified splitting to ensure
        balanced label distribution in both train and val sets. Labels are mapped
        to integers using self.label_mapping before stratification.

        For regression tasks (IS, QS), uses random splitting.

        Args:
            test_size: Proportion of dataset to use for validation (default: 0.2)
            random_state: Random seed for reproducibility (default: 42)
            shuffle: Whether to shuffle the data before splitting (default: True)

        Returns:
            PredefinedSplit object with a single fold (fold 0).
            - Training samples are marked with -1 (always in training)
            - Validation samples are marked with 0 (test set for fold 0)

        Example:
            >>> split = task_data.create_train_val_split()
            >>> for train_idx, val_idx in split.split():
            ...     print(f"Train: {len(train_idx)}, Val: {len(val_idx)}")
            Train: 800, Val: 200
        """
        # Get all indices
        n_samples = len(self._data_loader)
        indices = np.arange(n_samples)

        # Determine if this is a classification task
        is_classification = self._target in [TargetType.OS, TargetType.SP, TargetType.SPFE]

        if is_classification:
            # Get labels as numpy array
            labels = np.array(self.labels)

            # Convert labels to integer classes using label_mapping
            int_labels = np.array([self.label_mapping[label] for label in labels])

            # Use stratified split to maintain class distribution
            train_indices, val_indices = train_test_split(
                indices,
                test_size=test_size,
                random_state=random_state,
                shuffle=shuffle,
                stratify=int_labels
            )
        else:
            # For regression tasks, use regular train_test_split
            train_indices, val_indices = train_test_split(
                indices,
                test_size=test_size,
                random_state=random_state,
                shuffle=shuffle
            )

        # Create test_fold array for PredefinedSplit
        # -1 means always in training set
        # 0 means in validation set (test set for fold 0)
        test_fold = np.zeros(n_samples, dtype=int)
        test_fold[train_indices] = -1  # Training samples
        test_fold[val_indices] = 0      # Validation samples (fold 0)

        return PredefinedSplit(test_fold)

    @property
    def method_type(self) -> str:
        """Return the configured training or inference mode."""
        return self._method_type

    @property
    def target(self) -> TargetType:
        """Expose the configured target type to external consumers."""
        return self._target

    @property
    def augmentors(self) -> tuple[Any, ...]:
        """Return augmentors built from ``augmentor_configs``."""
        return self._augmentors

    def _build_cache_paths(self) -> Dict[int, Optional[Path]]:
        """Build cache file paths for each feature extractor based on cache configs.

        Returns:
            Dictionary mapping extractor index to (cache_path, use_cache_flag)
            use_cache_flag: 0 = force recompute, 1 = use cache if available
        """
        import warnings

        cache_paths = {}

        for idx, extractor in enumerate(self._feature_extractors):
            # Get corresponding cache config
            if idx < len(self._cache_configs):
                cache_config = self._cache_configs[idx]
            else:
                cache_config = {'use_cache': 0}

            use_cache = cache_config.get('use_cache', 0)
            params = cache_config.get('params', {})

            try:
                cache_path = self._generate_cache_path(extractor, params)
                cache_paths[idx] = (cache_path, use_cache)
            except Exception as e:
                warnings.warn(
                    f"Failed to generate cache path for {extractor.__class__.__name__}: {e}. "
                    f"Cache disabled for this extractor."
                )
                cache_paths[idx] = (None, 0)

        return cache_paths

    def _build_cache_paths_for_augmentor(
        self, augmentor, extractors: List[Any]
    ) -> Dict[int, Optional[Path]]:
        """Build cache file paths for augmentor feature extractors.

        Mirrors ``_build_cache_paths`` but stores files under an
        augmentor-specific subdirectory (``aug_{augmentor.name}``).

        Args:
            augmentor: The augmentor instance whose ``name`` is used to
                derive the cache subdirectory.
            extractors: Feature extractors instantiated for this augmentor.

        Returns:
            Dictionary mapping extractor index to ``(cache_path, use_cache_flag)``.
        """
        import warnings

        cache_paths: Dict[int, Optional[Path]] = {}

        for idx, extractor in enumerate(extractors):
            if idx < len(self._cache_configs):
                cache_config = self._cache_configs[idx]
            else:
                cache_config = {'use_cache': 0}

            use_cache = cache_config.get('use_cache', 0)
            params = cache_config.get('params', {})

            try:
                cache_path = self._generate_cache_path(
                    extractor, params, aug_name=augmentor.name,
                )
                cache_paths[idx] = (cache_path, use_cache)
            except Exception as e:
                warnings.warn(
                    f"Failed to generate augmentor cache path for "
                    f"{extractor.__class__.__name__}: {e}. "
                    f"Cache disabled for this extractor."
                )
                cache_paths[idx] = (None, 0)

        return cache_paths

    def _generate_cache_path(self, extractor, params: dict, aug_name: Optional[str] = None) -> Path:
        """Generate cache file path for a single feature extractor.

        Args:
            extractor: Feature extractor instance
            params: Parameter dictionary from config
            aug_name: Optional augmentor name.  When provided the cache
                file is placed under an ``aug_{aug_name}`` subdirectory
                so that augmented and original features never collide.

        Returns:
            Path object pointing to the cache file
        """
        # 1. Build directory structure: cache/{loader}/{mode}/{target}/
        loader_name = self._data_loader.__class__.__name__.replace('DataLoader', '').lower()
        target_name = self._target.value

        mode = getattr(self._data_loader, 'mode', None)

        # When sp_parity is not 'all', append it to mode to avoid cache conflicts
        sp_parity = getattr(self._data_loader, 'sp_parity', 'all')
        if sp_parity and sp_parity != 'all':
            mode = f"{mode}_{sp_parity}" if mode else sp_parity

        # Different struct sources (dft, uma, etc.) must cache separately
        struct_source = getattr(self._data_loader, 'struct_source', None)
        if struct_source:
            mode = f"{mode}_{struct_source}" if mode else struct_source

        if mode:
            cache_dir = Path("cache") / loader_name / mode / target_name
        else:
            cache_dir = Path("cache") / loader_name / target_name

        if aug_name is not None:
            cache_dir = cache_dir / f"aug_{aug_name}"

        cache_dir.mkdir(parents=True, exist_ok=True)

        # 2. Build filename: {extractor_name}_{param_suffix}.npy
        extractor_name = extractor.__class__.__name__

        param_suffix = self._format_params_for_filename(params)

        if param_suffix:
            filename = f"{extractor_name}_{param_suffix}.npy"
        else:
            filename = f"{extractor_name}.npy"

        return cache_dir / filename

    def _format_params_for_filename(self, params: dict) -> str:
        """Convert parameter dictionary to filename suffix.

        Args:
            params: Parameter dictionary

        Returns:
            Formatted string for filename suffix
        """
        if not params:
            return ""

        parts = []
        for key, value in sorted(params.items()):
            # Handle different value types
            if value is None:
                continue  # Skip None values
            elif isinstance(value, str) and ('/' in value or '\\' in value):
                # Path parameter: extract stem (filename without extension)
                value_str = Path(value).stem
            elif isinstance(value, float):
                # Float: format and remove decimal point
                value_str = f"{value:.2f}".replace('.', '')
            elif isinstance(value, bool):
                # Boolean: convert to 0/1
                value_str = '1' if value else '0'
            elif isinstance(value, (list, tuple)):
                # List/tuple: convert all to strings and join
                value_str = '-'.join(str(v) for v in value)
            else:
                # Default: convert to string
                value_str = str(value)

            # Append key + value
            parts.append(f"{key}{value_str}")

        return "_".join(parts)

    def _load_from_cache(self, cache_path: Path) -> Dict[str, Any]:
        """Load feature data from cache file.

        Args:
            cache_path: Path to cache file

        Returns:
            Dictionary containing 'features' and 'feature_names'
        """
        import warnings

        try:
            # Load numpy array
            features = np.load(cache_path, allow_pickle=True)

            # Try to load companion metadata file for feature names
            metadata_path = cache_path.with_suffix('.meta.npy')
            if metadata_path.exists():
                metadata = np.load(metadata_path, allow_pickle=True).item()
                feature_names = metadata.get('feature_names', [])
            else:
                feature_names = []

            return {
                'features': features,
                'feature_names': feature_names,
            }
        except Exception as e:
            warnings.warn(f"Failed to load cache from {cache_path}: {e}")
            raise

    def _save_to_cache(
        self, cache_path: Path, features_data: Dict, extractor: Any = None
    ) -> None:
        """Save feature data to cache file.

        Args:
            cache_path: Path to cache file
            features_data: Dictionary containing 'features' and 'feature_names'
            extractor: Optional feature extractor instance (for saving point cloud data)
        """
        try:
            # Save features as numpy array
            features = features_data['features']
            np.save(cache_path, features)
            print(cache_path)

            # Save feature names in companion metadata file
            feature_names = features_data.get('feature_names', [])
            if feature_names:
                metadata = {'feature_names': feature_names}
                metadata_path = cache_path.with_suffix('.meta.npy')
                np.save(metadata_path, metadata)

            # Save sample IDs to cache directory (only once per directory)
            self._save_sample_ids_to_cache_dir(cache_path.parent)

            # Save PCA model if extractor has one (e.g. SOAP)
            if extractor is not None and getattr(extractor, 'pca_model', None) is not None:
                import joblib
                pca_path = cache_path.with_suffix('.pca.joblib')
                joblib.dump(extractor.pca_model, pca_path)

            # Save 3D point cloud data if extractor has it (for 2D projection features)
            if extractor is not None and hasattr(extractor, 'has_point_cloud_cache'):
                if extractor.has_point_cloud_cache():
                    self._save_point_cloud_cache(cache_path, extractor)

        except Exception as e:
            import warnings
            warnings.warn(f"Failed to save cache to {cache_path}: {e}")

    def _save_point_cloud_cache(self, cache_path: Path, extractor: Any) -> None:
        """Save 3D point cloud data for 2D projection features.

        Args:
            cache_path: Path to the main cache file (used to derive .points.npy path)
            extractor: Feature extractor with point cloud cache
        """
        try:
            point_cloud_data = extractor.get_point_cloud_cache()
            if not point_cloud_data:
                return

            # Save as .points.npy alongside the main cache file
            points_path = cache_path.with_suffix('.points.npy')
            np.save(points_path, np.array(point_cloud_data, dtype=object))
            print(f"Saved point cloud data to {points_path}")

            # Clear the cache after saving to free memory
            extractor.clear_point_cloud_cache()

        except Exception as e:
            import warnings
            warnings.warn(f"Failed to save point cloud cache: {e}")

    def _save_sample_ids_to_cache_dir(self, cache_dir: Path) -> None:
        """Save sample IDs to cache directory if not already present.

        This creates a sample_ids.npy file in the cache directory containing
        the compound_id for each sample, enabling the feature viewer to map
        feature rows to meaningful sample identifiers.

        Args:
            cache_dir: Path to the cache directory
        """
        sample_ids_path = cache_dir / "sample_ids.npy"

        # Only save if file doesn't exist yet
        if sample_ids_path.exists():
            return

        try:
            # Collect compound IDs from all valid samples
            sample_ids = []
            for idx in range(len(self._data_loader)):
                compound_id = self._data_loader.get_compound_ids(idx)
                sample_ids.append(compound_id)

            # Save as numpy array
            np.save(sample_ids_path, np.array(sample_ids, dtype=object))
            print(f"Saved sample IDs to {sample_ids_path}")

        except Exception as e:
            import warnings
            warnings.warn(f"Failed to save sample IDs to {sample_ids_path}: {e}")

    def export_fold_splits_to_txt(self, output_path: str) -> None:
        """Export 5-fold test indices to a text file.

        Format per fold:
            # fold 0 test indices
            idx:compound_id:fe_idx idx:compound_id:fe_idx ...

        Rare samples (always in training) are listed in a header comment.

        Args:
            output_path: Path to the output text file.
        """
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        def _format_sample(idx: int) -> str:
            meta = self._data_loader.meta_data[idx]
            cid = meta.get('compound_id', '?')
            fe = meta.get('fe_idx')
            if fe is not None:
                return f"{idx}:{cid}:{fe}"
            return f"{idx}:{cid}"

        with open(output, 'w', encoding='utf-8') as f:
            # Write rare sample indices if any
            if hasattr(self, 'rare_sample_indices') and self.rare_sample_indices:
                rare_str = ' '.join(
                    _format_sample(i) for i in self.rare_sample_indices
                )
                f.write(f"# rare (always train): {rare_str}\n")

            for fold_idx, (_, test_idx) in enumerate(self.split_folds.split()):
                f.write(f"# fold {fold_idx} test indices\n")
                f.write(' '.join(_format_sample(i) for i in test_idx) + '\n')

        print(f"Fold splits exported to {output}")
        assert 0, "export_fold_splits_to_txt done, exiting."
