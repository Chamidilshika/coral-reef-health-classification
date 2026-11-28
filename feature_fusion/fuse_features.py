import json
import argparse

import numpy as np

from feature_fusion.config import (
    DATASETS,
    SPLITS,
    FEATURE_DIR,
    FUSED_OUTPUT_DIR,
    FEATURE_DIMENSIONS,
    FUSION_COMBINATIONS,
    EXPECTED_SPLIT_COUNTS
)


# Load sample manifest

def load_manifest(dataset_name):

    manifest_path = (
        FEATURE_DIR /
        dataset_name /
        "sample_manifest.json"
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Sample manifest not found: {manifest_path}"
        )

    with open(
        manifest_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# Load features and labels

def load_model_features(
    dataset_name,
    model_name,
    split
):

    model_dir = (
        FEATURE_DIR /
        dataset_name /
        model_name
    )

    feature_path = (
        model_dir /
        f"{split}_features.npy"
    )

    label_path = (
        model_dir /
        f"{split}_labels.npy"
    )

    if not feature_path.exists():
        raise FileNotFoundError(
            f"Feature file missing: {feature_path}"
        )

    if not label_path.exists():
        raise FileNotFoundError(
            f"Label file missing: {label_path}"
        )

    features = np.load(
        feature_path,
        allow_pickle=False
    )

    labels = np.load(
        label_path,
        allow_pickle=False
    )

    return features, labels


# Validate individual feature matrices

def validate_features(
    dataset_name,
    model_name,
    split,
    features,
    labels
):

    expected_count = (
        EXPECTED_SPLIT_COUNTS[dataset_name][split]
    )

    expected_dimension = (
        FEATURE_DIMENSIONS[model_name]
    )

    expected_shape = (
        expected_count,
        expected_dimension
    )

    if features.shape != expected_shape:
        raise ValueError(
            f"Incorrect feature shape for "
            f"{dataset_name}/{model_name}/{split}. "
            f"Expected {expected_shape}, "
            f"found {features.shape}"
        )

    if labels.shape != (expected_count,):
        raise ValueError(
            f"Incorrect label shape for "
            f"{dataset_name}/{model_name}/{split}. "
            f"Expected {(expected_count,)}, "
            f"found {labels.shape}"
        )

    if not np.isfinite(features).all():
        raise ValueError(
            f"NaN or infinite values found in "
            f"{dataset_name}/{model_name}/{split}"
        )

    if not np.isin(labels, [0, 1]).all():
        raise ValueError(
            f"Unexpected class labels in "
            f"{dataset_name}/{model_name}/{split}"
        )


# Verify labels and sample ordering

def validate_alignment(
    dataset_name,
    split,
    model_data,
    manifest
):

    reference_labels = None

    expected_manifest_labels = np.asarray(
        manifest[split]["labels"],
        dtype=np.int64
    )

    expected_manifest_paths = (
        manifest[split]["image_paths"]
    )

    if len(expected_manifest_paths) != len(
        expected_manifest_labels
    ):
        raise ValueError(
            f"Manifest path/label count mismatch: "
            f"{dataset_name}/{split}"
        )

    for model_name, (features, labels) in (
        model_data.items()
    ):

        if not np.array_equal(
            labels,
            expected_manifest_labels
        ):
            raise ValueError(
                f"Manifest label mismatch: "
                f"{dataset_name}/{model_name}/{split}"
            )

        if reference_labels is None:

            reference_labels = labels.copy()

        elif not np.array_equal(
            labels,
            reference_labels
        ):

            raise ValueError(
                f"Label alignment failed: "
                f"{dataset_name}/{split}"
            )

    return reference_labels


# Fuse features

def concatenate_features(
    model_data,
    model_names
):

    feature_matrices = []

    for model_name in model_names:

        features, _ = model_data[model_name]

        feature_matrices.append(features)

    fused_features = np.concatenate(
        feature_matrices,
        axis=1
    ).astype(np.float32)

    expected_dimension = sum(
        FEATURE_DIMENSIONS[name]
        for name in model_names
    )

    if fused_features.shape[1] != expected_dimension:
        raise ValueError(
            f"Incorrect fused feature dimension. "
            f"Expected {expected_dimension}, "
            f"found {fused_features.shape[1]}"
        )

    return fused_features


# Save fused features

def save_fused_features(
    dataset_name,
    combination_name,
    split,
    features,
    labels
):

    output_dir = (
        FUSED_OUTPUT_DIR /
        dataset_name /
        combination_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        output_dir / f"{split}_features.npy",
        features
    )

    np.save(
        output_dir / f"{split}_labels.npy",
        labels
    )

    print(
        f"Saved {dataset_name}/{combination_name}/{split} "
        f"| Features: {features.shape} "
        f"| Labels: {labels.shape}"
    )


# Process one dataset

def process_dataset(dataset_name):

    print("\n" + "=" * 70)
    print(f"FEATURE-LEVEL FUSION: {dataset_name}")
    print("=" * 70)

    manifest = load_manifest(dataset_name)

    for split in SPLITS:

        print("\n" + "-" * 55)
        print(f"PROCESSING SPLIT: {split}")
        print("-" * 55)

        model_data = {}

        # Load and validate all three architectures

        for model_name in FEATURE_DIMENSIONS:

            features, labels = load_model_features(
                dataset_name,
                model_name,
                split
            )

            validate_features(
                dataset_name,
                model_name,
                split,
                features,
                labels
            )

            model_data[model_name] = (
                features,
                labels
            )

            print(
                f"{model_name}: "
                f"{features.shape}"
            )

        # Verify that all models represent

        reference_labels = validate_alignment(
            dataset_name,
            split,
            model_data,
            manifest
        )

        # Generate pairwise and tri-hybrid fusion

        for combination_name, model_names in (
            FUSION_COMBINATIONS.items()
        ):

            fused_features = concatenate_features(
                model_data,
                model_names
            )

            save_fused_features(
                dataset_name,
                combination_name,
                split,
                fused_features,
                reference_labels
            )

    print(
        f"\nCompleted fusion for {dataset_name}."
    )

# Main

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Perform pairwise and tri-hybrid "
            "feature-level fusion."
        )
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=DATASETS + ["all"]
    )

    args = parser.parse_args()

    selected_datasets = (
        DATASETS
        if args.dataset == "all"
        else [args.dataset]
    )

    for dataset_name in selected_datasets:

        process_dataset(dataset_name)

    print("\n" + "=" * 70)
    print("ALL REQUESTED FEATURE FUSION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
