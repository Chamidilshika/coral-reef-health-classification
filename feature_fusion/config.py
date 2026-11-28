from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASETS = [
    "kaggle_only",
    "self_collected_only",
    "combined"
]

SPLITS = ["train", "val", "test"]

FEATURE_DIR = (
    PROJECT_ROOT /
    "outputs" /
    "extracted_features"
)

FUSED_OUTPUT_DIR = (
    PROJECT_ROOT /
    "outputs" /
    "fused_features"
)

FEATURE_DIMENSIONS = {
    "resnet50": 2048,
    "efficientnet_b0": 1280,
    "vit_small": 384
}

FUSION_COMBINATIONS = {
    "resnet50_efficientnet_b0": [
        "resnet50",
        "efficientnet_b0"
    ],

    "resnet50_vit_small": [
        "resnet50",
        "vit_small"
    ],

    "efficientnet_b0_vit_small": [
        "efficientnet_b0",
        "vit_small"
    ],

    "tri_hybrid": [
        "resnet50",
        "efficientnet_b0",
        "vit_small"
    ]
}

EXPECTED_SPLIT_COUNTS = {
    "kaggle_only": {
        "train": 634,
        "val": 136,
        "test": 137
    },

    "self_collected_only": {
        "train": 225,
        "val": 49,
        "test": 49
    },

    "combined": {
        "train": 859,
        "val": 185,
        "test": 186
    }
}

CLASS_TO_IDX = {
    "bleached": 0,
    "healthy": 1
}
