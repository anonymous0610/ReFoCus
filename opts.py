"""Command-line arguments for ReFoCus inference."""

import argparse

SUPPORTED_DATASETS = ["lvis", "coco", "pascal5i", "fss1000", "suim", "isaid", "deepglobe",
                      "paco_part", "pascal_part", "celebamask", "permis", "perseg",
                      "davis2016", "davis2017", "usis10k", "spair_seg", "isic", "lung"]


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("ReFoCus inference", add_help=False)

    # Model (INSID3 settings, kept unchanged)
    parser.add_argument("--model-size", default="large", choices=["small", "base", "large"], help="DINOv3 backbone size")
    parser.add_argument("--image-size", default=1024, type=int, help="Input image resolution")
    parser.add_argument("--no-crf", dest="crf_mask_refinement", action="store_false",
                        help="Disable CRF mask refinement (enabled by default)")
    parser.add_argument("--crf-size", default=640, type=int, help="Spatial resolution used for CRF mask refinement")
    parser.add_argument("--svd-comps", default=500, type=int, help="Number of SVD components for positional debiasing")
    parser.add_argument("--tau", default=0.6, type=float, help="Clustering distance threshold")
    parser.add_argument("--merge-thresh", default=0.2, type=float, help="Cluster aggregation threshold")

    # Episode
    parser.add_argument("--shots", default=1, type=int, help="Number of reference images (shots)")

    # Dataset
    parser.add_argument("--dataset", default="coco", choices=SUPPORTED_DATASETS, help="Benchmark")
    parser.add_argument("--data-root", default="data", help="Root directory of datasets")
    parser.add_argument("--fold", default=0, type=int, help="Fold index for benchmarks with folds")
    parser.add_argument("--deepglobe-episodes", default=600, type=int, help="DeepGlobe episodes")

    # Runtime
    parser.add_argument("--output-dir", default="output", help="Directory for logs and results")
    parser.add_argument("--exp-name", default="refocus", help="Run name")
    parser.add_argument("--device", default="cuda", help="Device to use (cuda or cpu)")
    parser.add_argument("--seed", default=0, type=int, help="Random seed")
    parser.add_argument("--num-workers", default=0, type=int, help="Number of data loading workers")
    parser.add_argument("--save-episodes", action="store_true", help="Write per-episode results to episodes.csv")

    return parser
