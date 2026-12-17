import argparse
import json
import time
from pathlib import Path

import torch

try:
    from .config import get_config, get_supported_datasets
    from .data_loader import load_split
    from .evaluation import evaluate_splits
    from .trainer import GEMTrainer
    from .utils import set_random_seed
except ImportError:
    from config import get_config, get_supported_datasets
    from data_loader import load_split
    from evaluation import evaluate_splits
    from trainer import GEMTrainer
    from utils import set_random_seed


# Default experiment: edit these values or use the matching command-line options.
DATASET = "Web"
SEED = 10
GPU = 0
evaluate_scope = "onlyUnseenSamples"  # "allSamples" also includes the training split.


def build_parser():
    parser = argparse.ArgumentParser(description="GEM split-protocol reproduction")
    parser.add_argument("--dataset", default=DATASET, choices=get_supported_datasets())
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--gpu", type=int, default=GPU)
    parser.add_argument(
        "--evaluate_scope", choices=("allSamples", "onlyUnseenSamples"), default=evaluate_scope
    )
    return parser


def select_device(gpu):
    if not torch.cuda.is_available():
        return torch.device("cpu")
    torch.cuda.set_device(gpu)
    return torch.device(f"cuda:{gpu}")


def create_run_directory(config):
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    root = Path(__file__).resolve().parent / "results"
    run_directory = root / f"{config.dataset}_seed{config.seed}_{timestamp}"
    suffix = 1
    while run_directory.exists():
        run_directory = root / f"{config.dataset}_seed{config.seed}_{timestamp}_{suffix:02d}"
        suffix += 1
    run_directory.mkdir(parents=True)
    return run_directory


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def mean_split_metrics(split_results):
    return {
        name: round(sum(result[name] for result in split_results) / len(split_results), 2)
        for name in ("acc", "nmi", "ari")
    }


def run_experiment(config, device):
    config.evaluate_scope = getattr(config, "evaluate_scope", evaluate_scope)
    # Split 0 is the paper's first subset and is always the only training split.
    set_random_seed(config.seed, config.torch_seed)
    dataset, dimensions, view_count, sample_count, class_count = load_split(config, 0)
    print(
        f"dataset={config.dataset} seed={config.seed} train_split=0 "
        f"split_count={config.split_count} split_seed={config.split_seed} "
        f"evaluate_scope={config.evaluate_scope}"
    )
    print(
        f"dimensions={dimensions} views={view_count} "
        f"samples={sample_count} classes={class_count}"
    )

    trainer = GEMTrainer(
        config,
        dataset,
        dimensions,
        view_count,
        sample_count,
        class_count,
        device,
    )
    model = trainer.train()
    split_results, overall = evaluate_splits(model, config, device)

    run_directory = create_run_directory(config)
    summary = {
        "dataset": config.dataset,
        "seed": config.seed,
        "gpu": config.gpu,
        "split_count": config.split_count,
        "split_seed": config.split_seed,
        "evaluate_scope": config.evaluate_scope,
        "evaluation": "split_local_kmeans_with_q_alignment",
        "training_loss": trainer.last_loss,
        "split_results": split_results,
        # The split mean is diagnostic. Overall metrics use pooled predictions.
        "split_mean": mean_split_metrics(split_results),
        "overall_metrics": overall,
    }
    save_json(run_directory / "config.json", vars(config))
    save_json(run_directory / "summary.json", summary)
    print(
        "Overall: ACC={:.2f} NMI={:.2f} ARI={:.2f}".format(
            overall["acc"], overall["nmi"], overall["ari"]
        )
    )
    print(f"results={run_directory}")
    return overall


def main(argv=None):
    start_time = time.time()
    command_line = build_parser().parse_args(argv)
    config = get_config(command_line.dataset, command_line.seed)
    config.gpu = command_line.gpu
    config.evaluate_scope = command_line.evaluate_scope
    metrics = run_experiment(config, select_device(config.gpu))
    print(f"total_time_seconds={time.time() - start_time:.2f}")
    return metrics


if __name__ == "__main__":
    main()
