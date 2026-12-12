"""Train, evaluate, and profile pet-breed classifiers on Oxford-IIIT Pet."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DEFAULT_DATA_ROOT = os.path.join(PROJECT_ROOT, "datasets")
DEFAULT_OUTPUT = os.path.join(
    PROJECT_ROOT, "experiments", "results", "dataset_evaluation"
)
RESULTS_ROOT = os.path.join(PROJECT_ROOT, "experiments", "results")
MODEL_IDS = ("mobilenet_v3_small", "resnet18")
DATASET_NAME = "Oxford-IIIT Pet Dataset"
DATASET_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
TRAINING_SEED = 42
DEFAULT_EPOCHS = 5
DEFAULT_BATCH_SIZE = 16
DEFAULT_VALIDATION_FRACTION = 0.2
DEFAULT_LATENCY_SAMPLES = 200
DEFAULT_WARMUP_SAMPLES = 10
IMAGE_SIZE = 224
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)

ARCHIVE_MD5 = {
    "images.tar.gz": "5c4f3ee8e5d25df40f4fd59a7f44e54c",
    "annotations.tar.gz": "95a8c909bbe2e81eed6a22bccdf3f68f",
}


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def md5_file(path: str) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: Sequence[float], percentile_value: float) -> float:
    if not values:
        raise ValueError("Cannot calculate a percentile from no values")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * percentile_value / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return (
        ordered[lower] * (upper - position)
        + ordered[upper] * (position - lower)
    )


def set_random_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def stratified_split_indices(
    labels: Sequence[int], validation_fraction: float, seed: int
) -> Tuple[List[int], List[int]]:
    from sklearn.model_selection import train_test_split

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    indexes = list(range(len(labels)))
    train_indexes, validation_indexes = train_test_split(
        indexes,
        test_size=validation_fraction,
        random_state=seed,
        stratify=list(labels),
    )
    return sorted(train_indexes), sorted(validation_indexes)


def _write_csv(path: str, fieldnames: Sequence[str], rows: Iterable[Dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _sample_id(image_path: Path) -> str:
    return image_path.stem


def _verify_image_files(image_paths: Sequence[Path]) -> None:
    from PIL import Image

    bad_images = []
    for path in image_paths:
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            bad_images.append(f"{path.name}: {type(exc).__name__}: {exc}")
    if bad_images:
        raise RuntimeError(
            "Oxford-IIIT Pet contains unreadable images: " + "; ".join(bad_images[:10])
        )


def prepare_dataset(
    data_root: str,
    output_dir: str,
    seed: int,
    validation_fraction: float,
    download: bool = True,
) -> Dict:
    """Download via torchvision's official URLs/checksums and create audited splits."""
    from torchvision.datasets import OxfordIIITPet

    trainval = OxfordIIITPet(
        root=data_root,
        split="trainval",
        target_types="category",
        download=download,
    )
    official_test = OxfordIIITPet(
        root=data_root,
        split="test",
        target_types="category",
        download=False,
    )
    if len(trainval.classes) != 37 or len(official_test.classes) != 37:
        raise RuntimeError(
            "Expected the official 37 Oxford-IIIT Pet categories; got "
            f"{len(trainval.classes)} trainval and {len(official_test.classes)} test"
        )
    if trainval.classes != official_test.classes:
        raise RuntimeError("Trainval and official-test class mappings differ")

    trainval_paths = list(trainval._images)
    test_paths = list(official_test._images)
    if any(label < 0 or label >= 37 for label in trainval._labels + official_test._labels):
        raise RuntimeError("Oxford annotations contain a class ID outside 0..36")
    for paths, labels, split_name in (
        (trainval_paths, trainval._labels, "trainval"),
        (test_paths, official_test._labels, "test"),
    ):
        for path, label in zip(paths, labels):
            filename_class = " ".join(
                part.title()
                for part in path.stem.rsplit("_", 1)[0].split("_")
            )
            if filename_class != trainval.classes[int(label)]:
                raise RuntimeError(
                    f"Official annotation class mismatch in {split_name}: "
                    f"{path.name} maps to {trainval.classes[int(label)]!r}, "
                    f"filename identifies {filename_class!r}"
                )
    trainval_ids = [_sample_id(path) for path in trainval_paths]
    test_ids = [_sample_id(path) for path in test_paths]
    if len(set(trainval_ids)) != len(trainval_ids):
        raise RuntimeError("Duplicate image IDs found in official trainval split")
    if len(set(test_ids)) != len(test_ids):
        raise RuntimeError("Duplicate image IDs found in official test split")
    overlap = set(trainval_ids).intersection(test_ids)
    if overlap:
        raise RuntimeError(
            f"Official trainval and test splits overlap: {sorted(overlap)[:5]}"
        )

    train_indexes, validation_indexes = stratified_split_indices(
        trainval._labels, validation_fraction, seed
    )
    train_ids = {trainval_ids[index] for index in train_indexes}
    validation_ids = {trainval_ids[index] for index in validation_indexes}
    if train_ids.intersection(validation_ids):
        raise RuntimeError("Training and validation image IDs overlap")
    if train_ids.union(validation_ids) != set(trainval_ids):
        raise RuntimeError("Training and validation do not partition official trainval")

    class_names = list(trainval.classes)
    image_paths = trainval_paths + test_paths
    _verify_image_files(image_paths)

    pet_root = Path(trainval._base_folder)
    archive_hashes = {}
    for filename, expected_md5 in ARCHIVE_MD5.items():
        archive_path = pet_root / filename
        if archive_path.is_file():
            observed_md5 = md5_file(str(archive_path))
            if observed_md5 != expected_md5:
                raise RuntimeError(
                    f"Official archive checksum mismatch for {filename}: "
                    f"expected {expected_md5}, got {observed_md5}"
                )
            archive_hashes[filename] = {
                "md5": observed_md5,
                "sha256": sha256_file(str(archive_path)),
                "bytes": archive_path.stat().st_size,
            }
        else:
            archive_hashes[filename] = {
                "md5": None,
                "sha256": None,
                "bytes": None,
                "note": "Archive not retained in the cache; extracted images were verified.",
            }

    os.makedirs(output_dir, exist_ok=True)

    def split_rows(paths, labels, indexes, split):
        return [
            {
                "sample_id": _sample_id(paths[index]),
                "image_path": os.path.relpath(
                    str(paths[index]), os.path.abspath(output_dir)
                ),
                "ground_truth_label": class_names[int(labels[index])],
                "label_index": int(labels[index]),
                "split": split,
            }
            for index in indexes
        ]

    train_rows = split_rows(
        trainval_paths,
        trainval._labels,
        train_indexes,
        "train",
    )
    validation_rows = split_rows(
        trainval_paths,
        trainval._labels,
        validation_indexes,
        "validation",
    )
    test_rows = split_rows(
        test_paths,
        official_test._labels,
        list(range(len(official_test))),
        "test",
    )
    manifest_columns = (
        "sample_id",
        "image_path",
        "ground_truth_label",
        "label_index",
        "split",
    )
    for split, rows in (
        ("train", train_rows),
        ("validation", validation_rows),
        ("test", test_rows),
    ):
        _write_csv(
            os.path.join(output_dir, f"{split}_manifest.csv"),
            manifest_columns,
            rows,
        )

    class_counts = {
        split: {
            class_name: sum(row["ground_truth_label"] == class_name for row in rows)
            for class_name in class_names
        }
        for split, rows in (
            ("train", train_rows),
            ("validation", validation_rows),
            ("test", test_rows),
        )
    }
    annotations = {
        split: sha256_file(str(pet_root / "annotations" / f"{split}.txt"))
        for split in ("trainval", "test")
    }
    manifest = {
        "dataset_name": DATASET_NAME,
        "dataset_source": DATASET_URL,
        "license": "Creative Commons Attribution-ShareAlike 4.0 International",
        "license_url": LICENSE_URL,
        "dataset_citation": (
            "Parkhi, Omkar M., et al. 'Cats and Dogs.' IEEE Conference on "
            "Computer Vision and Pattern Recognition, 2012."
        ),
        "official_train_split": "trainval",
        "official_test_split": "test",
        "train_validation_method": "stratified train_test_split of official trainval",
        "validation_fraction": validation_fraction,
        "random_seed": seed,
        "class_names": class_names,
        "class_count": len(class_names),
        "split_counts": {
            "train": len(train_rows),
            "validation": len(validation_rows),
            "test": len(test_rows),
        },
        "class_counts": class_counts,
        "official_annotation_sha256": annotations,
        "official_archive_hashes": archive_hashes,
        "verified_image_count": len(image_paths),
        "split_ids_sha256": {
            "train": hashlib.sha256("\n".join(sorted(train_ids)).encode()).hexdigest(),
            "validation": hashlib.sha256(
                "\n".join(sorted(validation_ids)).encode()
            ).hexdigest(),
            "test": hashlib.sha256("\n".join(sorted(test_ids)).encode()).hexdigest(),
        },
        "no_split_overlap": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = os.path.join(output_dir, "dataset_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return {
        "trainval_dataset": trainval,
        "test_dataset": official_test,
        "train_indexes": train_indexes,
        "validation_indexes": validation_indexes,
        "class_names": class_names,
        "manifest": manifest,
        "manifest_path": manifest_path,
    }


class PetImageDataset:
    def __init__(self, base_dataset, indexes: Sequence[int], transform):
        self.base_dataset = base_dataset
        self.indexes = list(indexes)
        self.transform = transform

    def __len__(self):
        return len(self.indexes)

    def __getitem__(self, item):
        from PIL import Image

        base_index = self.indexes[item]
        path = self.base_dataset._images[base_index]
        label = int(self.base_dataset._labels[base_index])
        with Image.open(path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, label

    def record(self, item):
        base_index = self.indexes[item]
        return {
            "sample_id": _sample_id(self.base_dataset._images[base_index]),
            "image_path": str(self.base_dataset._images[base_index]),
            "label_index": int(self.base_dataset._labels[base_index]),
        }


def image_transforms(training: bool = False):
    from torchvision import transforms

    normalization = transforms.Normalize(IMAGE_MEAN, IMAGE_STD)
    if training:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            normalization,
        ])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        normalization,
    ])


def build_pet_model(model_id: str, class_count: int, pretrained: bool):
    import torch.nn as nn
    from torchvision.models import (
        MobileNet_V3_Small_Weights,
        ResNet18_Weights,
        mobilenet_v3_small,
        resnet18,
    )

    if model_id == "mobilenet_v3_small":
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = mobilenet_v3_small(weights=weights)
        model.classifier[-1] = nn.Linear(
            model.classifier[-1].in_features, class_count
        )
        for parameter in model.features.parameters():
            parameter.requires_grad = False
        for parameter in model.classifier.parameters():
            parameter.requires_grad = True
        return model
    if model_id == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, class_count)
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name.startswith("fc.")
        return model
    raise ValueError(f"Unsupported Oxford pets model: {model_id}")


def _backbone_eval(model, model_id: str) -> None:
    model.train()
    if model_id == "mobilenet_v3_small":
        model.features.eval()
    else:
        for name in (
            "conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "avgpool"
        ):
            getattr(model, name).eval()


def _is_cuda_oom(error: BaseException) -> bool:
    import torch

    return isinstance(error, torch.cuda.OutOfMemoryError) or (
        isinstance(error, RuntimeError)
        and "out of memory" in str(error).lower()
        and "cuda" in str(error).lower()
    )


def _validation_epoch(model, loader, device, criterion, class_count):
    import torch

    model.eval()
    loss_total = 0.0
    correct = 0
    top5_correct = 0
    sample_count = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            labels = labels.to(device, non_blocking=(device.type == "cuda"))
            logits = model(images)
            loss_total += float(criterion(logits, labels).item()) * len(labels)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            top5 = logits.topk(min(5, class_count), dim=1).indices
            top5_correct += int((top5 == labels.unsqueeze(1)).any(dim=1).sum().item())
            sample_count += len(labels)
    return {
        "loss": loss_total / sample_count,
        "top1_accuracy_pct": 100.0 * correct / sample_count,
        "top5_accuracy_pct": 100.0 * top5_correct / sample_count,
        "sample_count": sample_count,
    }


def _train_once(
    model_id: str,
    class_count: int,
    train_dataset,
    validation_dataset,
    device_name: str,
    batch_size: int,
    epochs: int,
    seed: int,
    num_workers: int,
    checkpoint_path: str,
) -> Dict:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    set_random_seed(seed)
    device = torch.device(device_name)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_pet_model(model_id, class_count, pretrained=True).to(device)
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable_parameters, lr=1e-3, weight_decay=1e-4
    )
    criterion = nn.CrossEntropyLoss()
    history = []
    best_key = (-1.0, float("inf"))
    best_checkpoint = None

    for epoch in range(1, epochs + 1):
        _backbone_eval(model, model_id)
        epoch_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            labels = labels.to(device, non_blocking=(device.type == "cuda"))
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(labels)
            seen += len(labels)

        validation_metrics = _validation_epoch(
            model, validation_loader, device, criterion, class_count
        )
        row = {
            "epoch": epoch,
            "training_loss": epoch_loss / seen,
            "validation_loss": validation_metrics["loss"],
            "validation_top1_accuracy_pct": validation_metrics["top1_accuracy_pct"],
            "validation_top5_accuracy_pct": validation_metrics["top5_accuracy_pct"],
            "batch_size": batch_size,
            "device": device_name,
        }
        history.append(row)
        print(
            f"{model_id} epoch {epoch}/{epochs}: "
            f"train_loss={row['training_loss']:.4f}, "
            f"validation_top1={row['validation_top1_accuracy_pct']:.2f}%"
        )

        key = (row["validation_top1_accuracy_pct"], -row["validation_loss"])
        if key > best_key:
            best_key = key
            best_checkpoint = {
                "format_version": 1,
                "model_id": model_id,
                "dataset_name": DATASET_NAME,
                "class_names": None,
                "num_classes": class_count,
                "model_state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "selected_epoch": epoch,
                "training_seed": seed,
                "batch_size": batch_size,
                "validation_metrics": validation_metrics,
                "preprocessing": {
                    "resize_short_edge": 256,
                    "center_crop": IMAGE_SIZE,
                    "mean": list(IMAGE_MEAN),
                    "std": list(IMAGE_STD),
                },
                "pretrained_weights": (
                    "MobileNet_V3_Small_Weights.DEFAULT"
                    if model_id == "mobilenet_v3_small"
                    else "ResNet18_Weights.DEFAULT"
                ),
                "training_method": "freeze_backbone_and_fine_tune_classifier_head",
            }

    if best_checkpoint is None:
        raise RuntimeError(f"No validation checkpoint was produced for {model_id}")
    torch.save(best_checkpoint, checkpoint_path)
    del model, optimizer, train_loader, validation_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "device": device_name,
        "batch_size": batch_size,
        "epochs_completed": len(history),
        "selected_epoch": best_checkpoint["selected_epoch"],
        "best_validation_metrics": best_checkpoint["validation_metrics"],
        "history": history,
    }


def train_with_batch_fallback(
    model_id: str,
    class_names: Sequence[str],
    train_dataset,
    validation_dataset,
    device_name: str,
    initial_batch_size: int,
    epochs: int,
    seed: int,
    num_workers: int,
    checkpoint_path: str,
) -> Dict:
    import torch

    requested_device = device_name
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but CUDA is unavailable")

    batch_size = initial_batch_size
    batch_size_retries = 0
    while True:
        try:
            result = _train_once(
                model_id,
                len(class_names),
                train_dataset,
                validation_dataset,
                device_name,
                batch_size,
                epochs,
                seed,
                num_workers,
                checkpoint_path,
            )
            result["requested_device"] = requested_device
            result["batch_size_retries"] = batch_size_retries
            result["cpu_fallback"] = device_name == "cpu" and requested_device != "cpu"
            break
        except RuntimeError as exc:
            if device_name != "cuda" or not _is_cuda_oom(exc):
                raise
            torch.cuda.empty_cache()
            if batch_size > 1:
                batch_size = max(1, batch_size // 2)
                batch_size_retries += 1
                print(
                    f"CUDA out of memory while training {model_id}; "
                    f"retrying with batch size {batch_size}"
                )
                continue
            device_name = "cpu"
            batch_size = min(initial_batch_size, 8)
            batch_size_retries += 1
            print(
                f"CUDA out of memory at batch size 1 for {model_id}; "
                f"retrying training on CPU with batch size {batch_size}"
            )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint["class_names"] = list(class_names)
    torch.save(checkpoint, checkpoint_path)
    result["checkpoint_sha256"] = sha256_file(checkpoint_path)
    result["checkpoint_size_bytes"] = os.path.getsize(checkpoint_path)
    return result


def load_pet_checkpoint(model_id: str, checkpoint_path: str, device_name: str):
    import torch

    started = time.perf_counter()
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    class_names = checkpoint.get("class_names")
    if (
        checkpoint.get("model_id") != model_id
        or checkpoint.get("dataset_name") != DATASET_NAME
        or not isinstance(class_names, list)
        or len(class_names) != 37
        or checkpoint.get("num_classes") != 37
    ):
        raise RuntimeError(f"Invalid Oxford-IIIT Pet checkpoint: {checkpoint_path}")
    model = build_pet_model(model_id, len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(torch.device(device_name))
    model.eval()
    if device_name == "cuda":
        torch.cuda.synchronize()
    load_ms = (time.perf_counter() - started) * 1000.0
    return model, class_names, checkpoint, load_ms


def _sync_if_cuda(device_name: str) -> None:
    import torch

    if device_name == "cuda":
        torch.cuda.synchronize()


def _run_one(model, tensor, device_name: str):
    import torch

    device = torch.device(device_name)
    batch = tensor.unsqueeze(0).to(device, non_blocking=(device_name == "cuda"))
    _sync_if_cuda(device_name)
    started = time.perf_counter()
    with torch.inference_mode():
        logits = model(batch)
    _sync_if_cuda(device_name)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return logits[0].detach().cpu(), elapsed_ms


def _warm_model(model, tensors, device_name: str) -> float:
    started = time.perf_counter()
    for tensor in tensors:
        _run_one(model, tensor, device_name)
    return (time.perf_counter() - started) * 1000.0


def measure_latency(
    model_id: str,
    checkpoint_path: str,
    validation_dataset: PetImageDataset,
    selected_indexes: Sequence[int],
    requested_device: str,
    warmup_count: int,
) -> Tuple[Dict, List[float]]:
    import torch

    device_name = requested_device
    try:
        model, _, _, load_ms = load_pet_checkpoint(
            model_id, checkpoint_path, device_name
        )
        tensors = [validation_dataset[index][0] for index in selected_indexes]
        if not tensors:
            raise RuntimeError("No validation images selected for latency measurement")
        actual_warmup = min(warmup_count, len(tensors))
        warmup_ms = _warm_model(
            model, tensors[:actual_warmup], device_name
        )
        if device_name == "cuda":
            torch.cuda.reset_peak_memory_stats()
        latencies = [
            _run_one(model, tensor, device_name)[1]
            for tensor in tensors
        ]
        peak_memory_mb = (
            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            if device_name == "cuda" else None
        )
        allocated_memory_mb = (
            torch.cuda.memory_allocated() / (1024.0 * 1024.0)
            if device_name == "cuda" else None
        )
        row = {
            "model_id": model_id,
            "model_name": (
                "MobileNetV3-Small"
                if model_id == "mobilenet_v3_small" else "ResNet18"
            ),
            "requested_device": requested_device,
            "execution_device": device_name,
            "sample_count": len(latencies),
            "model_loading_time_ms": load_ms,
            "warmup_count": actual_warmup,
            "warmup_time_ms": warmup_ms,
            "mean_inference_latency_ms": statistics.mean(latencies),
            "median_inference_latency_ms": statistics.median(latencies),
            "p95_inference_latency_ms": percentile(latencies, 95),
            "p99_inference_latency_ms": percentile(latencies, 99),
            "standard_deviation_ms": (
                statistics.stdev(latencies) if len(latencies) > 1 else 0.0
            ),
            "gpu_memory_allocated_mb": allocated_memory_mb,
            "peak_gpu_memory_mb": peak_memory_mb,
            "latencies_ms": latencies,
            "fallback_reason": None,
        }
        del model
        if device_name == "cuda":
            torch.cuda.empty_cache()
        return row, latencies
    except RuntimeError as exc:
        if requested_device != "cuda" or not _is_cuda_oom(exc):
            raise
        torch.cuda.empty_cache()
        row, latencies = measure_latency(
            model_id,
            checkpoint_path,
            validation_dataset,
            selected_indexes,
            "cpu",
            warmup_count,
        )
        row["requested_device"] = "cuda"
        row["fallback_reason"] = (
            f"CUDA out of memory at batch size 1: {type(exc).__name__}: {exc}"
        )
        return row, latencies


def evaluate_test_set(
    model_id: str,
    checkpoint_path: str,
    test_dataset: PetImageDataset,
    validation_dataset: PetImageDataset,
    class_names: Sequence[str],
    requested_device: str,
    warmup_count: int,
) -> Tuple[Dict, List[Dict]]:
    import numpy as np
    import torch
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    device_name = requested_device
    try:
        model, loaded_classes, checkpoint, load_ms = load_pet_checkpoint(
            model_id, checkpoint_path, device_name
        )
        if list(loaded_classes) != list(class_names):
            raise RuntimeError("Checkpoint class labels differ from dataset labels")
        warm_tensors = [
            validation_dataset[index][0]
            for index in range(min(warmup_count, len(validation_dataset)))
        ]
        warmup_ms = _warm_model(model, warm_tensors, device_name)
        if device_name == "cuda":
            torch.cuda.reset_peak_memory_stats()

        y_true = []
        y_pred = []
        y_top5 = []
        prediction_rows = []
        for index in range(len(test_dataset)):
            tensor, label_index = test_dataset[index]
            logits, inference_ms = _run_one(model, tensor, device_name)
            probabilities = torch.softmax(logits, dim=0)
            confidence, prediction = probabilities.max(dim=0)
            top5 = torch.topk(probabilities, k=min(5, len(class_names))).indices.tolist()
            prediction_index = int(prediction.item())
            label_index = int(label_index)
            correct = prediction_index == label_index
            y_true.append(label_index)
            y_pred.append(prediction_index)
            y_top5.append(label_index in top5)
            record = test_dataset.record(index)
            prediction_rows.append({
                "image_id": record["sample_id"],
                "dataset_split": "test",
                "ground_truth_label": class_names[label_index],
                "model_name": (
                    "MobileNetV3-Small"
                    if model_id == "mobilenet_v3_small" else "ResNet18"
                ),
                "model_id": model_id,
                "predicted_label": class_names[prediction_index],
                "prediction_confidence": float(confidence.item()),
                "correct": correct,
                "inference_latency_ms": inference_ms,
                "execution_device": device_name,
                "random_seed": checkpoint["training_seed"],
                "top5_correct": label_index in top5,
                "image_sha256": sha256_file(record["image_path"]),
            })

        labels = list(range(len(class_names)))
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            average=None,
            zero_division=0,
        )
        macro_precision, macro_recall, macro_f1, _ = (
            precision_recall_fscore_support(
                y_true, y_pred, labels=labels, average="macro", zero_division=0
            )
        )
        matrix = confusion_matrix(y_true, y_pred, labels=labels)
        correct_count = int(np.trace(matrix))
        metrics = {
            "model_id": model_id,
            "model_name": (
                "MobileNetV3-Small"
                if model_id == "mobilenet_v3_small" else "ResNet18"
            ),
            "model_version": f"oxford-iiit-pet-37-seed-{checkpoint['training_seed']}",
            "dataset_name": DATASET_NAME,
            "dataset_split": "official test",
            "execution_device": device_name,
            "sample_count": len(y_true),
            "correct_predictions": correct_count,
            "incorrect_predictions": len(y_true) - correct_count,
            "top1_accuracy_pct": 100.0 * correct_count / len(y_true),
            "top5_correct_predictions": int(sum(y_top5)),
            "top5_accuracy_pct": 100.0 * sum(y_top5) / len(y_top5),
            "macro_precision": float(macro_precision),
            "macro_recall": float(macro_recall),
            "macro_f1": float(macro_f1),
            "model_loading_time_ms": load_ms,
            "warmup_time_ms": warmup_ms,
            "per_class": [
                {
                    "class_index": index,
                    "class_name": class_names[index],
                    "sample_count": int(support[index]),
                    "correct_count": int(matrix[index, index]),
                    "accuracy_pct": (
                        100.0 * matrix[index, index] / support[index]
                        if support[index] else 0.0
                    ),
                    "precision": float(precision[index]),
                    "recall": float(recall[index]),
                    "f1": float(f1[index]),
                }
                for index in labels
            ],
            "confusion_matrix": matrix.tolist(),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "checkpoint_location": os.path.relpath(checkpoint_path, PROJECT_ROOT),
            "training_seed": checkpoint["training_seed"],
            "validation_metrics": checkpoint["validation_metrics"],
        }
        if device_name == "cuda":
            metrics["peak_gpu_memory_mb"] = (
                torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            )
        else:
            metrics["peak_gpu_memory_mb"] = None
        del model
        if device_name == "cuda":
            torch.cuda.empty_cache()
        return metrics, prediction_rows
    except RuntimeError as exc:
        if requested_device != "cuda" or not _is_cuda_oom(exc):
            raise
        torch.cuda.empty_cache()
        return evaluate_test_set(
            model_id,
            checkpoint_path,
            test_dataset,
            validation_dataset,
            class_names,
            "cpu",
            warmup_count,
        )


def _write_confusion_matrix(path: str, class_names: Sequence[str], matrix) -> None:
    fieldnames = ["ground_truth_label"] + [
        f"predicted_{name}" for name in class_names
    ]
    rows = []
    for index, name in enumerate(class_names):
        row = {"ground_truth_label": name}
        row.update({
            f"predicted_{class_names[column]}": int(matrix[index][column])
            for column in range(len(class_names))
        })
        rows.append(row)
    _write_csv(path, fieldnames, rows)


def validate_csv_exports(
    summary_path: str,
    predictions_path: str,
    latency_path: str,
    confusion_paths: Dict[str, str],
    class_names: Sequence[str],
    test_metrics: Sequence[Dict],
) -> Dict:
    import csv
    import numpy as np
    import torch
    from sklearn.metrics import precision_recall_fscore_support

    def read_rows(path):
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    summaries = read_rows(summary_path)
    predictions = read_rows(predictions_path)
    latencies = read_rows(latency_path)
    required_prediction_fields = {
        "image_id",
        "dataset_split",
        "ground_truth_label",
        "model_name",
        "predicted_label",
        "prediction_confidence",
        "correct",
        "inference_latency_ms",
        "execution_device",
        "random_seed",
    }
    if not predictions or not required_prediction_fields.issubset(
        predictions[0]
    ):
        raise AssertionError(
            "Per-image CSV is missing required dataset evaluation fields"
        )
    seeds = {int(row["random_seed"]) for row in predictions}
    if len(seeds) != 1:
        raise AssertionError("Per-image predictions do not share one run seed")
    expected_models = set(MODEL_IDS)
    if {row["model_id"] for row in summaries} != expected_models:
        raise AssertionError("Summary CSV must contain exactly both evaluated models")
    if len(predictions) != sum(item["sample_count"] for item in test_metrics):
        raise AssertionError("Per-image CSV row count does not equal evaluated images")
    if len({(row["image_id"], row["model_id"]) for row in predictions}) != len(predictions):
        raise AssertionError("Per-image CSV has duplicate image/model records")
    model_image_sets = {
        model_id: {
            row["image_id"] for row in predictions if row["model_id"] == model_id
        }
        for model_id in MODEL_IDS
    }
    if any(model_image_sets[model_id] != model_image_sets[MODEL_IDS[0]]
           for model_id in MODEL_IDS[1:]):
        raise AssertionError("Models were not evaluated on identical test image IDs")

    for model_id in MODEL_IDS:
        model_rows = [row for row in predictions if row["model_id"] == model_id]
        summary = next(row for row in summaries if row["model_id"] == model_id)
        expected = next(row for row in test_metrics if row["model_id"] == model_id)
        true_labels = [row["ground_truth_label"] for row in model_rows]
        predicted_labels = [row["predicted_label"] for row in model_rows]
        if any(row["dataset_split"] != "test" for row in model_rows):
            raise AssertionError("Per-image prediction export contains non-test rows")
        for row in model_rows:
            if (
                row["model_name"] != expected["model_name"]
                or row["execution_device"] != expected["execution_device"]
            ):
                raise AssertionError(
                    f"Model/device metadata mismatch for {row['image_id']}"
                )
            observed_correct = (
                row["ground_truth_label"].casefold()
                == row["predicted_label"].casefold()
            )
            if row["correct"].lower() != str(observed_correct).lower():
                raise AssertionError(
                    f"Correctness flag disagrees with labels for {row['image_id']}"
                )
            confidence = float(row["prediction_confidence"])
            if not 0.0 <= confidence <= 1.0:
                raise AssertionError("Prediction confidence is outside [0, 1]")
            if float(row["inference_latency_ms"]) < 0:
                raise AssertionError("Per-image latency cannot be negative")
        correct_count = sum(row["correct"].lower() == "true" for row in model_rows)
        top5_count = sum(row["top5_correct"].lower() == "true" for row in model_rows)
        if correct_count != expected["correct_predictions"]:
            raise AssertionError(f"Top-1 count mismatch for {model_id}")
        if top5_count != expected["top5_correct_predictions"]:
            raise AssertionError(f"Top-5 count mismatch for {model_id}")
        if len(model_rows) != int(summary["total_evaluated_images"]):
            raise AssertionError(f"Summary sample count mismatch for {model_id}")
        if correct_count != int(summary["correct_predictions"]):
            raise AssertionError(f"Summary correct count mismatch for {model_id}")
        if len(model_rows) - correct_count != int(summary["incorrect_predictions"]):
            raise AssertionError(f"Summary incorrect count mismatch for {model_id}")
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels,
            predicted_labels,
            labels=list(class_names),
            average="macro",
            zero_division=0,
        )
        for metric, observed in (
            ("macro_precision", precision),
            ("macro_recall", recall),
            ("macro_f1", f1),
        ):
            if not math.isclose(
                float(summary[metric]), float(observed), rel_tol=1e-8, abs_tol=1e-8
            ):
                raise AssertionError(f"{metric} does not match per-image CSV")

        matrix_path = confusion_paths[model_id]
        matrix_rows = read_rows(matrix_path)
        if len(matrix_rows) != len(class_names):
            raise AssertionError(f"Confusion matrix has an incorrect row count: {model_id}")
        matrix = np.asarray([
            [
                int(row[f"predicted_{class_name}"])
                for class_name in class_names
            ]
            for row in matrix_rows
        ])
        if int(matrix.sum()) != len(model_rows):
            raise AssertionError(f"Confusion matrix total mismatch for {model_id}")
        if [row["ground_truth_label"] for row in matrix_rows] != list(class_names):
            raise AssertionError(f"Confusion matrix labels mismatch for {model_id}")
        if not np.array_equal(matrix, np.asarray(expected["confusion_matrix"])):
            raise AssertionError(f"Confusion matrix values mismatch for {model_id}")

    if not latencies or any(int(row["sample_count"]) < 100 for row in latencies):
        raise AssertionError(
            "Each latency configuration must contain at least 100 measured inferences"
        )
    cuda_requested = any(
        row["requested_device"] == "cuda" for row in latencies
    )
    for model_id in MODEL_IDS:
        cpu_row = any(
            row["model_id"] == model_id and row["requested_device"] == "cpu"
            for row in latencies
        )
        if not cpu_row:
            raise AssertionError(f"CPU latency measurement missing for {model_id}")
        if torch.cuda.is_available() and cuda_requested:
            cuda_row = next((
                row for row in latencies
                if row["model_id"] == model_id
                and row["requested_device"] == "cuda"
            ), None)
            if cuda_row is None or cuda_row["execution_device"] != "cuda":
                raise AssertionError(
                    f"CUDA latency measurement missing for supported model {model_id}"
                )
    for row in latencies:
        for field in (
            "mean_inference_latency_ms",
            "median_inference_latency_ms",
            "p95_inference_latency_ms",
            "p99_inference_latency_ms",
            "standard_deviation_ms",
        ):
            value = float(row[field])
            if not math.isfinite(value) or value < 0:
                raise AssertionError(
                    f"Invalid {field} in latency export for {row['model_id']}"
                )
    return {
        "summary_rows": len(summaries),
        "prediction_rows": len(predictions),
        "latency_configurations": len(latencies),
        "confusion_matrix_classes": len(class_names),
        "models_received_identical_test_ids": True,
        "cuda_measurements_verified": (
            torch.cuda.is_available() and cuda_requested
        ),
    }


def _save_graphs(
    output_dir: str,
    class_names: Sequence[str],
    test_metrics: Sequence[Dict],
    latency_rows: Sequence[Dict],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    graph_dir = os.path.join(output_dir, "graphs")
    os.makedirs(graph_dir, exist_ok=True)
    model_order = list(MODEL_IDS)
    model_labels = ["MobileNetV3-Small", "ResNet18"]
    colors = ["#2563eb", "#f97316"]

    fig, axis = plt.subplots(figsize=(8, 5))
    positions = np.arange(len(model_order))
    width = 0.36
    for offset, metric, label in (
        (-width / 2, "top1_accuracy_pct", "Top-1"),
        (width / 2, "top5_accuracy_pct", "Top-5"),
    ):
        values = [
            next(result[metric] for result in test_metrics if result["model_id"] == model_id)
            for model_id in model_order
        ]
        axis.bar(positions + offset, values, width, label=label)
    axis.set_xticks(positions, model_labels)
    axis.set_ylabel("Accuracy (%)")
    axis.set_ylim(0, 100)
    axis.set_title("Oxford-IIIT Pet test accuracy")
    axis.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(graph_dir, "accuracy_top1_top5.png"), dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(17, 6))
    x = np.arange(len(class_names))
    for model_id, label, color in zip(model_order, model_labels, colors):
        result = next(item for item in test_metrics if item["model_id"] == model_id)
        axis.plot(
            x,
            [item["accuracy_pct"] for item in result["per_class"]],
            marker=".",
            linewidth=1.2,
            label=label,
            color=color,
        )
    axis.set_xticks(x, class_names, rotation=75, ha="right", fontsize=7)
    axis.set_ylabel("Per-class accuracy (%)")
    axis.set_ylim(0, 100)
    axis.set_title("Oxford-IIIT Pet per-class test accuracy")
    axis.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(graph_dir, "per_class_accuracy.png"), dpi=160)
    plt.close(fig)

    for model_id, label in zip(model_order, model_labels):
        result = next(item for item in test_metrics if item["model_id"] == model_id)
        matrix = np.asarray(result["confusion_matrix"])
        fig, axis = plt.subplots(figsize=(15, 13))
        image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
        axis.set_title(f"{label} confusion matrix (test)")
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("Ground-truth label")
        axis.set_xticks(range(len(class_names)), class_names, rotation=90, fontsize=6)
        axis.set_yticks(range(len(class_names)), class_names, fontsize=6)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(
            os.path.join(graph_dir, f"confusion_matrix_{model_id}.png"),
            dpi=160,
        )
        plt.close(fig)

    latency_labels = [
        f"{row['model_name']}\n{row['execution_device'].upper()}"
        for row in latency_rows
    ]
    mean_values = [row["mean_inference_latency_ms"] for row in latency_rows]
    fig, axis = plt.subplots(figsize=(10, 5))
    axis.bar(latency_labels, mean_values, color=[
        "#2563eb" if row["execution_device"] == "cpu" else "#16a34a"
        for row in latency_rows
    ])
    axis.set_ylabel("Mean forward latency (ms)")
    axis.set_title("Validation-set inference latency by device")
    fig.tight_layout()
    fig.savefig(os.path.join(graph_dir, "inference_latency_comparison.png"), dpi=160)
    plt.close(fig)

    box_data = [row["latencies_ms"] for row in latency_rows]
    fig, axis = plt.subplots(figsize=(10, 5))
    axis.boxplot(box_data, tick_labels=latency_labels, showfliers=True)
    axis.set_ylabel("Forward latency (ms)")
    axis.set_title("Validation-set inference latency distributions")
    fig.tight_layout()
    fig.savefig(os.path.join(graph_dir, "latency_distribution_boxplots.png"), dpi=160)
    plt.close(fig)

    cuda_rows = [row for row in latency_rows if row["execution_device"] == "cuda"]
    fig, axis = plt.subplots(figsize=(8, 5))
    if cuda_rows:
        axis.bar(
            [row["model_name"] for row in cuda_rows],
            [row["peak_gpu_memory_mb"] for row in cuda_rows],
            color=colors[:len(cuda_rows)],
        )
        axis.set_ylabel("Peak allocated GPU memory (MiB)")
    else:
        axis.text(0.5, 0.5, "CUDA unavailable; no GPU memory measurements", ha="center")
        axis.set_axis_off()
    axis.set_title("Peak GPU memory during validation inference")
    fig.tight_layout()
    fig.savefig(os.path.join(graph_dir, "gpu_memory_comparison.png"), dpi=160)
    plt.close(fig)


def update_model_registry(
    registry_path: str,
    test_metrics: Sequence[Dict],
    validation_metrics: Dict[str, Dict],
    latency_rows: Sequence[Dict],
) -> None:
    with open(registry_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    latency_by_model_device = {
        (row["model_id"], row["requested_device"]): row for row in latency_rows
    }
    test_by_model = {row["model_id"]: row for row in test_metrics}
    for model in data.get("models", []):
        model_id = model.get("id")
        if model_id not in MODEL_IDS:
            continue
        validation = validation_metrics[model_id]
        test = test_by_model[model_id]
        cpu = latency_by_model_device[(model_id, "cpu")]
        cuda_candidate = latency_by_model_device.get((model_id, "cuda"))
        cuda = (
            cuda_candidate
            if cuda_candidate is not None
            and cuda_candidate["execution_device"] == "cuda"
            else None
        )
        primary = cuda or cpu
        checkpoint_path = test["checkpoint_location"].replace("\\", "/")
        cpu_p95 = cpu["p95_inference_latency_ms"]
        high_p95 = (
            cuda["p95_inference_latency_ms"] if cuda is not None else cpu_p95
        )
        model.update({
            "version": test["model_version"],
            "framework": "PyTorch",
            "model_size_mb": round(
                os.path.getsize(os.path.join(PROJECT_ROOT, checkpoint_path))
                / (1024.0 * 1024.0),
                3,
            ),
            "top1_accuracy_pct": validation["top1_accuracy_pct"],
            "top5_accuracy_pct": test["top5_accuracy_pct"],
            "validation_accuracy_pct": validation["top1_accuracy_pct"],
            "validation_top5_accuracy_pct": validation["top5_accuracy_pct"],
            "test_accuracy_pct": test["top1_accuracy_pct"],
            "test_top5_accuracy_pct": test["top5_accuracy_pct"],
            "dataset_name": DATASET_NAME,
            "mean_inference_latency_ms": primary["mean_inference_latency_ms"],
            "p95_inference_latency_ms": primary["p95_inference_latency_ms"],
            "latency_profile_device": primary["execution_device"],
            "inference_latency_by_device": {
                "cpu": {
                    "mean_ms": cpu["mean_inference_latency_ms"],
                    "p95_ms": cpu["p95_inference_latency_ms"],
                    "sample_count": cpu["sample_count"],
                },
                **({
                    "cuda": {
                        "mean_ms": cuda["mean_inference_latency_ms"],
                        "p95_ms": cuda["p95_inference_latency_ms"],
                        "sample_count": cuda["sample_count"],
                    }
                } if cuda is not None else {}),
            },
            "expected_latency_ms": {
                "low": cpu_p95,
                "medium": cpu_p95,
                "high": high_p95,
                "cloud": cpu_p95,
            },
            "hardware_compatibility": ["cpu"] + (["gpu"] if cuda is not None else []),
            "classification_categories": [
                item["class_name"]
                for item in sorted(
                    test["per_class"], key=lambda item: item["class_index"]
                )
            ],
            "checkpoint_location": checkpoint_path,
            "checkpoint_sha256": test["checkpoint_sha256"],
            "validation_split": "stratified subset of official trainval",
            "test_split": "official test",
            "latency_profile_statistic": "validation-set P95 forward latency",
        })
    data["dataset"] = (
        "Oxford-IIIT Pet; official trainval split stratified into train/validation "
        "and official test split held out"
    )
    temporary_path = registry_path + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")
    os.replace(temporary_path, registry_path)


def update_dataset_metadata(
    metadata_path: str,
    dataset_manifest: Dict,
    test_metrics: Sequence[Dict],
    validation_metrics: Dict[str, Dict],
) -> None:
    benchmark_by_id = {}
    for result in test_metrics:
        validation = validation_metrics[result["model_id"]]
        benchmark_by_id[result["model_id"]] = {
            "top1_accuracy_pct": validation["top1_accuracy_pct"],
            "validation_top1_accuracy_pct": validation["top1_accuracy_pct"],
            "validation_top5_accuracy_pct": validation["top5_accuracy_pct"],
            "test_top1_accuracy_pct": result["top1_accuracy_pct"],
            "top5_accuracy_pct": result["top5_accuracy_pct"],
            "evaluated_samples": result["sample_count"],
            "correct_top1": result["correct_predictions"],
            "measurement_type": (
                "Measured validation profile and held-out official test results"
            ),
            "checkpoint_sha256": result["checkpoint_sha256"],
        }
    data = {
        "dataset_name": DATASET_NAME,
        "source": DATASET_URL,
        "license": "CC BY-SA 4.0",
        "license_url": LICENSE_URL,
        "official_train_split": "trainval",
        "official_test_split": "test",
        "random_seed": dataset_manifest["random_seed"],
        "split_counts": dataset_manifest["split_counts"],
        "classes": dataset_manifest["class_names"],
        "documented_benchmarks": benchmark_by_id,
    }
    temporary_path = metadata_path + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")
    os.replace(temporary_path, metadata_path)


def run_evaluation(args) -> Dict:
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    set_random_seed(args.seed)
    os.makedirs(args.output, exist_ok=True)
    checkpoints_dir = os.path.join(args.output, "checkpoints")
    os.makedirs(checkpoints_dir, exist_ok=True)
    dataset = prepare_dataset(
        args.data_root,
        args.output,
        args.seed,
        args.validation_fraction,
        download=not args.no_download,
    )
    class_names = dataset["class_names"]
    train_dataset = PetImageDataset(
        dataset["trainval_dataset"],
        dataset["train_indexes"],
        image_transforms(training=True),
    )
    validation_dataset = PetImageDataset(
        dataset["trainval_dataset"],
        dataset["validation_indexes"],
        image_transforms(training=False),
    )
    test_dataset = PetImageDataset(
        dataset["test_dataset"],
        list(range(len(dataset["test_dataset"]))),
        image_transforms(training=False),
    )
    training_results = {}
    checkpoint_paths = {}
    for model_id in MODEL_IDS:
        checkpoint_path = os.path.join(
            checkpoints_dir, f"{model_id}_oxford_iiit_pet_37.pth"
        )
        checkpoint_paths[model_id] = checkpoint_path
        training_results[model_id] = train_with_batch_fallback(
            model_id=model_id,
            class_names=class_names,
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            device_name=args.device,
            initial_batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
            num_workers=args.num_workers,
            checkpoint_path=checkpoint_path,
        )

    latency_count = min(args.latency_samples, len(validation_dataset))
    chooser = random.Random(args.seed)
    latency_indexes = sorted(
        chooser.sample(range(len(validation_dataset)), latency_count)
    )
    latency_devices = ["cpu"]
    if args.device != "cpu" and torch.cuda.is_available():
        latency_devices.append("cuda")
    latency_rows = []
    latency_distributions = {}
    for model_id in MODEL_IDS:
        for device_name in latency_devices:
            row, values = measure_latency(
                model_id,
                checkpoint_paths[model_id],
                validation_dataset,
                latency_indexes,
                device_name,
                args.warmup_samples,
            )
            latency_rows.append(row)
            latency_distributions[(model_id, row["execution_device"])] = values

    test_device = (
        "cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    )
    test_metrics = []
    per_image_predictions = []
    validation_profile = {}
    for model_id in MODEL_IDS:
        metrics, rows = evaluate_test_set(
            model_id,
            checkpoint_paths[model_id],
            test_dataset,
            validation_dataset,
            class_names,
            test_device,
            args.warmup_samples,
        )
        test_metrics.append(metrics)
        per_image_predictions.extend(rows)
        validation_profile[model_id] = metrics["validation_metrics"]

    summary_rows = []
    for metrics in test_metrics:
        summary_rows.append({
            "model_name": metrics["model_name"],
            "model_id": metrics["model_id"],
            "model_version": metrics["model_version"],
            "dataset_name": DATASET_NAME,
            "train_images": dataset["manifest"]["split_counts"]["train"],
            "validation_images": dataset["manifest"]["split_counts"]["validation"],
            "test_images": metrics["sample_count"],
            "validation_top1_accuracy_pct": validation_profile[
                metrics["model_id"]
            ]["top1_accuracy_pct"],
            "validation_top5_accuracy_pct": validation_profile[
                metrics["model_id"]
            ]["top5_accuracy_pct"],
            "test_top1_accuracy_pct": metrics["top1_accuracy_pct"],
            "test_top5_accuracy_pct": metrics["top5_accuracy_pct"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
            "correct_predictions": metrics["correct_predictions"],
            "incorrect_predictions": metrics["incorrect_predictions"],
            "total_evaluated_images": metrics["sample_count"],
            "test_execution_device": metrics["execution_device"],
            "checkpoint_location": metrics["checkpoint_location"],
            "checkpoint_sha256": metrics["checkpoint_sha256"],
            "random_seed": args.seed,
        })

    summary_csv_path = os.path.join(RESULTS_ROOT, "dataset_accuracy_summary.csv")
    predictions_csv_path = os.path.join(RESULTS_ROOT, "per_image_predictions.csv")
    latency_csv_path = os.path.join(RESULTS_ROOT, "model_latency_comparison.csv")
    confusion_paths = {
        "mobilenet_v3_small": os.path.join(
            RESULTS_ROOT, "confusion_matrix_mobilenet.csv"
        ),
        "resnet18": os.path.join(RESULTS_ROOT, "confusion_matrix_resnet.csv"),
    }
    _write_csv(
        summary_csv_path,
        list(summary_rows[0].keys()),
        summary_rows,
    )
    _write_csv(
        predictions_csv_path,
        list(per_image_predictions[0].keys()),
        per_image_predictions,
    )
    latency_csv_rows = [
        {key: value for key, value in row.items() if key != "latencies_ms"}
        for row in latency_rows
    ]
    _write_csv(
        latency_csv_path,
        list(latency_csv_rows[0].keys()),
        latency_csv_rows,
    )
    for metrics in test_metrics:
        _write_confusion_matrix(
            confusion_paths[metrics["model_id"]],
            class_names,
            metrics["confusion_matrix"],
        )
    csv_integrity = validate_csv_exports(
        summary_csv_path,
        predictions_csv_path,
        latency_csv_path,
        confusion_paths,
        class_names,
        test_metrics,
    )
    _save_graphs(args.output, class_names, test_metrics, latency_rows)

    if args.update_registry:
        registry_path = os.path.join(PROJECT_ROOT, "config", "models_registry.json")
        update_model_registry(
            registry_path,
            test_metrics,
            validation_profile,
            latency_rows,
        )
        update_dataset_metadata(
            os.path.join(PROJECT_ROOT, "datasets", "evaluation_dataset.json"),
            dataset["manifest"],
            test_metrics,
            validation_profile,
        )

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset["manifest"],
        "training": {
            "seed": args.seed,
            "epochs_requested": args.epochs,
            "initial_batch_size": args.batch_size,
            "optimizer": "AdamW",
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "backbone": "frozen; classifier head fine-tuned",
            "models": training_results,
        },
        "latency_evaluation_split": "validation",
        "latency_profile_sample_ids": [
            validation_dataset.record(index)["sample_id"]
            for index in latency_indexes
        ],
        "test_results": test_metrics,
        "csv_integrity": csv_integrity,
        "latency_results": latency_csv_rows,
        "latency_samples_ms": {
            f"{model_id}_{device}": values
            for (model_id, device), values in latency_distributions.items()
        },
        "runtime_accuracy_semantics": (
            "Validation accuracy is used for model selection. Test accuracy is "
            "reporting-only. Per-request accuracy is unknown when no ground-truth "
            "label accompanies the task."
        ),
        "test_data_used_for_training_or_selection": False,
    }
    report_path = os.path.join(args.output, "evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune and evaluate MobileNetV3-Small and ResNet18 on Oxford-IIIT Pet."
    )
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=TRAINING_SEED)
    parser.add_argument("--validation-fraction", type=float, default=DEFAULT_VALIDATION_FRACTION)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--latency-samples", type=int, default=DEFAULT_LATENCY_SAMPLES)
    parser.add_argument("--warmup-samples", type=int, default=DEFAULT_WARMUP_SAMPLES)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument(
        "--no-update-registry",
        dest="update_registry",
        action="store_false",
        help="Do not update config/models_registry.json after successful evaluation",
    )
    parser.set_defaults(update_registry=True)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.latency_samples < 1:
        parser.error("epochs, batch-size, and latency-samples must be positive")
    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            parser.error("CUDA was requested but is unavailable")
    report = run_evaluation(args)
    print(json.dumps({
        "report": os.path.join(args.output, "evaluation_report.json"),
        "results": [
            {
                "model_id": row["model_id"],
                "test_top1_accuracy_pct": row["top1_accuracy_pct"],
                "test_top5_accuracy_pct": row["top5_accuracy_pct"],
                "macro_f1": row["macro_f1"],
                "test_images": row["sample_count"],
                "execution_device": row["execution_device"],
            }
            for row in report["test_results"]
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
