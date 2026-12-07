# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0
"""Fit category, urgency and duplicate heads on reviewed records, using one CUDA device."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.model_assets import MODEL_DIR, MODEL_FILES, MODEL_NAME, MODEL_REVISION


URGENCY = ("low", "normal", "high")
CATEGORIES = (
    "drainage_sewage", "noise_disturbance", "pollution_emissions", "public_procedures",
    "road_maintenance", "security_order_disputes", "sidewalk_encroachment", "street_lighting",
    "traffic_congestion_safety", "traffic_signals", "urban_trees", "waste_management",
)
REPORT_LABELS = {"category": CATEGORIES, "urgency": URGENCY}
TASK_LABELS = {**REPORT_LABELS, "pairs": ("distinct", "duplicate")}
SPLITS = ("train", "validation", "test")


def field(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise ValueError(f"Missing or malformed field {key}")
    return value


def validate(manifest):
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 2:
        raise ValueError("Expected reviewed three-task manifest schema_version 2")
    for key in ("sources", "reports", "pairs"):
        if not isinstance(manifest.get(key), list) or not manifest[key]:
            raise ValueError(f"Expected a nonempty {key} array")
        if not all(isinstance(row, dict) for row in manifest[key]):
            raise ValueError(f"Expected objects in {key}")
    sources = set()
    for source in manifest["sources"]:
        source_id = field(source, "id")
        if source_id in sources:
            raise ValueError("Duplicate source id")
        sources.add(source_id)
        for key in ("provenance_ref", "training_permission_ref", "privacy_review_ref"):
            field(source, key)

    rows = manifest["reports"]
    by_id, incident_splits, text_splits = {}, {}, {}
    source_records = set()
    data = {s: {task: [] for task in TASK_LABELS} for s in SPLITS}
    for i, row in enumerate(rows):
        report_id = field(row, "id")
        source = field(row, "source_id")
        source_record = (source, field(row, "source_record_ref"))
        split = field(row, "split")
        incident = field(row, "incident_id")
        text = field(row, "text")
        if report_id in by_id or source_record in source_records or source not in sources or split not in SPLITS:
            raise ValueError("Invalid report identity, duplicate source record, source or split")
        by_id[report_id] = i
        source_records.add(source_record)
        normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
        if incident_splits.setdefault(incident, split) != split or text_splits.setdefault(normalized, split) != split:
            raise ValueError("An incident or normalized text crosses splits")
        for task, labels in REPORT_LABELS.items():
            if task not in row:
                raise ValueError(f"Expected a {task} label or explicit null")
            label = row[task]
            if label is not None:
                if label not in labels:
                    raise ValueError(f"Unknown {task} label")
                field(row, f"{task}_review_ref")
                data[split][task].append((i, labels.index(label)))

    seen_pairs = set()
    for pair in manifest["pairs"]:
        left, right = field(pair, "left_id"), field(pair, "right_id")
        field(pair, "review_ref")
        if left not in by_id or right not in by_id or left == right:
            raise ValueError("Pair must identify two different known reports")
        pair_key = tuple(sorted((left, right)))
        if pair_key in seen_pairs:
            raise ValueError("Repeated or reversed pair")
        seen_pairs.add(pair_key)
        a, b = by_id[left], by_id[right]
        split = rows[a]["split"]
        if split != rows[b]["split"]:
            raise ValueError("A duplicate pair crosses splits")
        label = pair.get("duplicate")
        if type(label) is not bool or label != (rows[a]["incident_id"] == rows[b]["incident_id"]):
            raise ValueError("Duplicate verdict must be Boolean and agree with reviewed incident identities")
        data[split]["pairs"].append((a, b, int(label)))

    for split, tasks in data.items():
        if not all(tasks.values()) or {p[-1] for p in tasks["pairs"]} != {0, 1}:
            raise ValueError(f"{split} needs category labels, urgency labels and both duplicate verdicts")
    for task, labels in REPORT_LABELS.items():
        if {row[-1] for row in data["train"][task]} != set(range(len(labels))):
            raise ValueError(f"Training requires reviewed examples of each {task} class")
    return data


def label_counts(data):
    counts = {}
    for split, tasks in data.items():
        counts[split] = {}
        for task, rows in tasks.items():
            by_label = dict.fromkeys(TASK_LABELS[task], 0)
            for row in rows:
                by_label[TASK_LABELS[task][row[-1]]] += 1
            counts[split][task] = by_label
    return counts


def classification_metrics(truth, predicted, labels):
    matrix = [[0] * len(labels) for _ in labels]
    for actual, guess in zip(truth, predicted, strict=True):
        matrix[actual][guess] += 1
    scores = {}
    for i, label in enumerate(labels):
        support = sum(matrix[i])
        count = sum(row[i] for row in matrix)
        tp = matrix[i][i]
        scores[label] = {"support": support, "precision": tp / count if count else 0.0,
                         "recall": tp / support if support else 0.0,
                         "f1": 2 * tp / (support + count) if support + count else 0.0}
    return {"labels": labels, "confusion_matrix": matrix, "per_class": scores,
            "accuracy": sum(matrix[i][i] for i in range(len(labels))) / len(truth),
            "macro_f1": sum(v["f1"] for v in scores.values()) / len(labels)}


def build_heads(input_dim, hidden):
    import torch
    from torch import nn

    class JointHeads(nn.Module):
        def __init__(self):
            super().__init__()
            self.project = nn.Sequential(nn.Linear(input_dim, hidden), nn.GELU())
            self.category = nn.Linear(hidden, len(CATEGORIES))
            self.urgency = nn.Linear(hidden, len(URGENCY))
            self.duplicate = nn.Linear(2 * hidden, 2)

        def forward(self, vectors, task):
            projected = self.project(vectors)
            if task == "category":
                return self.category(projected)
            if task == "urgency":
                return self.urgency(projected)
            if task != "pairs":
                raise ValueError(f"Unknown task {task}")
            left, right = projected.unbind(1)
            return self.duplicate(torch.cat([(left - right).abs(), left * right], dim=1))

    return JointHeads()


def train(args, manifest, data, digest):
    import torch
    from torch import nn
    from safetensors.torch import load_file, save_file
    from app.services.embeddings import TextEncoder

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA training requires an available GPU and a CUDA-enabled PyTorch build")
    if args.output.exists():
        raise FileExistsError("Choose a new output directory")
    device = torch.device("cuda:0")
    if args.gpu_memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, device)
    torch.manual_seed(args.seed)
    encoder = TextEncoder(args.model_dir)
    texts = [row["text"] for row in manifest["reports"]]
    embeddings = torch.cat([torch.from_numpy(encoder._encode(texts[i:i + 16]))
                            for i in range(0, len(texts), 16)])
    hidden = 128

    model = build_heads(embeddings.shape[1], hidden).to(device)
    def predict(batch, task):
        indices = batch[:, :2] if task == "pairs" else batch[:, 0]
        return model(embeddings[indices].to(device), task)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    tensors = {split: {task: torch.tensor(values, dtype=torch.long) for task, values in tasks.items()}
               for split, tasks in data.items()}

    @torch.inference_mode()
    def evaluate(split):
        model.eval()
        results = {}
        for task, values in tensors[split].items():
            guesses = torch.cat([predict(batch, task).argmax(1).cpu() for batch in values.split(args.batch_size)])
            results[task] = classification_metrics(values[:, -1].tolist(), guesses.tolist(), TASK_LABELS[task])
        return results

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        result = Path(temp) / "model"
        result.mkdir()
        checkpoint = result / "triage.safetensors"
        best_score = -1.0
        train_tasks = tensors["train"]
        batches = math.ceil(max(len(v) for v in train_tasks.values()) / args.batch_size)
        for epoch in range(1, args.epochs + 1):
            model.train()
            # Cycle smaller datasets so each update includes all three tasks.
            orders = {}
            for task, values in train_tasks.items():
                needed = batches * args.batch_size
                orders[task] = torch.cat([torch.randperm(len(values)) for _ in range(math.ceil(needed / len(values)))])[:needed]
            for start in range(0, batches * args.batch_size, args.batch_size):
                losses = []
                for task, values in train_tasks.items():
                    batch = values[orders[task][start:start + args.batch_size]]
                    losses.append(loss_fn(predict(batch, task), batch[:, -1].to(device)))
                optimizer.zero_grad(set_to_none=True)
                (sum(losses) / len(losses)).backward()
                optimizer.step()
            validation = evaluate("validation")
            score = sum(m["macro_f1"] for m in validation.values()) / len(validation)
            print(json.dumps({"epoch": epoch, "validation_mean_macro_f1": score}), flush=True)
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_validation = validation
                save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(checkpoint))
        model.load_state_dict(load_file(str(checkpoint)))
        metrics = {"validation": best_validation, "test": evaluate("test")}
        run = {
            "schema_version": 2, "tag": args.tag, "encoder": MODEL_NAME, "encoder_revision": MODEL_REVISION,
            "encoder_checksums": MODEL_FILES, "embedding": "query prefix, 128 tokens, masked mean, L2 normalized",
            "encoder_device": "cpu", "encoder_frozen": True, "training_device": torch.cuda.get_device_name(0),
            "cuda_runtime": torch.version.cuda, "torch_version": str(torch.__version__),
            "head": {"input_dim": embeddings.shape[1], "hidden_dim": hidden, "activation": "gelu",
                     "pair_features": ["absolute_difference", "elementwise_product"]},
            "category_labels": CATEGORIES, "urgency_labels": URGENCY, "pair_labels": TASK_LABELS["pairs"],
            "manifest_sha256": digest, "task_loss_weights": {task: 1 / len(TASK_LABELS) for task in TASK_LABELS},
            "seed": args.seed, "epochs": args.epochs, "best_epoch": best_epoch, "batch_size": args.batch_size,
            "learning_rate": args.lr, "split_counts": {s: {t: len(v) for t, v in tasks.items()} for s, tasks in data.items()},
            "label_counts": label_counts(data), "gpu_memory_fraction": args.gpu_memory_fraction,
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device),
        }
        for name, value in (("run.json", run), ("metrics.json", metrics)):
            (result / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        result.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--gpu-memory-fraction", type=float, help="Limit the PyTorch CUDA allocator fraction (0, 1]")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--tag", default="houhackathon", help="Public job label recorded in run metadata")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.tag):
        parser.error("--tag must contain 1–64 ASCII letters, digits, underscores or hyphens")
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    data = validate(manifest)
    if args.validate_only:
        print(json.dumps(label_counts(data)))
        return
    if args.output is None or min(args.epochs, args.batch_size) < 1 or not (math.isfinite(args.lr) and args.lr > 0):
        parser.error("Training needs --output, positive epochs, batch size and learning rate")
    if args.gpu_memory_fraction is not None and not (0 < args.gpu_memory_fraction <= 1):
        parser.error("--gpu-memory-fraction must be greater than zero and at most one")
    train(args, manifest, data, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
