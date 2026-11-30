import argparse
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(".")
sys.path.insert(0, str(ROOT))
import dgl
import numpy as np
import torch
from torch.nn import functional as F
from regdp.model import ReGDP
from regdp.config import (
    DATASET_DROPOUT,
    apply_dataset_dropout,
    configure_dropout,
    load_dataset_settings,
)
from regdp.data import snapshots, make_graph, inverse_queries
from regdp.metrics import ranks, metrics


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    temp.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def evaluate(model, history_ids, query_ids, data, graph_at, args, device):
    model.eval()
    history_ids = list(history_ids)
    raw_ranks, filtered_ranks = ([], [])
    for ix in query_ids:
        assert data[history_ids[-1]][0, 3] < data[ix][0, 3]
        H_t, R_t = model.encode_history([graph_at(i) for i in history_ids[-args.history_len :]])
        queries = inverse_queries(data[ix], model.num_relations, device)
        answers = defaultdict(set)
        for s, rel, o, _ in queries.cpu().tolist():
            answers[s, rel].add(o)
        snapshot_log_probabilities = model.score_entities(H_t, R_t, queries)
        for offset in range(0, len(queries), args.eval_batch_size):
            q = queries[offset : offset + args.eval_batch_size]
            scores = snapshot_log_probabilities[offset : offset + args.eval_batch_size].clone()
            raw_ranks.append(ranks(scores, q[:, 2]).cpu())
            for row, (s, rel, target, _) in enumerate(q.cpu().tolist()):
                other = list(answers[s, rel] - {target})
                scores[row, other] = float("-inf")
            filtered_ranks.append(ranks(scores, q[:, 2]).cpu())
        history_ids.append(ix)
    return {"raw": metrics(raw_ranks), "filtered": metrics(filtered_ranks)}


# 4.4 学习目标，真实尾实体的负对数似然。
def train_snapshot(model, graphs, queries, optimizer, args):
    optimizer.zero_grad(set_to_none=True)
    H_t, R_t = model.encode_history(graphs)
    scores = model.score_entities(H_t, R_t, queries)
    # 4.4 对真实尾实体的预测对数概率求负对数似然。
    loss = F.nll_loss(scores, queries[:, 2])
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
    optimizer.step()
    return loss.item()


def run(args):
    apply_dataset_dropout(args)
    device = torch.device(f"cuda:{args.gpu}" if args.gpu >= 0 else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dgl.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    directory = ROOT / "data" / args.dataset
    num_entities, num_relations = map(int, (directory / "stat.txt").read_text().split()[:2])
    train, valid, test = [
        snapshots(directory / f"{split}.txt") for split in ("train", "valid", "test")
    ]
    assert train[-1][0, 3] < valid[0][0, 3] <= valid[-1][0, 3] < test[0][0, 3]
    data = train + valid + test
    train_ids = list(range(len(train)))
    valid_ids = list(range(len(train), len(train) + len(valid)))
    test_ids = list(range(len(train) + len(valid), len(data)))
    if args.max_eval_snapshots:
        valid_ids, test_ids = (
            valid_ids[: args.max_eval_snapshots],
            test_ids[: args.max_eval_snapshots],
        )
    semantic_neighbor_ids = None
    neighbor_metadata = None
    if not args.no_es and (not args.no_epg):
        # 4.2.2 ES 语义通道，直接加载预先固定的邻居编号列表。
        asset = directory / "es_neighbors.npy"
        neighbor_array = np.load(asset, allow_pickle=False)
        if neighbor_array.dtype.kind not in "iu" or neighbor_array.ndim != 2:
            raise ValueError("ES neighbors must be a two-dimensional integer array")
        if neighbor_array.shape[0] != num_entities or neighbor_array.shape[1] < args.es_topk:
            raise ValueError("ES neighbor vocabulary or top-k mismatch")
        if neighbor_array.min() < 0 or neighbor_array.max() >= num_entities:
            raise ValueError("ES neighbor entity ID outside vocabulary")
        semantic_neighbor_ids = torch.as_tensor(
            neighbor_array[:, : args.es_topk].copy(), dtype=torch.long, device=device
        )
        if (semantic_neighbor_ids == torch.arange(num_entities, device=device)[:, None]).any():
            raise ValueError("Self found in semantic retrieval")
        neighbor_metadata = {
            "dataset": args.dataset,
            "asset_sha256": sha256(asset),
            "stored_topk": neighbor_array.shape[1],
            "storage": "neighbor entity IDs",
        }
    model = ReGDP(
        num_entities,
        num_relations,
        embedding_dim=args.dim,
        num_layers=args.layers,
        attention_dropout=args.retriever_dropout,
        time_interval=int(train[1][0, 3] - train[0][0, 3]),
        dropout=args.dropout,
        te_topk=args.te_topk,
        semantic_neighbor_ids=semantic_neighbor_ids,
        es=not (args.no_es or args.no_epg),
        te=not (args.no_te or args.no_epg),
        attention=not args.no_ra,
        gate=not args.no_gate,
    ).to(device)
    dropout_modules = configure_dropout(model, args.gcn_dropout, args.decoder_dropout)
    initial = hashlib.sha256()
    for name, parameter in model.named_parameters():
        initial.update(name.encode())
        initial.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    save_json(
        args.output / ("test_initialization.json" if args.test else "initialization.json"),
        {"parameter_sha256": initial.hexdigest(), "dropout_modules": dropout_modules},
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    @lru_cache(maxsize=64)
    def graph_at(index):
        return make_graph(data[index], num_entities, num_relations, device)

    metadata = {
        "status": "running",
        "started_at": utcnow(),
        "pid": os.getpid(),
        "args": vars(args),
        "torch": torch.__version__,
        "dgl": dgl.__version__,
        "python": sys.version,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "code_hashes": {
            str(p.relative_to(ROOT)): sha256(p)
            for p in [ROOT / "main.py"]
            + [file for parent in ("regdp",) for file in (ROOT / parent).glob("*.py")]
        },
        "dropout_profile": {
            "source": "regdp/config.py:DATASET_DROPOUT",
            "dataset": args.dataset,
            "gcn": args.gcn_dropout,
            "decoder": args.decoder_dropout,
            "attention": args.retriever_dropout,
        },
        "data_hashes": {p.name: sha256(p) for p in directory.glob("*.txt")},
        "semantic_metadata": neighbor_metadata if semantic_neighbor_ids is not None else None,
        "protocol": "single-step rolling ground-truth history; time-aware filtered; inverse queries",
        "tie_policy": "average",
        "selection": "validation filtered MRR",
        "variant": "ReGDP",
        "restoration_stage": args.stage,
        "graph_activation": "F.rrelu (original functional default training=False)",
        "history_decoder_enabled": False,
        "decoder_mixture": "raw_only",
        "static_graph_enabled": args.use_static,
        "attention_weight_dropout": args.retriever_dropout,
        "dropout_modules": dropout_modules,
        "diagnostic_batch_coupled": args.stage >= 2,
        "shared_write_policy": "deterministic last query wins" if args.stage >= 2 else None,
        "score_batch": "entire snapshot, forward then inverse queries",
        "smoke_only": bool(args.max_train_snapshots or args.max_eval_snapshots),
    }
    metadata["args"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    metadata_path = args.output / ("test_metadata.json" if args.test else "metadata.json")
    save_json(metadata_path, metadata)
    print(json.dumps(metadata["args"]), flush=True)
    best, best_epoch = (-1.0, -1)
    checkpoint = (
        args.checkpoint if args.test and args.checkpoint is not None else args.output / "best.pt"
    )
    if not args.test:
        for epoch in range(args.epochs):
            start = time.monotonic()
            model.train()
            indices = train_ids[1:]
            if args.max_train_snapshots:
                indices = (
                    sorted(indices, key=lambda i: len(data[i]), reverse=True)[
                        : args.max_train_snapshots
                    ]
                    if args.stress_smoke
                    else indices[: args.max_train_snapshots]
                )
            random.shuffle(indices)
            losses = []
            for step, ix in enumerate(indices):
                graphs = [graph_at(i) for i in train_ids[max(0, ix - args.history_len) : ix]]
                losses.append(
                    train_snapshot(
                        model,
                        graphs,
                        inverse_queries(data[ix], num_relations, device),
                        optimizer,
                        args,
                    )
                )
                if (step + 1) % 100 == 0:
                    print(
                        f"epoch={epoch} step={step + 1}/{len(indices)} loss={np.mean(losses):.6f}",
                        flush=True,
                    )
            validation = evaluate(model, train_ids, valid_ids, data, graph_at, args, device)
            value = validation["filtered"]["MRR"]
            if value > best:
                best, best_epoch = (value, epoch)
                torch.save(
                    {
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "validation": validation,
                        "args": metadata["args"],
                        "code_hashes": metadata["code_hashes"],
                        "semantic_metadata": metadata["semantic_metadata"],
                    },
                    args.output / "best.tmp.pt",
                )
                (args.output / "best.tmp.pt").replace(checkpoint)
            row = {
                "epoch": epoch,
                "loss": float(np.mean(losses)),
                "validation": validation,
                "best_epoch": best_epoch,
                "seconds": time.monotonic() - start,
            }
            with (args.output / "epochs.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            metadata.update(epoch=epoch, best_epoch=best_epoch, best_validation_mrr=best)
            save_json(metadata_path, metadata)
            if epoch - best_epoch >= args.patience:
                break
    state = torch.load(checkpoint, map_location=device)
    for key in (
        "stage",
        "dataset",
        "seed",
        "dim",
        "layers",
        "dropout",
        "gcn_dropout",
        "decoder_dropout",
        "history_len",
        "te_topk",
        "es_topk",
        "no_es",
        "no_te",
        "no_epg",
        "no_ra",
        "no_gate",
        "retriever_dropout",
    ):
        if state["args"][key] != metadata["args"][key]:
            raise ValueError("Checkpoint configuration mismatch: " + key)
    if state.get("code_hashes") != metadata["code_hashes"]:
        raise ValueError("Source changed since training; use the recorded source revision")
    if state.get("semantic_metadata") != metadata["semantic_metadata"]:
        raise ValueError("Semantic data changed since training")
    model.load_state_dict(state["model"])
    testing = evaluate(
        model, list(range(len(train) + len(valid))), test_ids, data, graph_at, args, device
    )
    result = {
        "dataset": args.dataset,
        "seed": args.seed,
        "stage": args.stage,
        "variant": "ReGDP",
        "diagnostic_batch_coupled": args.stage >= 2,
        "best_epoch": state["epoch"],
        "validation": state["validation"],
        "test": testing,
        "smoke_only": metadata["smoke_only"],
    }
    save_json(args.output / ("independent_test.json" if args.test else "results.json"), result)
    metadata.update(status="completed", finished_at=utcnow(), result=result)
    save_json(args.output / ("test_metadata.json" if args.test else "metadata.json"), metadata)
    print(json.dumps(result), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="ReGDP training and evaluation with fixed dataset dropout profiles.",
        allow_abbrev=False,
    )
    parser.add_argument("-d", "--dataset", default="ICEWS18", choices=list(DATASET_DROPOUT))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--dim", type=int, default=200)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-norm", type=float, default=1.0)
    parser.add_argument("--history-len", type=int)
    parser.add_argument("--te-topk", type=int)
    parser.add_argument("--es-topk", type=int)
    parser.add_argument("--train-batch-size", type=int, default=0)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument(
        "--stress-smoke", action="store_true", help="Use largest training snapshots in smoke checks"
    )
    parser.add_argument("--max-train-snapshots", type=int, default=0)
    parser.add_argument("--max-eval-snapshots", type=int, default=0)
    for flag in ("no-es", "no-te", "no-epg", "no-ra", "no-gate", "test"):
        parser.add_argument("--" + flag, action="store_true")
    parser.set_defaults(stage=3, use_static=False)
    args = parser.parse_args(argv)
    for name in ("output", "checkpoint"):
        path = getattr(args, name)
        if path is not None and path.is_absolute():
            parser.error(f"--{name} must be a relative path from the project root")
    apply_dataset_dropout(args)
    if args.checkpoint is not None and (not args.test):
        parser.error("--checkpoint requires --test")
    if args.stress_smoke and (not (args.max_train_snapshots and args.max_eval_snapshots)):
        parser.error("--stress-smoke requires limited train and evaluation snapshots")
    if args.train_batch_size:
        parser.error("Use full-snapshot training for this controlled study")
    defaults = load_dataset_settings(args.dataset)
    args.history_len = args.history_len or defaults["history_len"]
    args.te_topk = args.te_topk or defaults["te_topk"]
    args.es_topk = args.es_topk or defaults["es_topk"]
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() and (not args.test):
        raise FileExistsError("Use a new output directory; refusing to overwrite a run")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        run(args)
    except BaseException as error:
        save_json(
            args.output / "failure.json",
            {
                "status": "failed",
                "time": utcnow(),
                "error": repr(error),
                "traceback": traceback.format_exc(),
            },
        )
        meta_path = args.output / ("test_metadata.json" if args.test else "metadata.json")
        if meta_path.exists():
            failed = json.loads(meta_path.read_text())
            failed.update(status="failed", finished_at=utcnow(), error=repr(error))
            save_json(meta_path, failed)
        raise


if __name__ == "__main__":
    main()
