import json
from pathlib import Path

import torch

DATASET_DROPOUT = {
    "ICEWS14": (0.3, 0.3, 0.25),
    "ICEWS18": (0.4, 0.2, 0.25),
    "ICEWS05-15": (0.3, 0.35, 0.2),
    "GDELT": (0.45, 0.2, 0.3),
}


def apply_dataset_dropout(args):
    try:
        (graph, decoder, attention) = DATASET_DROPOUT[args.dataset]
    except KeyError as error:
        raise ValueError(f"Unsupported dataset: {args.dataset}") from error
    args.gcn_dropout = graph
    args.decoder_dropout = decoder
    args.retriever_dropout = attention
    args.dropout = 0.2


def configure_dropout(model, gcn_dropout, decoder_dropout):
    if not (0 <= gcn_dropout < 1 and 0 <= decoder_dropout < 1):
        raise ValueError("Dropout probabilities must be in [0, 1)")
    for layer in model.graph_layers:
        layer.dropout.p = gcn_dropout
    model.entity_decoder.dropout.p = decoder_dropout
    actual = {
        name: module.p
        for (name, module) in model.named_modules()
        if isinstance(module, torch.nn.Dropout)
    }
    expected = {f"graph_layers.{i}.dropout": gcn_dropout for i in range(len(model.graph_layers))}
    expected.update({"entity_decoder.dropout": decoder_dropout})
    assert actual == expected, (actual, expected)
    return actual


def load_dataset_settings(dataset):
    path = Path("configs") / f"{dataset}.json"
    settings = json.loads(path.read_text())
    if settings["dataset"] != dataset:
        raise ValueError("Dataset configuration name mismatch")
    for name in ("history_len", "te_topk", "es_topk"):
        value = settings[name]
        if type(value) is not int or value <= 0:
            raise ValueError(f"Invalid dataset setting: {name}")
    return settings
