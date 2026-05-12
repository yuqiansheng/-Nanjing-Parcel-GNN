from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from nanjing_hetero_stgnn.constants import OUTPUT_ROOT
from nanjing_hetero_stgnn.data import build_dataset
from nanjing_hetero_stgnn.metrics import masked_distribution_metrics, save_metrics
from nanjing_hetero_stgnn.model import HeteroSTGNNRegressor


def distribution_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    eps = 1e-8
    masked_pred = prediction[mask]
    masked_target = target[mask]
    return -(masked_target * torch.log(masked_pred + eps)).sum(dim=-1).mean()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a cleaned hetero spatiotemporal GNN baseline.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.6)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    dataset = build_dataset(
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    block_features = dataset.block_features.to(device)
    metro_features = dataset.metro_features.to(device)
    road_features = dataset.road_features.to(device)
    target = dataset.target.to(device)
    relation_edges = {name: edge.to(device) for name, edge in dataset.relation_edges.items()}

    train_mask = dataset.train_mask.to(device)
    val_mask = dataset.val_mask.to(device)
    test_mask = dataset.test_mask.to(device)

    model = HeteroSTGNNRegressor(
        block_input_dim=dataset.block_features.shape[-1],
        metro_input_dim=dataset.metro_features.shape[-1],
        road_input_dim=dataset.road_features.shape[-1],
        hidden_dim=args.hidden_dim,
        output_dim=dataset.target.shape[-1],
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_state = None
    best_val_mae = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        prediction = model(block_features, metro_features, road_features, relation_edges)
        loss = distribution_loss(prediction, target, train_mask)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            prediction = model(block_features, metro_features, road_features, relation_edges)
            train_metrics = masked_distribution_metrics(prediction, target, train_mask)
            val_metrics = masked_distribution_metrics(prediction, target, val_mask)

        history.append(
            {
                "epoch": epoch,
                "loss": float(loss.item()),
                "train_mae": train_metrics["mae"],
                "val_mae": val_metrics["mae"],
            }
        )

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:03d} | "
                f"loss={loss.item():.4f} | "
                f"train_mae={train_metrics['mae']:.4f} | "
                f"val_mae={val_metrics['mae']:.4f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        final_prediction = model(block_features, metro_features, road_features, relation_edges).cpu()

    metrics = {
        "train": masked_distribution_metrics(final_prediction, dataset.target, dataset.train_mask),
        "val": masked_distribution_metrics(final_prediction, dataset.target, dataset.val_mask),
        "test": masked_distribution_metrics(final_prediction, dataset.target, dataset.test_mask),
        "num_blocks": len(dataset.block_ids),
        "num_metro_nodes": len(dataset.metro_ids),
        "num_road_nodes": len(dataset.road_ids),
        "num_train_labels": int(dataset.train_mask.sum().item()),
        "num_val_labels": int(dataset.val_mask.sum().item()),
        "num_test_labels": int(dataset.test_mask.sum().item()),
        "poi_types": dataset.poi_types,
        "history": history,
    }
    save_metrics(metrics, OUTPUT_ROOT / "metrics.json")
    torch.save(best_state if best_state is not None else model.state_dict(), OUTPUT_ROOT / "best_model.pt")

    prediction_df = pd.DataFrame(final_prediction.numpy(), columns=dataset.poi_types)
    prediction_df.insert(0, "DIKUAI_202", dataset.block_ids)
    prediction_df["is_labeled_2024"] = dataset.label_mask.numpy().astype(int)
    prediction_df["is_train"] = dataset.train_mask.numpy().astype(int)
    prediction_df["is_val"] = dataset.val_mask.numpy().astype(int)
    prediction_df["is_test"] = dataset.test_mask.numpy().astype(int)
    prediction_df.to_csv(OUTPUT_ROOT / "predictions_2024.csv", index=False, encoding="utf-8-sig")

    print("Final test metrics:", metrics["test"])
    print(f"Saved outputs to: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
