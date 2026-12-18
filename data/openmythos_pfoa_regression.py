"""
OpenMythos tabular regression example for PFOA removal efficiency.

Target column:
    "Removal efficiency %"

Expected input:
    pfoa-data.csv

Install:
    pip install open-mythos torch pandas numpy scikit-learn matplotlib

Run:
    python openmythos_pfoa_regression.py --csv pfoa-data.csv --epochs 300 --loops 4

Notes:
    OpenMythos is a language-model architecture. This example adapts it to
    tabular regression by replacing the token-input pathway with a numeric
    feature projection and by adding a scalar regression head.
"""

import argparse
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "Removal efficiency %"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TabularDataset(torch.utils.data.Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class OpenMythosRegressor(nn.Module):
    """
    Tabular regression wrapper around OpenMythos.

    The wrapper:
    1. Projects tabular features to the OpenMythos hidden dimension.
    2. Treats each sample as a length-1 sequence.
    3. Uses the recurrent block and/or full model internals when available.
    4. Adds a scalar regression head.

    Because OpenMythos is primarily an autoregressive token model, this class
    includes a safe fallback: if internal hidden-state access differs across
    OpenMythos versions, it uses the projected representation directly. That
    still keeps the script runnable, but for a strict OpenMythos experiment you
    should verify the internal API in your installed version.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        n_heads: int = 4,
        max_loop_iters: int = 4,
        attn_type: str = "gqa",
    ):
        super().__init__()

        from open_mythos.main import OpenMythos, MythosConfig

        config_kwargs = dict(
            vocab_size=1000,
            dim=hidden_dim,
            n_heads=n_heads,
            max_seq_len=1,
            max_loop_iters=max_loop_iters,
            prelude_layers=1,
            coda_layers=1,
            n_experts=4,
            n_shared_experts=1,
            n_experts_per_tok=2,
            expert_dim=max(32, hidden_dim // 4),
            lora_rank=4,
            attn_type=attn_type,
        )

        # GQA usually needs n_kv_heads. MLA may require extra low-rank args.
        if attn_type == "gqa":
            config_kwargs["n_kv_heads"] = n_heads
        else:
            config_kwargs.update(
                n_kv_heads=n_heads,
                kv_lora_rank=32,
                q_lora_rank=64,
                qk_rope_head_dim=16,
                qk_nope_head_dim=16,
                v_head_dim=16,
            )

        self.cfg = MythosConfig(**config_kwargs)
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.backbone = OpenMythos(self.cfg)
        self.reg_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x, n_loops: int = 4):
        h = self.input_proj(x).unsqueeze(1)  # [batch, seq_len=1, hidden_dim]

        # Best-effort use of the OpenMythos recurrent core.
        # Different package versions may expose slightly different internals.
        try:
            if hasattr(self.backbone, "recurrent"):
                rec = self.backbone.recurrent
                try:
                    h = rec(h, h, None, n_loops=n_loops)
                except TypeError:
                    try:
                        h = rec(h, h, n_loops=n_loops)
                    except TypeError:
                        h = rec(h, n_loops=n_loops)
        except Exception as exc:
            print(
                "Warning: OpenMythos recurrent core could not be called. "
                f"Using projected features only. Error: {exc}"
            )

        pooled = h[:, 0, :]
        return self.reg_head(pooled)


def build_preprocessor(df: pd.DataFrame):
    feature_df = df.drop(columns=[TARGET])
    numeric_features = feature_df.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = feature_df.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor, numeric_features, categorical_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="pfoa-data.csv")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--loops", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--attn-type", type=str, default="gqa", choices=["gqa", "mla"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    df = pd.read_csv(args.csv)

    if TARGET not in df.columns:
        raise ValueError(f"Target column not found: {TARGET}")

    df = df.dropna(subset=[TARGET]).copy()
    y = df[TARGET].astype(float).values
    X_df = df.drop(columns=[TARGET])

    print(f"Dataset shape: {df.shape}")
    print(f"Target: {TARGET}")
    print(f"Features: {X_df.columns.tolist()}")

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df, y, test_size=0.20, random_state=args.seed
    )

    X_train_df = X_train_df.reset_index(drop=True)
    X_test_df = X_test_df.reset_index(drop=True)

    preprocessor, numeric_features, categorical_features = build_preprocessor(df)

    # Fit the preprocessor only on the training feature dataframe.
    # Do not concatenate y_train here. Its index no longer matches X_train_df
    # after train_test_split, which can silently expand X_train to the full
    # dataset length and cause DataLoader IndexError.
    X_train = preprocessor.fit_transform(X_train_df)
    X_test = preprocessor.transform(X_test_df)

    assert X_train.shape[0] == len(y_train), (
        f'Mismatch: X_train has {X_train.shape[0]} rows but y_train has {len(y_train)} rows'
    )
    assert X_test.shape[0] == len(y_test), (
        f'Mismatch: X_test has {X_test.shape[0]} rows but y_test has {len(y_test)} rows'
    )

    print(f"Numeric features: {numeric_features}")
    print(f"Categorical features: {categorical_features}")
    print(f"Encoded input dimension: {X_train.shape[1]}")

    train_ds = TabularDataset(X_train, y_train)
    test_x = torch.tensor(X_test, dtype=torch.float32)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OpenMythosRegressor(
        input_dim=X_train.shape[1],
        hidden_dim=args.hidden_dim,
        max_loop_iters=args.loops,
        attn_type=args.attn_type,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            pred = model(xb, n_loops=args.loops)
            loss = loss_fn(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            losses.append(loss.item())

        if epoch == 1 or epoch % 25 == 0:
            print(f"Epoch {epoch:04d} | Train MSE: {np.mean(losses):.4f}")

    model.eval()
    with torch.no_grad():
        preds = model(test_x.to(device), n_loops=args.loops).cpu().numpy().ravel()

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print("\nTest metrics")
    print(f"R2   : {r2:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"MAE  : {mae:.4f}")

    results = pd.DataFrame(
        {
            "y_true": y_test,
            "y_pred": preds,
            "absolute_error": np.abs(y_test - preds),
        }
    )
    results.to_csv("openmythos_pfoa_predictions.csv", index=False)
    print("\nSaved predictions to openmythos_pfoa_predictions.csv")


if __name__ == "__main__":
    main()
