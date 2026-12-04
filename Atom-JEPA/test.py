import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

from finetune import predict, metrics
from models import MODELS
from prepare_data import REG, CLS

parser = argparse.ArgumentParser()

parser.add_argument("--checkpoint", required=True)
parser.add_argument("--device", default="cuda")

args = parser.parse_args()

checkpoint = Path(args.checkpoint)
out = checkpoint.parent

# Load the best validation checkpoint
saved = torch.load(
    checkpoint,
    map_location="cpu",
    weights_only=True
)

cfg = OmegaConf.create(saved["config"])
cfg.device = args.device

task = cfg.task
targets = REG if task == "regression" else CLS
data = Path(cfg.data)

print("Task:", task)
print("Seed:", cfg.seed)
print("Best epoch:", saved["epoch"])
print("Checkpoint:", checkpoint)


# Make sure the data splits have not changed since training
metadata = json.loads(
    (out / "config.json").read_text()
)

for split in ["train", "val", "test"]:

    path = data / task / f"{split}.csv"

    current_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if current_hash != metadata["split_sha256"][split]:
        raise ValueError(f"{split} split has changed")


train_all = pd.read_csv(data / task / "train.csv")
val_all = pd.read_csv(data / task / "val.csv")
test = pd.read_csv(data / task / "test.csv")

train = train_all[
    train_all[targets].notna().any(axis=1)
].copy()

frame = pd.concat(
    [train_all, val_all],
    ignore_index=True
)

if not len(test):
    raise ValueError("Empty test set")

if set(frame.canonical_smiles) & set(test.canonical_smiles):
    raise ValueError("Molecule leakage into test set")


# Rebuild the model using the saved configuration
model = MODELS[cfg.model.type](
    cfg.model,
    cfg.readout,
    len(targets),
    data,
    cfg.device
)

# Restore preprocessing using the original training split
model.fit_preprocessing(train)

model.load_state_dict(saved["model"])

mean = saved["mean"].to(model.device)
std = saved["std"].to(model.device)

model.eval()


test_loader = model.loader(
    test,
    targets,
    cfg.train.batch_size,
    shuffle=False
)


# Evaluate without retraining the model
with torch.no_grad():

    predictions = predict(
        model,
        test_loader,
        task,
        mean,
        std
    )


test_scores = metrics(
    test,
    predictions,
    targets,
    task
)


# Save metrics and predictions in the original run folder
(out / "test_metrics.json").write_text(
    json.dumps(test_scores, indent=2)
)

output = test[["SMILES", "Molecule_Name"]].copy()
output[targets] = predictions

output.to_csv(
    out / "test_predictions.csv",
    index=False
)

print("\nTEST RESULTS")
print(json.dumps(test_scores, indent=2))

print("\nTest evaluation completed.")
print("Results saved in:", out)
