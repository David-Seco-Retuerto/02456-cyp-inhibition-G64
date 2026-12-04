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


# INPUT ARGUMENTS
parser = argparse.ArgumentParser()

parser.add_argument("--checkpoint", required=True)
parser.add_argument("--device", default="cuda")

args = parser.parse_args()

checkpoint = Path(args.checkpoint)
out = checkpoint.parent


# LOAD SAVED CHECKPOINT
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


# VERIFY ORIGINAL DATA SPLITS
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


# LOAD DATA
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


# RECONSTRUCT MODEL ARCHITECTURE
model = MODELS[cfg.model.type](
    cfg.model,
    cfg.readout,
    len(targets),
    data,
    cfg.device
)

# Restore preprocessing using the original training split
model.fit_preprocessing(train)


# RESTORE TRAINED WEIGHTS
model.load_state_dict(saved["model"])

mean = saved["mean"].to(model.device)
std = saved["std"].to(model.device)

model.eval()


# CREATE TEST DATALOADER
test_loader = model.loader(
    test,
    targets,
    cfg.train.batch_size,
    shuffle=False
)


# TEST INFERENCE ONLY
with torch.no_grad():

    predictions = predict(
        model,
        test_loader,
        task,
        mean,
        std
    )


# CALCULATE TEST METRICS
test_scores = metrics(
    test,
    predictions,
    targets,
    task
)


# SAVE TEST RESULTS
(out / "test_metrics.json").write_text(
    json.dumps(test_scores, indent=2)
)

output = test[["SMILES", "Molecule_Name"]].copy()
output[targets] = predictions

output.to_csv(
    out / "test_predictions.csv",
    index=False
)


# DISPLAY RESULTS
print("\nTEST RESULTS")
print(json.dumps(test_scores, indent=2))

print("\nTest evaluation completed.")
print("Results saved in:", out)
