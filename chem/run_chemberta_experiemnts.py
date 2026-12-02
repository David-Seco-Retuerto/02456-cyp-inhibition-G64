# AI-assisted adaptation of your teammate's experiment logs and seed launcher.
import subprocess
import sys
from pathlib import Path


chem_folder = Path(__file__).resolve().parent
project = chem_folder.parent
results = chem_folder / 'results'

#configurations for a bunch of different hyper parameter settings to choose optimal hyperparamters for multiseed testing
tests = {
    'frozen_linear': 'readout=linear model.freeze_encoder=true train.batch_size=8',
    'frozen_mlp': 'readout=mlp model.freeze_encoder=true train.batch_size=8',
    'finetuned_linear': 'readout=linear model.freeze_encoder=false train.batch_size=8',
    'finetuned_mlp': 'readout=mlp model.freeze_encoder=false train.batch_size=8',
    'batch4_linear': 'readout=linear model.freeze_encoder=false train.batch_size=4',
    'batch4_mlp': 'readout=mlp model.freeze_encoder=false train.batch_size=4',
    'dropout_mlp': 'readout=mlp model.freeze_encoder=false readout.dropout=0.3 train.batch_size=8',
    'encoder_lr_linear': 'readout=linear model.freeze_encoder=false model.encoder_lr=3e-6 train.batch_size=8',
    'encoder_lr_mlp': 'readout=mlp model.freeze_encoder=false model.encoder_lr=3e-6 train.batch_size=8',
    'readout_lr_linear': 'readout=linear model.freeze_encoder=false model.readout_lr=3e-4 train.batch_size=8',
    'readout_lr_mlp': 'readout=mlp model.freeze_encoder=false model.readout_lr=3e-4 train.batch_size=8',
    'weight_decay_linear': 'readout=linear model.freeze_encoder=false train.weight_decay=1e-3 train.batch_size=8',
    'weight_decay_mlp': 'readout=mlp model.freeze_encoder=false train.weight_decay=1e-3 train.batch_size=8',
}

# loop for testing hyper parameters, will be stored in sweep folder in results
for task in ('regression', 'classification'):
    for name, settings in tests.items():
        print(f'\nRunning {task}, {name}, seed 42', flush=True)
        run_dir = results / 'sweep' / task / name / 'seed_42'
        subprocess.run(
            [sys.executable, 'finetune.py', 'model=chemberta',
             f'task={task}', 'seed=42', 'device=cuda',
             'train.epochs=20', 'evaluate_test=false', *settings.split(),
             f'hydra.run.dir={run_dir.as_posix()}'],
            cwd=project,
            check=True,
        )


# also checking the best hyperparameters chosen in atomjepa in the event that it happened to perform as good, and maybe for comparisison. 
seeds = [19, 37, 73, 101, 251, 509, 1009, 2027, 4093, 8191]
experiments = [
    ('regression', 'R1', 'readout=mlp model.freeze_encoder=false'),
    ('classification', 'C1', 'readout=linear model.freeze_encoder=false'),
    ('regression', 'R2', 'readout=mlp model.freeze_encoder=true'),
    ('classification', 'C2', 'readout=mlp model.freeze_encoder=false'),
]

for seed in seeds:
    for task, name, settings in experiments:
        run_dir = results / task / 'chemberta' / name / f'seed_{seed}'
        print(f'\nRunning {task}, {name}, seed {seed}', flush=True)
        subprocess.run(
            [sys.executable, 'finetune.py', 'model=chemberta',
             f'task={task}', f'seed={seed}', 'device=cuda',
             'train.epochs=20', 'train.batch_size=8',
             'evaluate_test=false', *settings.split(),
             f'hydra.run.dir={run_dir.as_posix()}'],
            cwd=project,
            check=True,
        )
