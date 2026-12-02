# AI-assisted launcher: candidates selected from the ChemBERTa validation sweep.
import subprocess
import sys
from pathlib import Path


chem_folder = Path(__file__).resolve().parent
project = chem_folder.parent
results = chem_folder / 'results' / 'shortlist'
seeds = [19, 37, 73, 101, 251, 509, 1009, 2027, 4093, 8191]


#from the sweep expereiemet, it was apparent that these 4 settings were the best hyperparameters in performance for validation, so we choose them for the multiseed to check its not a fluke
experiments = [
    ('regression', 'readout_lr_mlp', 'readout=mlp model.freeze_encoder=false model.readout_lr=3e-4'),
    ('regression', 'finetuned_linear', 'readout=linear model.freeze_encoder=false'),
    ('classification', 'encoder_lr_mlp', 'readout=mlp model.freeze_encoder=false model.encoder_lr=3e-6'),
    ('classification', 'weight_decay_mlp', 'readout=mlp model.freeze_encoder=false train.weight_decay=1e-3'),
]

#result will be stored in folder shortlist in results
for seed in seeds:
    for task, name, settings in experiments:
        run_dir = results / task / name / f'seed_{seed}'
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
