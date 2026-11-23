
#!/bin/bash
set -euo pipefail

SEEDS=(19 37 73 101 251 509 1009 2027 4093 8191)

for SEED in "${SEEDS[@]}"; do

    # R1: Regression - Fine-tuned encoder + MLP
    bsub -env "MODEL=atom_jepa,TASK=regression,SEED=$SEED,OVERRIDES=model.freeze_encoder=false train.epochs=20 train.batch_size=8" < finetune.sh

    # C1: Classification - Fine-tuned encoder + Linear
    bsub -env "MODEL=atom_jepa,TASK=classification,SEED=$SEED,OVERRIDES=readout=linear model.freeze_encoder=false train.epochs=20 train.batch_size=8" < finetune.sh

    # R2: Regression - Frozen encoder + MLP
    bsub -env "MODEL=atom_jepa,TASK=regression,SEED=$SEED,OVERRIDES=model.freeze_encoder=true train.epochs=20 train.batch_size=8" < finetune.sh

    
    # C2: Classification - Fine-tuned encoder + MLP
    bsub -env "MODEL=atom_jepa,TASK=classification,SEED=$SEED,OVERRIDES=model.freeze_encoder=false train.epochs=20 train.batch_size=8" < finetune.sh

done
