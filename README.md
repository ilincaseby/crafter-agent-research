# Crafter agent research

Comparing deep reinforcement-learning algorithms on
[Crafter](https://github.com/danijar/crafter), a 2D, Minecraft-like open-world
survival benchmark. An agent sees only a 64x64 RGB image, chooses one of 17
discrete actions, and is rewarded for unlocking 22 achievements (collecting
wood, crafting tools, placing tables, defeating zombies, and so on) and for
staying alive.

The PPO, actor-critic, contrastive and DFP experiments are trained from pixels
under the same **1M environment-step budget**, so results can be compared at
equal experience.

## Algorithms

| Directory | Algorithm | Notes |
| --- | --- | --- |
| [`src/ppo/`](src/ppo/README.md) | **PPO** (CleanRL-style) | Main line of work: vanilla PPO plus resource-masking, RGB frame-stacking, IMPALA-ResNet encoder, and hyperparameter-sweep ablations, all with held-out evaluation and HTML reports |
| [`src/sebi/`](src/sebi/) | **On-policy actor-critic + GAE** | CNN + LSTM over a 20-frame observation window |
| [`src/sebi/`](src/sebi/) | **Contrastive actor-critic** | Same RL core plus a KL-guarded supervised-contrastive encoder phase on achievement events |
| [`src/sebi/`](src/sebi/) | **Direct Future Prediction (DFP)** | Predicts future reward/inventory/achievements per action; no critic or Bellman bootstrap |
| [`src/ddqn/`](src/ddqn/) | **Deep Q-learning** | Recurrent Q-network with experience replay and a periodically synced target network |

Detailed algorithm write-ups, every option, and output formats are in
[`src/ppo/README.md`](src/ppo/README.md) and [`scripts/README.md`](scripts/README.md).

## How it fits together

```mermaid
flowchart LR
    subgraph Local["Local checkout"]
        A["src/ALGORITHM/ entrypoint"]
        L["scripts/launch_fep.py"]
    end
    subgraph FEP["FEP cluster (SLURM + Apptainer, 1 GPU)"]
        J["Per-run venv<br/>pip install -r requirements.txt"]
        T["Training on Crafter<br/>(1M env steps / seed)"]
        E["Held-out evaluation<br/>vs. random policy"]
    end
    O["outputs/ and src/logs/<br/>CSV/JSONL metrics, checkpoints,<br/>plots, report.html"]

    A -->|run locally| T
    L -->|snapshot + sbatch| J --> T --> E --> O
    T --> O
```

## Results so far

![Training return of each algorithm over 1M Crafter steps](docs/training_curves.png)

Training return (mean of the last 100 completed episodes) from the runs
committed in this repository: PPO from `outputs/ppo_comparison/` (three seeds,
shaded band is ±1 sample SD across seeds) and the other methods from
`src/logs/` (one seed each). The dashed line is the uniform-random policy's
held-out return. Single-seed curves are indicative only.

PPO held-out evaluation (100 unseen maps per seed, 3 seeds):

| Policy | Mean return | SD across seed means | Crafter score |
| --- | --- | --- | --- |
| PPO | 6.79 | 0.04 | 10.60 |
| Uniform random | 1.38 | 0.08 | 1.43 |

The full interactive report is
[`outputs/ppo_comparison/report.html`](outputs/ppo_comparison/report.html).
Results for the masking, frame-stacking, ResNet, and tuning ablations are
described in [`src/ppo/README.md`](src/ppo/README.md).

## Getting started

Each algorithm has its own pinned `requirements.txt`. PPO needs Python 3.10+.

```powershell
python -m venv .venv
$env:PYTHONUTF8 = "1"   # Windows only: Crafter's setup reads its README without an encoding
.\.venv\Scripts\python.exe -m pip install -r src\ppo\requirements.txt
```

On Linux/macOS use `python3` and `.venv/bin/python`.

### Quick smoke run (seconds, not meaningful learning)

```powershell
.\.venv\Scripts\python.exe src\ppo\experiment.py --device cpu --sync-envs --seeds 1 --total-timesteps 64 --num-envs 2 --num-steps 8 --minibatch-size 8 --update-epochs 1 --max-episode-steps 8 --eval-episodes 2 --output-dir outputs\ppo_smoke
```

### Full experiments

```powershell
# PPO vs. random: train 3 seeds x 1M steps, evaluate, write report.html
.\.venv\Scripts\python.exe src\ppo\experiment.py --device cuda --seeds 1 2 3 --output-dir outputs\ppo_run

# Single PPO training run (add --resource-mask, --frame-stack 4, --encoder impala for ablations)
.\.venv\Scripts\python.exe src\ppo\train.py --seed 1 --device cuda --output-dir outputs\ppo_seed1
```

The `src/sebi/` and `src/ddqn/` scripts are configured with environment
variables and use `src/sebi/requirements.txt` / `src/ddqn/requirements.txt`:

```bash
OUTPUT_DIR=logs/ac-seed42 SEED=42 TOTAL_STEPS=1000000 python3 src/sebi/actor_critic_on_policy.py
OUTPUT_DIR=logs/ac-contrastive-seed42 SEED=42 TOTAL_STEPS=1000000 python3 src/sebi/contrastive_actor_critic_on_policy.py
OUTPUT_DIR=logs/dfp-seed42 SEED=42 TOTAL_STEPS=1000000 python3 src/sebi/direct_future_prediction.py
SEED=42 python3 src/ddqn/vanilla_q_learning.py
```

Output directories must be new; runs are never overwritten.

### Running on the FEP cluster

`scripts/launch_fep.py` snapshots the checkout, creates an isolated environment
inside a container, and submits a single-GPU SLURM job. Arguments after `--`
are forwarded to the entrypoint:

```bash
python3 scripts/launch_fep.py \
  --algorithm PPO \
  --entrypoint src/ppo/experiment.py \
  --image '~/images/qwen25-coder-sft.sif' \
  --requirements src/ppo/requirements.txt \
  --cpus-per-task 8 \
  -- --device cuda --seeds 1 2 3 --total-timesteps 1000000
```

Prerequisites, monitoring, and download commands are in
[`scripts/README.md`](scripts/README.md).

## Repository layout

```text
src/ppo/          PPO, ablation runners, evaluation and report generation
src/sebi/         Actor-critic, contrastive actor-critic, DFP (+ notebook)
src/ddqn/         Recurrent deep Q-learning (+ notebook)
src/logs/         Committed metrics, plots and checkpoints for the src/sebi runs
outputs/          Committed PPO-vs-random experiment (CSV, TensorBoard, report)
scripts/          FEP/SLURM launcher
tests/            unittest suites for every algorithm and the launcher
docs/             README figures
```

## Development

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
python -m pip install -r requirements-dev.txt; black .
```
