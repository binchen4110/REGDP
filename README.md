# ReGDP

Implementation of **ReGDP** for *Transferring Patterns, Steering Evolution: Retrieval-Guided Dynamic Prompts for Temporal Knowledge Graph Reasoning*.

## Code Structure

```text
REGDP-released
├── configs
├── data
│   ├── ICEWS14
│   ├── ICEWS18
│   ├── ICEWS05-15
│   └── GDELT
├── checkpoints
├── regdp
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── layers.py
│   ├── model.py
│   ├── decoder.py
│   ├── metrics.py
│   └── train.py
├── scripts
│   ├── python_env.sh
│   └── run_all_datasets.py
├── requirements.txt
├── README.md
└── main.py
```

## Dependency

The validated environment uses Python 3.9, PyTorch 2.2.1, DGL 2.2.1, and CUDA 12.1.

```bash
pip install -r requirements.txt
```


## Train

**ICEWS14**

```bash
nohup bash scripts/python_env.sh -u main.py -d ICEWS14 --gpu 0 --output runs/ICEWS14 > icews14.log 2>&1 &
```

**ICEWS18**

```bash
nohup bash scripts/python_env.sh -u main.py -d ICEWS18 --gpu 0 --output runs/ICEWS18 > icews18.log 2>&1 &
```

**ICEWS05-15**

```bash
nohup bash scripts/python_env.sh -u main.py -d ICEWS05-15 --gpu 0 --output runs/ICEWS05-15 > icews05-15.log 2>&1 &
```

**GDELT**

```bash
nohup bash scripts/python_env.sh -u main.py -d GDELT --gpu 0 --output runs/GDELT > gdelt.log 2>&1 &
```

Choose the GPU index for each job according to the available devices. The batch launcher distributes all four datasets across the requested GPUs, trains each model, and independently reloads its best checkpoint for testing.

```bash
bash scripts/python_env.sh scripts/run_all_datasets.py --gpus 0 1 --output runs
```

## Test

Reload a newly trained model using its training output directory.

```bash
bash scripts/python_env.sh main.py -d ICEWS14 --gpu 0 --output runs/ICEWS14 --test
```
