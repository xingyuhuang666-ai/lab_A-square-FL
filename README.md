# Ota-LC
This is the code of the paper "Efficient Wireless Federated Learning via Low-Rank Gradient Factorization". [[paper]](https://arxiv.org/html/2401.07496v1)

![](System.png)

## Requirements

To install requirements:
```
pip install -r requirements.txt
```

## Datasets

We use MNIST and CIFAR10 datasets for experimants, please download and unzip data under `data/` directory. And the file structure looks like
```
|-data/
|  |-cifar/cifar-10-batches-py/
|  |-mnist/MNIST/raw/
|-src/
```

## Run the code

The `src` directory contains the source code for entire project. The training code is in `src/main_fed.py`. And the defalt setting of arguments is in `src/utils/options.py`.

For example, you can execute the following command:
```
python main_fed.py --mode ota_lc --C 0.1 --Nt 4 --Nr 8 --SNRdB 10
``` 

After the experient, the results will be saved in `/src/outputs/` directory.

## Digital uplink experiments

Run these commands from `src` for a small, paired MNIST check on CPU:

```powershell
$common = '--dataset', 'mnist', '--model', 'mlp', '--gpu', '-1', '--epochs', '4', '--num_users', '3', '--frac', '0.67', '--local_bs', '32', '--train-limit', '96', '--test-limit', '64', '--seed', '1234'
python main_fed.py @common --mode sgd
python main_fed.py @common --mode fedkd_schedule --fedkd-threshold-start 0.90 --fedkd-threshold-end 0.96
python main_fed.py @common --mode fixed_rank --fixed-rank 2
```

The FedKD-style mode uses a linear energy threshold across compression rounds. Fixed rank keeps the configured number of singular values where the layer shape permits it. Both modes count the first round as dense warm-up and use client-local error feedback from the first compressed round. `--non-iid` selects label shards for full MNIST runs.

Each run has its own `config.json` and `rounds.csv`. The `fedkd_schedule` results are saved under `progress/fedkd/result/threshold_schedule` in the thesis workspace. Compression runs also write `layers.csv` with the client, candidate rank, actual encoding, payload size, and relative residual. Uplink bytes are the lengths of the encoded updates. The ordered model schema supplies parameter names, shapes, and dtypes at both ends of the simulation.

## FedKD reproduction on MNIST

Run from `src` with local MNIST files already present. This experiment uses private client mentors, a smaller shared student, adaptive mutual distillation, and SVD compression of the exchanged student gradients in both directions. The MLP transfers logits and its hidden activations. The digital transport simulation counts encoded bytes per recipient.

```powershell
foreach ($seed in 3456, 4567, 5678) {
    foreach ($mode in 'fedavg_large', 'fedavg_small', 'fedkd_dense', 'fedkd') {
        python run_fedkd.py --mode $mode --seed $seed --device cpu --cpu-threads 1 --eval-every 1
    }
}
```

The default pilot uses 4 clients with label-skewed data, 2,048 training examples, 1,024 test examples, and 100 communication rounds. `fedavg_large` and `fedavg_small` train dense shared models of the same sizes as the FedKD mentor and student, respectively. `fedkd_dense` keeps mutual distillation and sends dense student gradients. `fedkd` uses a linear SVD energy threshold from 0.95 to 0.99 on both links.

Use `--evaluation-split validation` for tuning on a holdout from the training split. `--device cuda:0` selects CUDA when available. By default, logs are saved under `progress/fedkd/result/reproduction` in the thesis workspace. Use `--output-root` to choose another directory. Logs include accuracy of the shared model, sample-weighted accuracy of private mentors on their corresponding client test sets, and separate cumulative uplink, downlink, and total byte counts. Clients use the same seeded initialization for the shared model, before the recorded gradient exchanges.
