# HYPERION: Fine-Grained Hypersphere Alignment for Robust Federated Graph Learning
<!-- 
Guancheng Wan, Xiaoran Shang, Guibin Zhang, Jinhe Bi, Yuxin Wu, Liangtao Zheng, Xin Lin, Yue Liu, Yanbiao Ma, Wenke Huang, Bo Du -->

<p align="center">
  <img src="image.png" alt="HYPERION Framework" width="900"/>
</p>

## ✨ Abstract
Robust Federated Graph Learning (FGL) trains GNNs collaboratively under privacy constraints but is vulnerable to subtle structural and label noise. HYPERION addresses this via fine-grained hypersphere alignment: clients learn topology-sensitive hyperspherical prototypes to separate classes while preserving intra-class structure; the server performs geometric-aware hyperspherical purification to distill robust global prototypes and suppress noisy updates. All components operate in a unified hyperspherical space, improving robustness across diverse noise types and datasets.

## 🚀 Getting Started
### Requirements
- Python 3.9+
- PyTorch (GPU recommended)
- PyTorch Geometric (PyG)
- Common libs: numpy, scipy, scikit-learn, networkx, tqdm, ogb, gdown

Install PyTorch and PyG per your CUDA/version from their official guides, then:
```bash
pip install -U numpy scipy scikit-learn networkx tqdm ogb gdown
```

### Datasets
- Automatically managed under `datasets/raw_data/` (configurable via `--dataset_dir`).
- Typical options: `cora`, `citeseer`, `pubmed`, `physics`, `amazon_ratings`.

## ⚙️ Quick Start
HYPERION uses prototype-based learning and should be paired with the prototype-enabled backbone.

- HYPERION (recommended):
```bash
python main.py \
  --fed_algorithm FedGNNProto \
  --model GNNPrototypeNet \
  --dataset cora \
  --num_clients 10 \
  --num_rounds 100 \
  --num_epochs 3 \
  --noise_type pair \
  --noise_rate 0.5 \
  --retain_ratio 0.95 \
  --pruning_epochs 50 \
  --tau 0.6 \
  --p 0.5 \
  --learning_rate 0.005 \
  --device_id 0 \
  --seed 0
```

- Baseline (FedAvg + GCN):
```bash
python main.py \
  --fed_algorithm FedAvg \
  --model GCN \
  --dataset cora \
  --num_clients 10 \
  --num_rounds 100 \
  --num_epochs 3 \
  --learning_rate 0.005 \
  --device_id 0 \
  --seed 0
```

## 🔧 Key Hyperparameters (brief)
- `--fed_algorithm`: `FedGNNProto` (HYPERION) | `FedAvg` (baseline).
- `--model`: `GNNPrototypeNet` (with prototypes) | `GCN`.
- FL scale: `--num_clients`, communication: `--num_rounds`, local train: `--num_epochs`.
- Noise control: `--noise_type` in `{clean,pair,uniform,random}`, `--noise_rate` in `[0,1]`.
- Prototype learning (HYPERION):
  - `--tau` temperature, `--p` perturbation strength.
  - Loss weights: `--clst`, `--sep`, `--proto_contrast_weight`, `--alpha`.
  - Pruning: `--retain_ratio`, `--pruning_epochs`.
- Distillation (server): `--wkd_temperature`, `--sinkhorn_lambda`, `--wkd_sinkhorn_iter`.

Defaults can be found in `args.py`. Logs are saved to `logs/` (configurable with `--logs_dir`).

## 📦 Project Layout
- `main.py`: entry point.
- `args.py`: CLI arguments and defaults.
- `algorithm/FedGNNProto.py`: HYPERION server/client with hyperspherical prototypes and purification.
- `algorithm/FedAvg.py`: FedAvg baseline.
- `backbone/GNNPrototypeNet.py`: prototype-enabled backbone (pairs with `FedGNNProto`).
- `backbone/GCN.py`: standard GCN backbone (pairs with `FedAvg`).
- `datasets/`: loading, partitioning, and processing utilities.
- `tasks/node_classification_task.py`: training/evaluation pipeline.
- `utils/`: logging, seed, runtime config.
- `noise/labelnoise.py`: label noise utilities.

<!-- 
## 📚 Citation
If you find this repository useful, please consider citing:

```bibtex
@inproceedings{HYPERION_NeurIPS25,
  title={{HYPERION}: Fine-Grained Hypersphere Alignment for Robust Federated Graph Learning},
  author={Wan, Guancheng and Shang, Xiaoran and Zhang, Guibin and Bi, Jinhe and Wu, Yuxin and Zheng, Liangtao and Lin, Xin and Liu, Yue and Ma, Yanbiao and Huang, Wenke and Du, Bo},
  booktitle={NeurIPS},
  year={2025}
}
``` -->
