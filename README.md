
# SKG-CD: A Knowledge-Enhanced Cold Diffusion Model for Urban Traffic Flow Generation

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](./path/to/your_paper.pdf)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Pytorch](https://img.shields.io/badge/PyTorch-%3E%3D2.0.0-ee4c2c.svg)](https://pytorch.org/)

This is the official PyTorch implementation for the paper **"A Knowledge-Enhanced Cold Diffusion Model for Urban Traffic Flow Generation"**.

> **Authors**: Xianglan Gao and Ming Xu and Jiangtao Niu
>
> **Status**: Under Review / Work in Progress

## 📖 Abstract

Existing models for urban traffic flow generation struggle with capturing complex spatio-temporal dependencies and maintaining structural fidelity due to stochastic noising processes[cite: 6, 7]. To address this, we propose **SKG-CD** (Segment Knowledge Graph enhanced Cold Diffusion)[cite: 8].

**SKG-CD** innovates in three key aspects:
1.  **Deterministic Cold Diffusion**: We replace Gaussian noise with a deterministic blurring mechanism to preserve the intrinsic structure of traffic data[cite: 9].
2.  **SKG & KGST-Block**: We construct a Road Segment Knowledge Graph (SKG) [cite: 10] and design a **KGST-Block** (combining **R-GCN** and **RetNet**) to capture high-order semantic relationships and long-term temporal dependencies[cite: 11].
3.  **Flow Estimator Guidance**: We introduce a conditional diffusion process guided by an auxiliary flow estimator to handle the extreme spatial heterogeneity of urban traffic[cite: 12].

Experimental results on large-scale real-world datasets demonstrate that SKG-CD significantly outperforms state-of-the-art baselines in both numerical accuracy and distributional similarity[cite: 13].

## 🏗️ Model Architecture

### 1. Overall Framework: Guided Cold Diffusion
The proposed SKG-CD adopts a deterministic degradation-restoration framework. To handle the spatial heterogeneity of traffic flow, we introduce a **Condition Module** containing a **Volume Estimator**.

![Framework](assets/figure2.png)
*Figure 1: The overall framework of SKG-CD[cite: 97]. (a) The Cold Diffusion process with deterministic degradation. (b) The Condition Module that explicitly predicts volume scale ($\hat{s}$) to guide the restoration.*

As shown above, the model is trained with a joint loss function[cite: 93]:
- $\mathcal{L}_{recon}$: Reconstructs the original flow $X_0$ from the blurred state $X_t$.
- $\mathcal{L}_{guide}$: Supervises the Volume Estimator to ensure accurate flow intensity guidance.

### 2. Core Network: Knowledge-Enhanced Restoration
The backbone of our model is the **KGST-Block** (Knowledge-Enhanced Spatio-Temporal Block), which effectively decouples and fuses spatio-temporal dependencies under the guidance of Knowledge Graph Embeddings ($E_{KG}$).

![Restoration Network](assets/figure3.png)
*Figure 2: The detailed architecture of the Reverse Restoration Network[cite: 111]. It features a parallel Spatial Block (R-GCN) and Temporal Block (RetNet), fused via Gated Attention.*

Key Technical Components:
- **Spatial Block**: Utilizes **R-GCN** [cite: 106] to aggregate information from neighbors defined in the SKG (e.g., *NearBy*, *SimilarFunc*).
- **Temporal Block**: Employs **RetNet (Retention Network)** [cite: 107] for efficient multi-scale temporal modeling.
- **Gated Attention Fusion**: Adaptively fuses spatial and temporal features using knowledge embeddings[cite: 110].
- **FiLM Layer**: Injects the condition vector ($Cond$) and knowledge embeddings ($E_{KG}$) to modulate feature representations[cite: 114].

## 📂 Project Structure

```text
SKG-CD/
├── configs/                  # Configuration files (YAML)
│   ├── beijing_pretrain.yaml # Config for SKG Embedding (TuckER)
│   └── beijing_train.yaml    # Config for SKG-CD Diffusion Model
├── data/                     # Data directory
│   ├── processed/            # Processed tensor data & SKG
│   └── raw/                  # Raw GPS trajectory data
├── assets/                   # Images for README
│   ├── figure2.png
│   └── figure3.png
├── scripts/                  # Shell scripts for one-click execution
│   ├── pretrain.sh           # Step 1: Pre-train Knowledge Graph Embeddings
│   ├── train.sh              # Step 2: Train the main Diffusion Model
│   └── sample.sh             # Step 3: Inference / Sampling
├── skg_cd/                   # Source code package
│   ├── datasets/             # Data loading logic
│   ├── engine/               # Trainers and Evaluators
│   ├── models/               # Model definitions
│   │   ├── flow_diffusion.py # Main SKG-CD Model & Cold Diffusion logic
│   │   ├── kgst_block.py     # KGST-Block (R-GCN + RetNet) implementation
│   │   └── tucker.py         # TuckER model for KGE
│   └── utils/                # Utilities (metrics, logger, etc.)
├── main.py                   # Main entry point
└── requirements.txt          # Python dependencies
````

## 🚀 Getting Started

### 1\. Environment Setup

We recommend using Anaconda to manage the environment.

```bash
git clone [https://github.com/your_username/SKG-CD.git](https://github.com/your_username/SKG-CD.git)
cd SKG-CD

# Create environment (Python 3.9+)
conda create -n skgcd python=3.9
conda activate skgcd

# Install Pytorch (Adjust cuda version according to your driver)
pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)

# Install other dependencies
pip install -r requirements.txt
```

*Key dependencies: `torch`, `torch_geometric` (for R-GCN), `torchscale` (for RetNet), `accelerate`.*

### 2\. Data Preparation

[cite\_start]Please download the Beijing Taxi Dataset (or your custom dataset) and organize it as follows[cite: 123]:

```bash
data/
└── raw/
    └── beijing/
        ├── trajectory_data.csv
        ├── road_network.graphml
        └── poi_data.json
```

*(Note: Please refer to `skg_cd/datasets/preprocess.py` for details on generating the Flow Matrix and SKG triples.)*

### 3\. Training

The training process is divided into two steps to ensure stable knowledge injection.

**Step 1: Pre-train Knowledge Graph Embeddings (TuckER)**
[cite\_start]This step learns the semantic representations ($E_{\mathcal{KG}}$) of road segments to initialize the embeddings[cite: 67].

```bash
bash scripts/pretrain.sh
# Output: data/processed/beijing/pretrained_entity_embeddings.npz
```

**Step 2: Train SKG-CD Model**
Train the diffusion model using the pre-trained embeddings and flow estimator guidance.

```bash
bash scripts/train.sh
```

Model checkpoints and logs will be saved in `experiments/beijing_SKGCD/`.

### 4\. Sampling & Evaluation

To generate traffic flows and evaluate against Ground Truth:

```bash
# Modify CHECKPOINT_PATH in the script before running
bash scripts/sample.sh
```

[cite\_start]This will calculate metrics including **MAE**, **RMSE**, **SMAPE**, and **MMD**[cite: 129].

## 📊 Main Results

[cite\_start]Comparison with state-of-the-art baselines on the Beijing dataset[cite: 141]:

| Model | MAE $\downarrow$ | RMSE $\downarrow$ | SMAPE $\downarrow$ | MMD $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: |
| CVAE | 33.39 | 46.39 | 0.7162 | 5.5495 |
| RCGAN | 38.18 | 55.48 | 0.7994 | 6.1728 |
| STGCN (adapted) | 27.65 | 38.03 | 0.7631 | 5.7442 |
| KST-Diff | 23.54 | 36.30 | 0.6198 | 5.2247 |
| CSDI (adapted) | 38.51 | 49.10 | 0.8985 | 7.0787 |
| **SKG-CD (Ours)** | **21.21** | **33.74** | **0.5917** | **4.9786** |
| *Improvement* | *+9.9%* | *+7.1%* | *+4.5%* | *+4.7%* |

## 🧩 Ablation Study

[cite\_start]We validated the effectiveness of each component[cite: 162]:

  - **w/o Guidance**: Removing the Volume Estimator (Fig 1.b) leads to significant performance drops (MAE +19.8%).
  - **w/o SKG**: Removing Semantic Knowledge implies the importance of R-GCN in the Spatial Block.
  - **w/o Fusion**: Replacing Gated Attention Fusion with simple concatenation shows the worst performance.

## 🖊️ Citation

If you find this code or paper useful for your research, please cite:

```bibtex
@article{skgcd_202x,
  title={A Knowledge-Enhanced Cold Diffusion Model for Urban Traffic Flow Generation},
  author={Xianglan Gao and Ming Xu and Jiangtao Niu},
  journal={arXiv preprint arXiv:xxxx.xxxxx},
  year={202X}
}
```

## 📧 Contact

For any questions, please open an issue or contact [Author Email].
