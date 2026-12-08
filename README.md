# SSLite

The pipeline has two stages:

1. **Self-supervised pre-training (SimCLR):** a MobileNetV2 encoder (ImageNet-initialised) is trained on the **training split only** with the NT-Xent contrastive loss. Labels are not used in this stage.
2. **Supervised fine-tuning:** the pre-trained encoder is combined with a CBAM block, global average pooling, a dense layer (512), batch normalisation, dropout (0.3) and a softmax classifier.

A **stratified 70 / 15 / 15** train / validation / test split is used. The test set is touched **only once**, for final evaluation. A **duplicate-integrity audit** (MD5 byte-identical check + perceptual-hash near-duplicate check) is run across all split pairs to rule out data leakage.

---

## Dataset

**RoseLeafInsight: A High-Resolution Image Dataset for Rose Leaf Disease Recognition**

| Item | Details |
|---|---|
| Source | Mendeley Data |
| Link | https://data.mendeley.com/datasets/8chrjdxn79/2 |
| DOI | 10.17632/8chrjdxn79.2 |
| Classes | Healthy, Black Spot, Insect Hole, Yellow Mosaic Virus |
| Original images | 3,228 (Healthy 1,686 · Black Spot 409 · Insect Hole 453 · Yellow Mosaic Virus 680) |
| Augmented version | 12,000 (3,000 per class) |
| Collected in | Manikganj and Dhaka, Bangladesh |
| License | CC BY 4.0 |

### Expected folder structure

The code reads images using **one sub-folder per class**:

```
rose-leaf/
├── Black Spot/
├── Healthy Leaf/
├── Insect Hole/
└── Yellow Mosaic Virus/
```

Class names are taken automatically from the folder names (sorted alphabetically). Folder names above are illustrative; use whatever names are in the downloaded dataset.


## Method

```
Stage 1: SimCLR pre-training (train split, no labels)
  Image ─► Augment ×2 ─► MobileNetV2 ─► GAP ─► Dense(512) ─► Dense(128) ─► NT-Xent loss

Stage 2: Supervised fine-tuning
  Image ─► Pre-trained MobileNetV2 ─► CBAM ─► GAP ─► Dense(512) ─► BN ─► Dropout(0.3) ─► Softmax
```

- **Augmentations (SimCLR):** random horizontal flip, rotation (0.2), zoom (0.2), contrast (0.2), translation (0.1)
- **Loss (stage 1):** NT-Xent, temperature 0.5
- **Loss (stage 2):** sparse categorical cross-entropy
- **Callbacks:** ModelCheckpoint (best `val_loss`), EarlyStopping (patience 8), ReduceLROnPlateau (factor 0.2, patience 3)

---

## Requirements

### Environment
- **Python:** 3.10 or newer (tested on the Kaggle Notebook environment)
- **GPU:** recommended (NVIDIA GPU with CUDA, or Kaggle's free GPU)
- **Framework:** TensorFlow 2.16+ / Keras 3 (the code uses the `.keras` format and `.weights.h5` checkpoints)

### Python packages

```
tensorflow>=2.16
numpy
pandas
scikit-learn
matplotlib
Pillow
imagehash
```

Install with:

```bash
pip install -r requirements.txt
```

Example `requirements.txt`:

```text
tensorflow>=2.16
numpy
pandas
scikit-learn
matplotlib
Pillow
imagehash
```

> On Kaggle, everything except `imagehash` is pre-installed. Run `!pip install imagehash` in the first cell if needed.

---

## Repository Structure

```
.
├── SSLite.ipynb        # Complete pipeline (data split → SSL → fine-tuning → evaluation)
├── requirements.txt    # Python dependencies
└── README.md
```

---

## How to Run

### Option A: Kaggle (recommended, this is how the experiments were run)

1. Download the dataset from [Mendeley](https://data.mendeley.com/datasets/8chrjdxn79/2) and upload it to Kaggle as a **private/public Dataset** (one sub-folder per class).
2. Create a new Kaggle Notebook and upload `SSLite.ipynb` (File → Import Notebook).
3. Add your dataset via **Add Input**.
4. Turn on a GPU: **Settings → Accelerator → GPU**.
5. Set the dataset path in the first cell:
   ```python
   COMBINED_PATH = "/kaggle/input/datasets/<your-username>/<your-dataset-name>"
   ```
6. If `imagehash` is missing, add a cell at the top: `!pip install imagehash`
7. Click **Run All**.

### Option B: Local machine

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset from Mendeley and extract it, e.g. to ./data/rose-leaf

# 5. Open the notebook and change the dataset path
jupyter notebook SSLite.ipynb
```

In the first cell, change:

```python
COMBINED_PATH = "./data/rose-leaf"
```

Then run all cells.

---



### Loading the trained model

The CBAM block uses two small custom layers, so pass them when loading:

```python
import tensorflow as tf
from tensorflow.keras import layers

class ChannelMean(layers.Layer):
    def call(self, x):
        return tf.reduce_mean(x, axis=-1, keepdims=True)

class ChannelMax(layers.Layer):
    def call(self, x):
        return tf.reduce_max(x, axis=-1, keepdims=True)

model = tf.keras.models.load_model(
    "AgriSSL_CBAMNet_final_test_evaluated.keras",
    custom_objects={"ChannelMean": ChannelMean, "ChannelMax": ChannelMax},
)
```

---

## Hyperparameters

| Parameter | Value |
|---|---|
| Image size | 224 × 224 |
| Batch size | 32 |
| SSL epochs | 30 |
| Classifier epochs (max) | 30 |
| SimCLR temperature | 0.5 |
| Optimizer | Adam (lr = 1e-4) |
| Split (train / val / test) | 70 / 15 / 15, stratified |
| Random seed | 42 |

---


## Contact


Sabbir Hossain Durjoy,
Daffodil International University, Bangladesh
📧 hossain15-4724@diu.edu.bd

Zadid Al Lisan,
Daffodil International University, Bangladesh
📧 lisan15-5426@diu.edu.bd

Nusrat Farzana Choudhury,
Daffodil International University, Bangladesh
📧 choudhury35-990@diu.edu.bd

Md Rakibul Islam,
Mälardalen University, Sweden
📧 md.rakibul.islam@mdu.se

Md Alamgir Kabir,
Daffodil International University, Bangladesh
📧 kabir.cse@diu.edu.bd
