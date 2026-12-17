# GEM

Official implementation of **Generalization-Enhanced Deep Multi-View Clustering with Cross-View Collaborative Hypergraph Neural Networks** (AAAI 2027).

GEM learns from the first split of a multi-view dataset. For each unseen split, it rebuilds the view-specific hypergraphs and runs K-Means on the learned representations. The shared clustering head provides soft assignments that align local cluster IDs across splits.

## Quick start

The reference experiments used Python 3.9.25, PyTorch 1.9.0 with CUDA 10.2, cuDNN 7.6.5 and an NVIDIA Tesla V100S GPU. [requirements.txt](requirements.txt) pins the Python packages and includes the [PyTorch CUDA 10.2 wheel index](https://download.pytorch.org/whl/cu102/torch/).

```bash
git clone https://github.com/ljwzz37/GEM.git
cd GEM
conda create -n gem python=3.9.25 -y
conda activate gem
python -m pip install -r requirements.txt
python train.py --help
```

To try WebKB, place `WebKB.mat` in `data/` next to `train.py`. Only the files for the selected dataset are required.

```bash
python train.py --dataset Web --seed 10 --gpu 0
```

The default run trains on 526 samples and evaluates the remaining 525. The reference run for this seed printed the following line.

```text
Overall: ACC=95.62 NMI=71.50 ARI=81.85
```

## Data preparation

The repository does not include the datasets. Use MATLAB files readable by `scipy.io.loadmat` and preserve the sample order across all views and labels. File names are case-sensitive on Linux.

```text
data/
├── WebKB.mat
├── BDGP.mat
├── cifar100.mat
├── XuZhou/
│   └── XuZhou.mat
├── Augsburg/
│   ├── TestImage.mat
│   ├── data_HS_LR.mat
│   ├── data_SAR_HR.mat
│   └── data_DSM.mat
└── MUUFL/
    └── muufl.mat
```

[The data loader](data_loader.py) uses the repository's `data/` directory if it exists. Otherwise, it looks for `data/` one level above the repository.

| `--dataset` | MATLAB variables and layout | Splits | Train | Unseen |
| --- | --- | ---: | ---: | ---: |
| `Web` (WebKB) | `X` is a 1 × 2 cell array of view matrices. Labels are in `gnd`. | 2 | 526 | 525 |
| `BDGP` | `X1` and `X2` have one row per sample. Labels are in `Y`. | 5 | 500 | 2,000 |
| `CIFAR100` | `data` contains three feature matrices with samples in columns. The loader uses the first label vector in `truelabel`. | 10 | 5,000 | 45,000 |
| `XuZhou` | `X1`, `X2` and `X3` have one row per sample. Labels are in `Y`. | 14 | 4,924 | 63,953 |
| `Augsburg` | Each variable has the same name as its file stem. The loader keeps pixels with positive labels in `TestImage`. | 16 | 4,851 | 72,682 |
| `MUUFL` | The `hsi` structure contains `Data`, `Lidar.z` and `sceneLabels.labels`. The loader keeps pixels with positive labels. | 10 | 5,373 | 48,314 |

<details>
<summary>Verify the nine reference files with SHA-256</summary>

Run this command from the repository root on Linux. It checks the files you have and skips missing files. A matching hash confirms that a file is byte-for-byte identical to the reference copy. Re-saving a MATLAB file can change its hash even if the arrays are unchanged.

```bash
sha256sum --check --ignore-missing <<'SHA256'
e85e1861e28c25994eb0c779676179a1b492449715b06fbc69e761dcdfd1d5c1  data/WebKB.mat
8fd291471cb1c36946877b89d0ccb508511b6181f7a4c853539f9f74c7dbc9b8  data/BDGP.mat
d693a211fd03adc9ce3a0e64208a19a23fd69582739f13686b9edcee90265c82  data/cifar100.mat
75cda8218f1dcc9ece6285b1f9d35e04e193c3fb12be9bc1673a3cb974aa9a54  data/XuZhou/XuZhou.mat
87f9c9e0436007768ca7738c300b7c7812541e7043c69addd81c48c3bdc3c9fd  data/Augsburg/TestImage.mat
6146ccb08f676ee3fd38594184e06cad1f9c177b944442ccf8f86f33a1a9782d  data/Augsburg/data_HS_LR.mat
f23fddf516967aa4df5f71dbfbac56fad5b8631ccb615a93e4658aa44e922090  data/Augsburg/data_SAR_HR.mat
b4c59568e38ce472db43672f3f1aa41eab9d43d8c95faa0dc0623573b59d765b  data/Augsburg/data_DSM.mat
69420a72866dff4a858ae503e6e2981af46f406a4ad8f4dd642efa43feb59edc  data/MUUFL/muufl.mat
SHA256
```

</details>

## Evaluation

Choose the evaluation scope with `--evaluate_scope` or edit `evaluate_scope` under `# Default experiment` in [train.py](train.py). Command-line arguments override the file defaults for that run.

| Scope | Splits used for scoring | BDGP example |
| --- | --- | ---: |
| `onlyUnseenSamples` (default, Table 2) | All splits except split 0 | 2,000 samples |
| `allSamples` | All splits including split 0 | 2,500 samples |

```bash
python train.py --dataset BDGP --seed 10 --gpu 0 --evaluate_scope onlyUnseenSamples
python train.py --dataset BDGP --seed 10 --gpu 0 --evaluate_scope allSamples
```

Both modes train on split 0 only. The loader uses labels to stratify the splits and count classes. It applies preprocessing within each split. At inference, the model weights stay fixed, but the local hypergraphs and K-Means centers depend on the samples in that split.

[Evaluation](evaluation.py) uses the fused soft assignments to align cluster IDs without ground-truth labels. It then concatenates the aligned predictions and labels from the selected splits and computes ACC, NMI and ARI once. ACC uses a separate matching step against the ground truth.

## Reproduce the five-seed results

Run the following Bash loop from the repository root. Replace `BDGP` with any dataset name from the table above.

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
for seed in 10 11 12 13 14
do
    python train.py --dataset BDGP --seed "$seed" --gpu 0 --evaluate_scope onlyUnseenSamples
done
```

[config.py](config.py) fixes the partition seed at `250307` across runs. The run seed controls Python, NumPy, CUDA and K-Means. The PyTorch CPU seed stays at `11` for WebKB and `10` for the other datasets. All six datasets use `lambda_rec = 0.001` and `lambda_hgc = 0.03`.

Each run writes `config.json` and `summary.json` to a new directory under `results/`. Use **`overall_metrics`** in `summary.json` for the pooled scores. The `split_mean` field averages individual split scores and is only a diagnostic.

### Reference results on unseen samples

The table reports percentages as mean ± population standard deviation over five seeds. The reference statistics use unrounded scores. The saved JSON metrics have two decimal places of precision, so aggregating them can change the last reported digit.

| Dataset | ACC | NMI | ARI |
| --- | ---: | ---: | ---: |
| WebKB | 94.78 ± 1.05 | 69.08 ± 3.32 | 78.79 ± 3.82 |
| BDGP | 98.08 ± 0.74 | 93.59 ± 2.19 | 95.28 ± 1.79 |
| CIFAR100 | 99.97 ± 0.00 | 99.96 ± 0.00 | 99.94 ± 0.00 |
| XuZhou | 83.27 ± 0.21 | 76.77 ± 0.25 | 75.81 ± 0.05 |
| Augsburg | 64.10 ± 0.70 | 51.28 ± 1.12 | 46.94 ± 1.12 |
| MUUFL | 55.49 ± 1.50 | 52.82 ± 2.81 | 46.85 ± 2.67 |
