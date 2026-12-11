The reported experiments were run in the `HDAMVC` Conda environment with:

- Python 3.9.25
- PyTorch 1.9.0+cu102
- CUDA 10.2 and cuDNN 7.6.5
- NumPy 1.19.5
- SciPy 1.8.0
- scikit-learn 1.0.2


The default experiment is `Web` with seed `10` on GPU `0`. These values are
declared together near the top of `train.py`:

```python
DATASET = "Web"
SEED = 10
GPU = 0
```

They can be edited directly or overridden without changing the file:

```bash
python train.py --dataset BDGP --seed 11 --gpu 0
```

Supported datasets are `Web`, `BDGP`, `CIFAR100`, `XuZhou`, `Augsburg`, and
`MUUFL`. Each run prints the split results and overall ACC, NMI, and ARI, then
writes `config.json` and `summary.json` under `results/`.