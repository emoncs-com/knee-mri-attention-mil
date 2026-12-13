# Knee MRI: Attention-Guided Multi-Slice Aggregation

Explainable detection of abnormalities, ACL tears and meniscal tears in knee MRI. A 2-D CNN encodes each slice, and a task-wise gated attention layer pools the slices of all three planes into one prediction per task. The attention weights are checked against radiologist bounding boxes from fastMRI+, and a small number of slice labels is used to guide the attention toward the lesion slice.

All experiments were run as Kaggle notebooks on a single GPU.

## Repository structure

```
notebooks/         Kaggle notebooks, numbered in run order
src/               model, training, localisation, CAM and statistics code
generators/        scripts that build the notebooks from src/
figures_scripts/   plotting scripts for summary figures
results/           final result tables (CSV)
```

## Datasets

The datasets are not included. Add them to the Kaggle notebooks as inputs.

| Dataset | Use | Source |
|---|---|---|
| MRNet v1.0 | training and held-out test (official validation, 120 exams) | [Stanford](https://stanfordmlgroup.github.io/competitions/mrnet/), [Kaggle](https://www.kaggle.com/datasets/cjinny/mrnet-v1) |
| fastMRI knee | localisation and external test | [NYU](https://fastmri.med.nyu.edu/), Kaggle [val](https://www.kaggle.com/datasets/arafatshovon/fastmri-knee-val) / [train](https://www.kaggle.com/datasets/arafatshovon/fastmri-train-knee-2) |
| fastMRI+ annotations | radiologist slice boxes | [GitHub](https://github.com/microsoft/fastmri-plus), [Kaggle](https://www.kaggle.com/datasets/bharath111l/fastmri-plus-official-knee-annotations) |
| KneeMRI (Štajduhar et al., 2017) | external ACL test | [Kaggle](https://www.kaggle.com/datasets/sohaibanwaar1203/kneemridataset) |

## Running

Each notebook takes the saved output of the earlier ones as input.

1. `01` builds the frozen slice-feature cache.
2. `02` trains the aggregation models on frozen features (`01_plus_02` runs both in one session).
3. `03` slice localisation, attention guidance, faithfulness and triage on fastMRI+.
4. `05` end-to-end fine-tuning (ResNet-18), then `04` Grad-CAM, external tests and efficiency.
5. `06`, `08`, `09`, `10`: ConvNeXt backbone, improved CAMs, transfer and box localiser, meniscus-focused training.
6. `11`, `12`: baseline comparisons for guidance and guidance on the end-to-end model.
7. `07` loads every saved output and rebuilds all tables and figures without training.

Long training runs (`05`, `06`, `10`, `12`) are best started with *Save & Run All* so they continue in the background.

Requirements: `torch`, `torchvision`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `h5py`, `matplotlib` (all in the default Kaggle image).

## Results

MRNet held-out test, AUC (3-seed ensemble with TTA):

| Model | Abnormal | ACL | Meniscus |
|---|---|---|---|
| Task-wise gated attention (ResNet-18 + ConvNeXt-T) | 0.930 | 0.966 | 0.826 |
| Shared gated attention (ConvNeXt-T) | 0.945 | 0.968 | 0.850 |
| Mean pooling (ResNet-18) | 0.939 | 0.948 | 0.816 |

Differences in exam-level AUC are not significant (DeLong test, Holm correction).

Slice localisation on fastMRI+ (top-ranked slice contains the lesion):

| Attention | Meniscus | ACL |
|---|---|---|
| Unguided | 0.24 | 0.64 |
| Guided, slice labels on 25% of exams | 0.75 | 0.93 |

With guided attention the meniscal lesion slice is among the first three slices read in 90% of positive exams, compared with 41% unguided.
