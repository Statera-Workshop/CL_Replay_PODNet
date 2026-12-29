# CL_Replay_PODNet

**PAI-SG Phase 11 `PODNet` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| PODNet | no function code (learning algorithm); trained model: `perception.observed_attribute` | supervised (continual) | from_scratch, S budget | pass | 0.839 | 5 / 5 |

## Method

Pooled spatial distillation, multi-proxy cosine classifier, exemplars (720). Reference with the same seed, network and epochs: plain sequential fine-tuning; minimum = reference + 0.01.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Douillard et al., PODNet: Pooled outputs distillation for small-tasks incremental learning, ECCV 2020

## Results

Data: FashionLetters36 object crops (36 classes, 14,400 train / 3,600 test), 6 tasks of 6 classes, class order = seed permutation.

Value: final average accuracy over the 6 tasks, all 36 classes compete (class-incremental).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cl_podnet` | 0.839 | 0.164 | 0.174 | 1.500 -> 0.432 | pass |
| 778 | `cl_podnet_s778` | 0.837 | 0.164 | 0.174 | 1.406 -> 0.420 | pass |
| 779 | `cl_podnet_s779` | 0.837 | 0.170 | 0.180 | 1.325 -> 0.389 | pass |
| 780 | `cl_podnet_s780` | 0.845 | 0.157 | 0.167 | 1.424 -> 0.403 | pass |
| 781 | `cl_podnet_s781` | 0.823 | 0.157 | 0.168 | 1.405 -> 0.391 | pass |

All 5 finished seeds: mean 0.836, range 0.823 - 0.845 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| til | [0.99, 0.9799, 0.9497, 0.9805, 0.9783, 0.9837] |
| cil | [0.7191, 0.7906, 0.8003, 0.8847, 0.8763, 0.9659] |
| forgetting | 0.121 |
| ref_forgetting | 0.9746 |
| scenario | CIL |
| ref_sequential | 0.164 |
| epochs | 15 |
| train_min | 0.7 |
| peak_vram_gb | 0.73 |

</details>

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs. For the task sequence the loss curve is averaged over the 6 tasks position by position, because every new task starts with a high loss.

## Weights

No weights are released: the run did not store a checkpoint.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_cl.py --model podnet --name cl_podnet
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
