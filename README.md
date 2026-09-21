# MISA: Mutual Information-driven Separator with Spectral Alignment

This is the source code accompanying the paper [MISA: Mutual Information-driven Separator with Spectral Alignment]. <br>
And this project is mainly built upon facebook@DomainBed.

## Preparation

### Information
- python : 3.8.20
- CUDA : 12.4
- GPU : A100 80GB PCIe

### Dependencies
```python
pip install -r requirements.txt
```

### Datasets
```python
python -m domainbed.scripts.download --data_dir=/my/datasets/path
```

### How to Run
The `sweep launch` command evaluates MISA using DomainBed's leave-one-domain-out protocol. <br>
Each domain is treated as the target domain in turn, while the remaining domains are used as source domains for training. <br>
```python
python -m domainbed.scripts.sweep launch \
      --data_dir "$DATA_DIR" \
      --output_dir "$SWEEP_DIR" \
      --command_launcher local \
      --algorithms MISA \
      --datasets OfficeHome \
      --n_hparams 5 \
      --n_trials 3 \
      --skip_confirmation \
      2>&1 | tee "${SWEEP_OUTPUT_DIR}/sweep_log.log"
```
### Arguments
- `--data_dir`: Root directory containing the downloaded datasets. The directory structure should follow the DomainBed dataset format.

- `--output_dir`: Directory in which sweep results, trained model checkpoints, hyperparameter settings, and evaluation logs are saved.

- `--command_launcher`: Execution backend used to launch training jobs. Use `local` to run jobs sequentially on the current machine. Other DomainBed launchers may be used for cluster or multi-GPU environments.

- `--algorithms`: Domain generalization algorithm to evaluate. Set this argument to `MISA` to run the proposed method.

- `--datasets`: Benchmark dataset used for training and evaluation. Supported datasets include `PACS`, `VLCS`, `OfficeHome`, and `DomainNet`. Multiple datasets can be provided as space-separated values.

- `--n_hparams`: Number of hyperparameter configurations sampled for each algorithm and dataset combination. Setting this value to `5` evaluates five sampled configurations.

- `--n_trials`: Number of repeated trials performed with different random seeds. The reported mean accuracy and standard deviation are calculated across these trials.

- `--skip_confirmation`: Starts the sweep without requesting interactive confirmation before launching the experiments.


### Collect results
```python
python -m domainbed.scripts.collect_results \
    --input_dir ./sweep_output \
    --latex
```

## Main Results

Results are reported as `mean accuracy ± standard deviation`.  <br>
Improvement is calculated as `MISA Avg. − Best Baseline Avg.`. <br>

### ResNet-50 Backbone

| Dataset     | Best Baseline | Baseline Avg. (%) |    MISA Avg. (%) | Improvement |
| :---------- | :------------ | ----------------: | ---------------: | ----------: |
| OfficeHome | ANDMask       |      70.60 ± 0.03 | **71.52 ± 0.17** |   **+0.92** |
| VLCS        | SWAD          |  **78.93 ± 0.09** |     76.68 ± 0.19 |       -2.25 |
| PACS        | SWAD          |  **86.93 ± 0.64** |     86.04 ± 0.46 |       -0.89 |
| DomainNet   | RSC           |      46.81 ± 0.09 | **48.00 ± 0.08** |   **+1.19** |

### CLIP-Pretrained ViT-B/16 Backbone

| Dataset     | Baseline | Baseline Avg. (%) |    MISA Avg. (%) | Improvement |
| :---------- | :------- | ----------------: | ---------------: | ----------: |
| OfficeHome | DPLCLIP  |      81.66 ± 0.51 | **83.32 ± 0.13** |   **+1.66** |
| VLCS        | DPLCLIP  |      76.88 ± 0.35 | **81.15 ± 0.16** |   **+4.27** |
| PACS        | DPLCLIP  |      92.07 ± 2.57 | **96.08 ± 0.22** |   **+4.01** |
| DomainNet   | DPLCLIP  |      57.16 ± 0.57 | **57.62 ± 0.02** |   **+0.46** |


## Acknowledgement
This research was supported by the National Research Foundation of Korea(NRF) grant funded by the Korea government(MSIT) (NO. RS-2022-NR068754)
