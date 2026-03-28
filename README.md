# DA-LFCNN

PyTorch training script and example TXT-format MEG data for binary classification with stratified 5-fold cross-validation.

## Repository Contents

- `DA-LFCNN.py`: main training and evaluation script
- `subject1_data.txt`, `subject4_data.txt`, `subject4(2)_data.txt`: raw data files 
- `subject1_label.txt`, `subject4_label.txt`, `subject4(2)_label.txt`: matching binary labels. 0 represents the left hand and 1 represents the right hand.
- `participant_info.xlsx`: participant information

## Data Format

- Each `*_data.txt` file is a 2D array with shape `(N * 4608, 8)`
- Each block of `4608` rows corresponds to one trial
- Each `*_label.txt` file contains one `0/1` label per trial
- The script reshapes each data file to `(N, 4608, 8)` before preprocessing

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Quick Start

Run a single model mode:

```bash
python DA-LFCNN.py --mode gate --data-txt subject1_data.txt --labels-txt subject1_label.txt
```

Run all supported modes on another subject pair and save results with a custom prefix:

```bash
python DA-LFCNN.py --data-txt subject4_data.txt --labels-txt subject4_label.txt --results-txt results.txt
```

When `--results-txt` is provided, the script appends the model mode automatically, for example `results_gate.txt`.

## Git LFS

This repository stores the large `*_data.txt` files with Git LFS. After cloning:

```bash
git lfs install
git lfs pull
```

## Data Availability Statement

MEG data acquisition requires dedicated equipment, controlled experimental conditions, and explicit participant consent for data collection and sharing. Because not all participants agreed to public release of their data, this repository includes only a small subset of data from participants who explicitly consented to public disclosure.
