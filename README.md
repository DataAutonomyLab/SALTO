# Shape-Agnostic Table Overlap Discovery: A Maximum Common Subhypergraph Approach

Accepted at SIGMOD 2026. Technical report: [arXiv](https://arxiv.org/abs/2603.14419)

## Requirements

* python==3.8.0
* pandas==2.0.3
* numpy==1.24.4
* timeout-decorator==0.5.0
* tqdm==4.67.1
* langchain-core==0.3.63
* langchain-openai==0.3.19

## Datasets

* The two datasets *WikiTables* and *GitTables* provided by Armadillo are available [here](https://github.com/HPI-Information-Systems/Armadillo?tab=readme-ov-file#datasets).
* The raw *Stock* dataset is available [here](https://lunadong.com/fusiondatasets). For data preparation and setup, please refer to Sloth [here](https://github.com/lucazecchini/sloth/tree/main).

## File Overview

1. `hypersplit.py`: The core implementation of the HyperSplit algorithm.
2. `cr_jaccard.py`: A baseline method using greedy Jaccard similarity.
3. `llm.py`: A baseline method using an LLM.
4. `scalability.py`: A script to run scalability experiments (varying table size and overlap ratio).

## Usage

### 1. HyperSplit (Core Algorithm)  

This finds the maximum common subhypergraph to identify the largest shape-agnostic overlap.

```bash
python hypersplit.py --x <str> --y <str> [--s <str>] [--xh <int>] [--yh <int>] [--d <float>] [--n <int>]
```

* `--x <str>`: Required. CSV filename for table X.
* `--y <str>`: Required. CSV filename for table Y.
* `--s <str>`: Optional. Solver to use. `r` for recursive (default), `i` for iterative.
* `--xh <int>`: Optional. Number of header rows to skip in table X (default: `0`).
* `--yh <int>`: Optional. Number of header rows to skip in table Y (default: `0`).
* `--d <float>`: Optional. Delta value for tolerance-based pruning (default: `None`).
* `--n <int>`: Optional. Number of search tree levels to apply tolerance-based pruning (default: `None`).

### 2. CR-Jaccard (Baseline)

This finds the largest shape-agnostic overlap using a greedy column and row matching method based on Jaccard similarity.

```bash
python cr_jaccard.py --x <str> --y <str> [--xh <int>] [--yh <int>]
```

### 3. LLM (Baseline)

This uses a Large Language Model to find the permutations for largest shape-agnostic overlap.  
**Note:** *You must set your OpenAI API key as an environment variable before running:*  

```bash
export OPENAI_API_KEY='your_key_here'
```

**Usage:**

```bash
python llm.py --x <str> --y <str> [--xh <int>] [--yh <int>]
```

### 4. Scalability Experiments

```bash
python scalability.py --exp <str> 
```

* `--exp <str>`: Required. `overlap` (vary overlap ratio) or `size` (vary table size).
