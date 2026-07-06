# Semantic Plagiarism Detection Engine

A Python-based project for semantic duplicate and near-plagiarism detection using MinHash, Locality Sensitive Hashing (LSH), and SimHash.

---

## Project Overview

This project detects semantically similar text documents by combining multiple similarity detection techniques. It includes text preprocessing, MinHash signature generation, Locality Sensitive Hashing (LSH) for efficient candidate retrieval, and SimHash for semantic similarity comparison.

The project provides a command-line interface (CLI) with three main functionalities:

- Compare two text documents
- Find similar documents in a corpus
- Evaluate the algorithms on a labeled dataset

---

## Features

- Text preprocessing
- Word shingling
- Jaccard similarity
- MinHash implementation from scratch
- Locality Sensitive Hashing (LSH)
- SimHash implementation
- Command Line Interface (CLI)
- Evaluation on labeled datasets

---

## Project Structure

```
semantic-plagiarism-engine/
│
├── cli.py
├── preprocessing.py
├── minhash.py
├── lsh.py
├── simhash.py
├── evaluation.py
├── Dataset.py
├── pip line.py
├── questions.zip
│
├── outputs/
│   ├── candidates.csv
│   └── metrics.csv
```

---

## Requirements

- Python 3.10+
- pandas
- numpy

Install dependencies:

```bash
pip install pandas numpy
```

---

## Usage

### Compare two files

```bash
python cli.py compare file1.txt file2.txt
```

---

### Find similar documents in a corpus

```bash
python cli.py corpus Dataset.csv
```

---

### Evaluate on a labeled dataset

```bash
python cli.py pairs Dataset.csv
```

---

## Output Files

### candidates.csv

Contains the candidate document pairs detected using MinHash and LSH.

### metrics.csv

Contains evaluation metrics including:

- Accuracy
- Precision
- Recall
- F1-score

for both:

- MinHash + LSH
- SimHash

---

## Algorithms

The project implements:

- Text preprocessing
- Shingling
- Jaccard Similarity
- MinHash
- Locality Sensitive Hashing (LSH)
- SimHash

---

## Authors
Zahra Sadat Seyedi

Nastaran Afsari

Sana Sadeghi
