import argparse
import json
import csv
from pathlib import Path

from preprocessing import Preprocessor
from minhash import MinHash
from lsh import MinHashLSH
from simhash import SimHashProcessor, hamming_distance
from evaluation import calculate_metrics


def load_text_file(file_path: str) -> str:
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def load_corpus(data_path: str):
    documents = {}
    path = Path(data_path)

    if not path.exists():
        raise FileNotFoundError(f"Directory not found: {data_path}")

    for file_path in path.iterdir():
        if file_path.is_file() and file_path.suffix == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                documents[file_path.stem] = f.read()

    return documents


def load_pairs_dataset(csv_path: str, text_col_a: str, text_col_b: str,
                       label_col: str, limit: int = None):
    import pandas as pd

    df = pd.read_csv(csv_path)

    if limit:
        df = df.head(limit)

    pairs = []
    for _, row in df.iterrows():
        pairs.append({
            'text_a': str(row[text_col_a]),
            'text_b': str(row[text_col_b]),
            'label': int(row[label_col])
        })

    return pairs


def save_json(data, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def save_csv(rows, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("")
        return

    fieldnames = list(rows[0].keys())

    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compare_files(args):
    prep = Preprocessor(n_gram_size=args.shingle_size)
    minhash = MinHash(num_perm=args.num_hashes)
    simhash = SimHashProcessor()

    text_a = load_text_file(args.file_a)
    text_b = load_text_file(args.file_b)

    shingles_a = prep.process_document(text_a)
    shingles_b = prep.process_document(text_b)

    tokens_a = prep.tokenize_and_remove_stopwords(prep.clean_text(text_a))
    tokens_b = prep.tokenize_and_remove_stopwords(prep.clean_text(text_b))

    sig_a = minhash._compute_signature(shingles_a)
    sig_b = minhash._compute_signature(shingles_b)
    minhash_similarity = minhash.similarity(sig_a, sig_b)

    simhash.fit_idf([tokens_a, tokens_b])
    simhash_a = simhash.generate_simhash(tokens_a)
    simhash_b = simhash.generate_simhash(tokens_b)
    simhash_distance = hamming_distance(simhash_a, simhash_b)

    result = {
        "file_a": args.file_a,
        "file_b": args.file_b,
        "minhash_similarity": minhash_similarity,
        "simhash_hamming_distance": simhash_distance,
        "is_similar_minhash": minhash_similarity >= args.threshold,
        "is_similar_simhash": simhash_distance <= args.max_hamming_distance,
    }

    save_json(result, args.output)


def run_corpus(args):
    prep = Preprocessor(n_gram_size=args.shingle_size)
    minhash = MinHash(num_perm=args.num_hashes)

    documents = load_corpus(args.data)

    shingles_dict = {}
    for doc_id, text in documents.items():
        shingles_dict[doc_id] = prep.process_document(text)

    signatures = minhash.fit_transform(shingles_dict)

    rows_per_band = args.num_hashes // args.num_bands
    lsh = MinHashLSH(num_bands=args.num_bands, rows_per_band=rows_per_band)
    lsh.fit(signatures)
    candidate_pairs = lsh.get_candidate_pairs()

    rows = []
    for doc_a, doc_b in candidate_pairs:
        sim = minhash.similarity(signatures[doc_a], signatures[doc_b])
        if sim >= args.threshold:
            rows.append({
                "doc_a": doc_a,
                "doc_b": doc_b,
                "minhash_similarity": sim,
            })

    save_csv(rows, args.output)


def run_pairs(args):
    prep = Preprocessor(n_gram_size=args.shingle_size)
    minhash = MinHash(num_perm=args.num_hashes)
    simhash = SimHashProcessor()

    pairs = load_pairs_dataset(
        csv_path=args.pairs,
        text_col_a=args.text_col_a,
        text_col_b=args.text_col_b,
        label_col=args.label_col,
        limit=args.limit,
    )

    all_tokens = []
    processed_pairs = []

    for item in pairs:
        tokens_a = prep.tokenize_and_remove_stopwords(prep.clean_text(item['text_a']))
        tokens_b = prep.tokenize_and_remove_stopwords(prep.clean_text(item['text_b']))
        all_tokens.append(tokens_a)
        all_tokens.append(tokens_b)
        processed_pairs.append((tokens_a, tokens_b, item['label']))

    simhash.fit_idf(all_tokens)

    y_true = []
    y_pred_minhash = []
    y_pred_simhash = []

    for tokens_a, tokens_b, label in processed_pairs:
        shingles_a = prep.create_shingles(tokens_a)
        shingles_b = prep.create_shingles(tokens_b)

        sig_a = minhash._compute_signature(shingles_a)
        sig_b = minhash._compute_signature(shingles_b)
        minhash_sim = minhash.similarity(sig_a, sig_b)
        pred_minhash = 1 if minhash_sim >= args.threshold else 0

        simhash_a = simhash.generate_simhash(tokens_a)
        simhash_b = simhash.generate_simhash(tokens_b)
        simhash_dist = hamming_distance(simhash_a, simhash_b)
        pred_simhash = 1 if simhash_dist <= args.max_hamming_distance else 0

        y_true.append(label)
        y_pred_minhash.append(pred_minhash)
        y_pred_simhash.append(pred_simhash)

    minhash_metrics = calculate_metrics(y_true, y_pred_minhash)
    simhash_metrics = calculate_metrics(y_true, y_pred_simhash)

    rows = [
        {"method": "MinHash+LSH", **minhash_metrics},
        {"method": "SimHash", **simhash_metrics},
    ]

    save_csv(rows, args.output)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Semantic Duplicate and Near-Plagiarism Detection Engine"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    compare_parser = subparsers.add_parser("compare", help="Compare two text files")
    compare_parser.add_argument("--file-a", required=True)
    compare_parser.add_argument("--file-b", required=True)
    compare_parser.add_argument("--output", required=True)
    compare_parser.add_argument("--threshold", type=float, default=0.25)
    compare_parser.add_argument("--shingle-size", type=int, default=3)
    compare_parser.add_argument("--num-hashes", type=int, default=128)
    compare_parser.add_argument("--max-hamming-distance", type=int, default=10)
    compare_parser.set_defaults(func=compare_files)

    corpus_parser = subparsers.add_parser("corpus", help="Find similar documents in a folder")
    corpus_parser.add_argument("--data", required=True)
    corpus_parser.add_argument("--threshold", type=float, default=0.25)
    corpus_parser.add_argument("--shingle-size", type=int, default=3)
    corpus_parser.add_argument("--num-hashes", type=int, default=128)
    corpus_parser.add_argument("--num-bands", type=int, default=16)
    corpus_parser.add_argument("--output", required=True)
    corpus_parser.set_defaults(func=run_corpus)

    pairs_parser = subparsers.add_parser("pairs", help="Evaluate on a labeled pair dataset")
    pairs_parser.add_argument("--pairs", required=True)
    pairs_parser.add_argument("--text-col-a", required=True)
    pairs_parser.add_argument("--text-col-b", required=True)
    pairs_parser.add_argument("--label-col", required=True)
    pairs_parser.add_argument("--limit", type=int, default=None)
    pairs_parser.add_argument("--output", required=True)
    pairs_parser.add_argument("--threshold", type=float, default=0.25)
    pairs_parser.add_argument("--shingle-size", type=int, default=3)
    pairs_parser.add_argument("--num-hashes", type=int, default=128)
    pairs_parser.add_argument("--max-hamming-distance", type=int, default=10)
    pairs_parser.set_defaults(func=run_pairs)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
