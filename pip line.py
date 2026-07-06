import pandas as pd
from preprocessing import Preprocessor
from minhash import MinHash
from lsh import MinHashLSH
from simhash import SimHashProcessor
from evalution import evaluate_candidates, save_metrics


def load_quora_dataset(data_path: str):
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} pairs | Dups: {df['is_duplicate'].sum()} | Non: {len(df) - df['is_duplicate'].sum()}")
    return df


def run_pipeline(data_path: str, sample_size: int = 500, shingle_size: int = 3):

    # 1. Load data
    print("\n[1] Loading dataset...")
    df_full = load_quora_dataset(data_path)
    df = df_full.sample(n=min(sample_size, len(df_full)), random_state=42).reset_index(drop=True)
    print(f"Sample: {len(df)} pairs")

    # 2. Preprocess
    print("\n[2] Preprocessing...")
    prep = Preprocessor(n_gram_size=shingle_size)
    shingles_dict, tokenized_docs, ground_truth = {}, [], []

    for idx, row in df.iterrows():
        for qid, qtext in [('q1', row['question1']), ('q2', row['question2'])]:
            doc_id = f"doc_{idx}_{qid}"
            shingles_dict[doc_id] = prep.process_document(qtext)
            tokenized_docs.append(prep.tokenize_and_remove_stopwords(prep.clean_text(qtext)))
        ground_truth.append((f"doc_{idx}_q1", f"doc_{idx}_q2", row['is_duplicate']))

    print(f"Docs: {len(shingles_dict)}, Pairs: {len(ground_truth)}")

    # 3. MinHash
    print("\n[3] MinHash...")
    signatures = MinHash(num_perm=128).fit_transform(shingles_dict)

    # 4. LSH
    print("\n[4] LSH...")
    lsh = MinHashLSH(num_bands=16, rows_per_band=8)
    lsh.fit(signatures)
    candidates = lsh.get_candidate_pairs()
    print(f"Candidates: {len(candidates)}, Reduction: {lsh.get_reduction_ratio(len(signatures)):.4f}")

    # 5. SimHash
    print("\n[5] SimHash...")
    simhash = SimHashProcessor()
    simhash.fit_idf(tokenized_docs)
    sig = [simhash.generate_simhash(tokens) for tokens in tokenized_docs]
    print(f"sig: {len(sig)}")

    # 6. Evaluate
    print("\n[6] Evaluating...")
    truth_set = {(d1, d2) for d1, d2, label in ground_truth if label == 1}
    results = evaluate_candidates(truth_set, candidates)

    print(f"\nResults: Precision={results['precision']:.4f}, Recall={results['recall']:.4f}, F1={results['f1']:.4f}")
    print(f"TP={results['tp']}, FP={results['fp']}, FN={results['fn']}")


    return {'candidates': candidates, 'sig': sig, 'metrics': results, 'ground_truth': truth_set}


if __name__ == "__main__":
    run_pipeline("questions.csv", sample_size=500, shingle_size=3)