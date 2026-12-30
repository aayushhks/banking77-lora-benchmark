"""Local lexical benchmark without any hosted inference."""

import argparse
from pathlib import Path
from time import perf_counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

from .data import load
from .metrics import record


def main() -> None:
    """Fit exclusively on training queries and score the requested split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    ds = load()
    rows = getattr(ds, args.split)
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2
                ),
            ),
        ]
    )
    model = make_pipeline(features, LinearSVC(C=2.0, random_state=42))
    start = perf_counter()
    model.fit([r.text for r in ds.train], [r.label for r in ds.train])
    elapsed = perf_counter() - start
    predictions = model.predict([r.text for r in rows]).tolist()
    record(
        Path("runs") / args.split / "svm",
        rows,
        predictions,
        ds.labels,
        model="TF-IDF + LinearSVC",
        split=args.split,
        train_rows=len(ds.train),
        train_seconds=elapsed,
    )


if __name__ == "__main__":
    main()
