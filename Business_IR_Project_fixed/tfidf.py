"""TF-IDF part of the project (Person: TF-IDF).

  TF-IDF        = weighted_tf * idf
  length(d)     = sqrt(sum of TF-IDF^2 of all terms in document d)
  normalization = TF-IDF / length(d)

The formulas live in ir_core.py so the CLI (project.py) and the GUI use exactly the
same code. This file keeps the original function names and can also be run alone:

  python tfidf.py
"""
import ir_core


def compute_TF_IDF(Stats, Doc_ids):
    return ir_core.compute_tfidf(Stats, Doc_ids)


def compute_Lengths(TF_IDF, Doc_ids):
    return ir_core.compute_lengths(TF_IDF, Doc_ids)


def compute_Normalization(TF_IDF, Length, Doc_ids):
    return ir_core.compute_normalization(TF_IDF, Length, Doc_ids)


def main():
    engine = ir_core.IREngine().build(ir_core.DATA_DIR)
    TF_IDF = compute_TF_IDF(engine.stats, engine.doc_ids)
    lengths = compute_Lengths(TF_IDF, engine.doc_ids)
    normalized = compute_Normalization(TF_IDF, lengths, engine.doc_ids)

    print("customer d1:", round(TF_IDF["customer"]["d1"], 4))
    print("service  d1:", round(TF_IDF["service"]["d1"], 4))
    print("lengths:", {d: round(l, 4) for d, l in lengths.items()})
    print("normalized customer d1:", round(normalized["customer"]["d1"], 4))


if __name__ == "__main__":
    main()
