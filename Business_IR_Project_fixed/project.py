"""Command-line entry point of the Business IR project.

  python project.py                         build index + TF/IDF, save to output/
  python project.py --no-spark              same, without Spark
  python project.py --search "customer service"
  python project.py --ranked --search "customer service improves"
  python project.py --queries queries.txt   run every query in the file
"""
import argparse

import ir_core


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default=str(ir_core.DATA_DIR),
                    help="folder with the .txt documents (default: data/)")
    ap.add_argument("--no-spark", action="store_true", help="use plain Python instead of Spark")
    ap.add_argument("--search", help="run one query: a word, a phrase, 'A AND B' or 'A AND NOT B'")
    ap.add_argument("--ranked", action="store_true",
                    help="with --search: free-text ranked retrieval (every related document, by similarity)")
    ap.add_argument("--queries", nargs="?", const=str(ir_core.QUERIES_FILE),
                    help="text file with one query per line (default: queries.txt)")
    args = ap.parse_args()

    spark = sc = None
    if not args.no_spark:
        spark, sc = ir_core.start_spark()

    engine = ir_core.IREngine().build(args.folder, sc)
    mode = "Spark" if engine.used_spark else "plain Python"

    print(f"\nBuilt with: {mode}")
    print(f"Documents found ({len(engine.doc_ids)}): {', '.join(engine.doc_ids)}")
    print("\nPositional Index:")
    print(engine.index_text())
    print("Total Unique Terms:", len(engine.index))

    print("\n" + "=" * 50)
    print("TF / DF / IDF / TF-IDF / Length / Normalization")
    print("=" * 50)
    print("\n" + engine.tfidf_text())

    out_dir = engine.save_outputs()
    print("Outputs saved to:", out_dir)

    r = engine.compare_expected()
    if r:
        print("\n" + "=" * 50)
        print("Comparison with Expected Output")
        print("=" * 50)
        print("Terms in expected :", r["expected_terms"])
        print("Terms in output   :", r["output_terms"])
        if r["match"]:
            print("\nRESULT: MATCH - the output is identical to the expected output")
        else:
            print("\nRESULT: DIFFERENT from the reference file (normal if you edited the sample documents)")
            for label, key in (("Missing term ", "missing"), ("Extra term   ", "extra"),
                               ("Different    ", "different")):
                for t in r[key]:
                    print(f"  {label}: {t}")

    if args.search:
        res = engine.run_query("ranked" if args.ranked else "auto", args.search)
        print("\n" + "=" * 50)
        print("Search:", args.search, f"({res['kind']})")
        if res["found"]:
            by_doc = {m["doc"]: m for m in res["matches"]}
            for doc, _score in res["ranking"]:
                print(f"  {doc}: positions {by_doc[doc]['positions']}")
        else:
            print("  Not found")
        print("\n" + engine.similarity_text(res))

    if args.queries:
        queries = ir_core.load_queries(args.queries)
        print("\n" + "=" * 50)
        print("Query Results (Phrase / Boolean AND / Boolean AND NOT)")
        print("=" * 50)
        print(engine.queries_text(queries))
        print("Query results saved to:", engine.save_query_results(queries))

    if spark:
        spark.stop()
        print("\nSpark Stopped")


if __name__ == "__main__":
    main()
