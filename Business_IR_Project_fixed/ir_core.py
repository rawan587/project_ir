import math
import os
import re
import sys
from pathlib import Path




PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"                      # the 10 documents d1..d10
OUTPUT_DIR = PROJECT_DIR / "output"                  # every generated file goes here
EXPECTED_FILE = PROJECT_DIR / "expected" / "positional_index.txt"
QUERIES_FILE = PROJECT_DIR / "queries.txt"

EXCLUDED_NAMES = {
    "positional_index.txt",
    "positional_index_output.txt",
    "tf_df_idf_output.txt",
    "requirements.txt",
    "readme.txt",
    "queries.txt",
    "query_results_output.txt",
}




TOKEN_PATTERN = r"[^\W_]+"




def natural_key(text):
    """Natural sort: d2 comes before d10 (works for any file name)."""
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", text)]




def tokenize(text):
    return [m.group().lower()
            for m in re.finditer(TOKEN_PATTERN, text)]




def token_spans(text):
    """(start, end) character offsets of every token - used for highlighting in the GUI."""
    return [(m.start(), m.end())
            for m in re.finditer(TOKEN_PATTERN, text)]




def read_text_file(path):
    for enc in ("utf-8-sig", "cp1256", "latin-1"):
        try:
            return Path(path).read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return ""




def load_documents(folder):
    """Return [(doc_id, text), ...] for every .txt file in `folder` (doc_id = file name without .txt)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")


    paths = [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() == ".txt"
        and p.name.lower() not in EXCLUDED_NAMES
    ]
    paths.sort(key=lambda p: natural_key(p.stem))


    docs = [(p.stem, read_text_file(p)) for p in paths]


    if not docs:
        raise ValueError(f"No .txt documents found in: {folder}")


    return docs




# ----------------------------------------------------------------------
# Spark
# ----------------------------------------------------------------------
def start_spark():
    """Start a local Spark session. Returns (spark, sc) or (None, None) if Spark is unavailable."""
    try:
        if os.name == "nt" and not os.environ.get("SPARK_HOME") and Path("C:/spark").exists():
            os.environ["SPARK_HOME"] = "C:\\spark"


        os.environ["PYSPARK_PYTHON"] = sys.executable
        os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


        from pyspark.sql import SparkSession


        spark = (
            SparkSession.builder
            .appName("Business Positional Index")
            .master("local[*]")
            .getOrCreate()
        )


        spark.sparkContext.setLogLevel("ERROR")
        return spark, spark.sparkContext


    except Exception as exc:
        print("Spark is not available, using plain Python instead:", exc)
        return None, None




def build_positional_index(docs, sc=None):
    """
    Returns {term: {doc_id: [positions]}} (positions start at 1), terms sorted A-Z.
    Uses Spark RDDs when `sc` is given, otherwise plain Python (same result).
    """
    if sc is not None:


        def tokenize_doc(item):
            import re
            doc_id, text = item
            words = [
                m.group().lower()
                for m in re.finditer(r"[^\W_]+", text)
            ]
            return [
                (w, (doc_id, pos))
                for pos, w in enumerate(words, start=1)
            ]


        def collect_positions(values):
            result = {}
            for doc_id, pos in values:
                result.setdefault(doc_id, []).append(pos)


            return {
                d: sorted(p)
                for d, p in result.items()
            }


        rdd = (
            sc.parallelize(docs)
            .flatMap(tokenize_doc)
            .groupByKey()
            .mapValues(collect_positions)
            .sortByKey()
        )


        raw = rdd.collect()


    else:
        tmp = {}


        for doc_id, text in docs:
            for pos, w in enumerate(tokenize(text), start=1):
                tmp.setdefault(w, {}).setdefault(doc_id, []).append(pos)


        raw = sorted(tmp.items())


    index = {}


    for term, postings in raw:
        index[term] = {
            d: postings[d]
            for d in sorted(postings, key=natural_key)
        }


    return index




def compute_term_stats(index, sc=None):
    """Returns {term: (raw_tf_dict, df)} built from the positional index."""
    items = list(index.items())


    if sc is not None:


        def stat(item):
            term, postings = item
            return (
                term,
                ({d: len(p) for d, p in postings.items()}, len(postings))
            )


        return dict(sc.parallelize(items).map(stat).collect())


    return {
        t: (
            {d: len(p) for d, p in postings.items()},
            len(postings)
        )
        for t, postings in items
    }




def weighted_tf(tf):
    return 1 + math.log10(tf) if tf > 0 else 0.0




def idf(n_docs, df):
    return math.log10(n_docs / df) if df > 0 else 0.0




def format_positional_index(index):
    lines = []


    for term, postings in index.items():
        lines.append(f"{term}:")


        for doc_id, positions in postings.items():
            lines.append(f"  {doc_id}: {positions}")


    return "\n".join(lines) + "\n"




def _matrix(title, terms, doc_ids, cell):
    """Generic term x document table. cell(term, doc_id) -> already formatted string."""
    tw = max([len(t) for t in terms] + [4]) + 2
    cw = max([len(d) for d in doc_ids] + [8]) + 2

    lines = [
        title,
        "Term".ljust(tw) + "".join(d.rjust(cw) for d in doc_ids)
    ]

    for term in terms:
        lines.append(
            term.ljust(tw) + "".join(cell(term, d).rjust(cw) for d in doc_ids)
        )

    return "\n".join(lines)


def _fmt(v):
    return "0" if v == 0 else f"{v:.4f}"


def raw_tf_text(stats, doc_ids):
    return _matrix("Raw TF Matrix", list(stats), doc_ids,
                   lambda t, d: str(stats[t][0].get(d, 0)))


def weighted_tf_text(stats, doc_ids):
    return _matrix("Weighted TF Matrix (1 + log10(TF))", list(stats), doc_ids,
                   lambda t, d: _fmt(weighted_tf(stats[t][0].get(d, 0))))


# ----------------------------------------------------------------------
# TF-IDF, document length and normalization (used by tfidf.py too)
# ----------------------------------------------------------------------
def compute_tfidf(stats, doc_ids):
    """TF-IDF = weighted_tf * idf   ->  {term: {doc: value}}"""
    n = len(doc_ids)
    return {
        term: {d: weighted_tf(raw_tf.get(d, 0)) * idf(n, df) for d in doc_ids}
        for term, (raw_tf, df) in stats.items()
    }


def compute_lengths(tfidf, doc_ids):
    """length(d) = sqrt(sum of TF-IDF^2 over all terms)  ->  {doc: length}"""
    return {d: math.sqrt(sum(tfidf[t][d] ** 2 for t in tfidf)) for d in doc_ids}


def compute_normalization(tfidf, lengths, doc_ids):
    """normalized = TF-IDF / length(d)  ->  {term: {doc: value}}"""
    return {
        t: {d: (tfidf[t][d] / lengths[d] if lengths[d] > 0 else 0.0) for d in doc_ids}
        for t in tfidf
    }


def tfidf_matrix_text(tfidf, doc_ids):
    return _matrix("TF-IDF Matrix (weighted TF * IDF)", list(tfidf), doc_ids,
                   lambda t, d: _fmt(tfidf[t][d]))


def lengths_text(lengths, doc_ids):
    cw = max([len(d) for d in doc_ids] + [8]) + 2
    return "\n".join([
        "Document Length (sqrt of the sum of squared TF-IDF)",
        "".join(d.rjust(cw) for d in doc_ids),
        "".join(f"{lengths[d]:.4f}".rjust(cw) for d in doc_ids),
    ])


def normalized_text(normalized, doc_ids):
    return _matrix("Normalized TF-IDF Matrix (TF-IDF / length)", list(normalized), doc_ids,
                   lambda t, d: _fmt(normalized[t][d]))


def df_idf_text(stats, n_docs):
    tw = max([len(t) for t in stats] + [4]) + 2


    lines = [
        f"DF and IDF (IDF = log10(N / DF), N = {n_docs})",
        "Term".ljust(tw) + "DF".rjust(5) + "IDF".rjust(10)
    ]


    for term, (_raw, df) in stats.items():
        lines.append(
            term.ljust(tw)
            + str(df).rjust(5)
            + f"{idf(n_docs, df):.4f}".rjust(10)
        )


    return "\n".join(lines)




def parse_index_file(path):
    parsed, current = {}, None


    for raw_line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.rstrip()


        if not line.strip():
            continue


        if not raw_line.startswith((" ", "\t")) and line.endswith(":"):
            current = line[:-1].strip()
            parsed[current] = {}


        else:
            doc_id, positions_text = line.strip().split(":", 1)
            parsed[current][doc_id.strip()] = [
                int(p) for p in re.findall(r"\d+", positions_text)
            ]


    return parsed




def compare_with_expected(index, expected_path):
    expected = parse_index_file(expected_path)


    missing = sorted(set(expected) - set(index))
    extra = sorted(set(index) - set(expected))


    different = [
        t for t in sorted(set(index) & set(expected))
        if index[t] != expected[t]
    ]


    return {
        "expected_terms": len(expected),
        "output_terms": len(index),
        "missing": missing,
        "extra": extra,
        "different": different,
        "match": not (missing or extra or different)
    }




def load_queries(path):
    """Read the queries file: one query per line (blank lines are skipped)."""
    lines = read_text_file(path).splitlines()

    return [line.strip() for line in lines if line.strip()]




class IREngine:


    def __init__(self):
        self.folder = None
        self.docs = []
        self.doc_ids = []
        self.texts = {}
        self.index = {}
        self.stats = {}
        self.used_spark = False


    def build(self, folder, sc=None):
        self.folder = Path(folder)
        self.docs = load_documents(folder)
        self.doc_ids = [d for d, _ in self.docs]
        self.texts = dict(self.docs)
        self.index = build_positional_index(self.docs, sc)
        self.stats = compute_term_stats(self.index, sc)
        self.used_spark = sc is not None


        return self


    def index_text(self):
        return format_positional_index(self.index)


    def tfidf_data(self):
        """Returns (tfidf, lengths, normalized) - computed from the index statistics."""
        tfidf = compute_tfidf(self.stats, self.doc_ids)
        lengths = compute_lengths(tfidf, self.doc_ids)
        normalized = compute_normalization(tfidf, lengths, self.doc_ids)
        return tfidf, lengths, normalized

    def tf_df_idf_text(self):
        """Item 5: raw TF, weighted TF, DF and IDF."""
        return (
            raw_tf_text(self.stats, self.doc_ids) + "\n\n"
            + weighted_tf_text(self.stats, self.doc_ids) + "\n\n"
            + df_idf_text(self.stats, len(self.doc_ids)) + "\n"
        )

    def tfidf_norm_text(self):
        """Item 6: TF-IDF matrix, document vector lengths, normalized TF-IDF matrix."""
        tfidf, lengths, normalized = self._weights()
        return (
            tfidf_matrix_text(tfidf, self.doc_ids) + "\n\n"
            + lengths_text(lengths, self.doc_ids) + "\n\n"
            + normalized_text(normalized, self.doc_ids) + "\n"
        )

    def tfidf_text(self):
        return self.tf_df_idf_text() + "\n" + self.tfidf_norm_text()

    def compare_expected(self, expected_path=None):
        """
        Compare the index with the reference file of the SAMPLE dataset.
        Returns None when there is nothing meaningful to compare: no reference file, or the
        loaded documents are not the ones the reference describes (a different dataset).
        """
        path = Path(expected_path) if expected_path else EXPECTED_FILE
        if not path.exists():
            return None
        expected_docs = {d for postings in parse_index_file(path).values() for d in postings}
        if expected_docs != set(self.doc_ids):
            return None
        return compare_with_expected(self.index, path)

    def save_outputs(self, out_dir=None):
        out_dir = Path(out_dir) if out_dir else OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)


        (out_dir / "positional_index_output.txt").write_text(
            self.index_text(), encoding="utf-8"
        )


        (out_dir / "tf_df_idf_output.txt").write_text(
            self.tfidf_text(), encoding="utf-8"
        )


        return out_dir


    def search(self, query):
        """
        One word  -> documents that contain it (with positions)
        Phrase    -> documents where the words appear next to each other, in order
        """
        terms = tokenize(query)


        res = {
            "query": query,
            "terms": terms,
            "kind": None,
            "found": False,
            "matches": [],
            "missing_terms": [],
            "matching_docs": [],
            "term_docs": {},
            "rank_terms": terms
        }


        if not terms:
            return res


        res["missing_terms"] = [
            t for t in terms if t not in self.index
        ]


        res["term_docs"] = {
            t: list(self.index[t].keys())
            for t in terms if t in self.index
        }


        if len(terms) == 1:
            res["kind"] = "term"


            if terms[0] in self.index:
                for doc, pos in self.index[terms[0]].items():
                    res["matches"].append({
                        "doc": doc,
                        "positions": pos,
                        "count": len(pos)
                    })


        else:
            res["kind"] = "phrase"


            if not res["missing_terms"]:
                common = set(self.index[terms[0]])


                for t in terms[1:]:
                    common &= set(self.index[t])


                for doc in sorted(common, key=natural_key):
                    later = [
                        set(self.index[t][doc])
                        for t in terms[1:]
                    ]


                    starts = [
                        p for p in self.index[terms[0]][doc]
                        if all(
                            (p + i + 1) in later[i]
                            for i in range(len(later))
                        )
                    ]


                    if starts:
                        # a phrase match is reported at the position of its LAST word
                        # (the larger position); "starts" keeps the first word for highlighting
                        res["matches"].append({
                            "doc": doc,
                            "positions": [p + len(terms) - 1 for p in starts],
                            "starts": starts,
                            "count": len(starts)
                        })


        res["found"] = bool(res["matches"])
        res["matching_docs"] = [ m["doc"] for m in res["matches"]
        ]


        return res


    def highlight_spans(self, doc_id, positions, phrase_len=1):
        """Character spans in the original text to highlight.
        positions = 1-based number of the FIRST word of every match (use match["starts"] for a phrase)."""
        spans = token_spans(self.texts[doc_id])
        out = []


        for p in positions:
            for k in range(phrase_len):
                i = p - 1 + k


                if 0 <= i < len(spans):
                    out.append(spans[i])


        return out

    def _find(self, text):
        """
        Find a word or a phrase (uses search()).
        Returns (terms, {doc_id: [token positions to highlight]}).
        """
        terms = tokenize(text)
        found = {}

        for m in self.search(text)["matches"]:
            # a phrase starts at p and covers len(terms) tokens
            starts = m.get("starts", m["positions"])
            found[m["doc"]] = [p + k for p in starts
                               for k in range(len(terms))]

        return terms, found


    def _bool_result(self, kind, query, terms, matches, rank_terms=None):
        """Same result format as search(), so the GUI and Person 6 can use it."""
        return {
            "query": query,
            "terms": terms,
            "kind": kind,
            "found": bool(matches),
            "matches": matches,
            "missing_terms": [t for t in terms if t not in self.index],
            "matching_docs": [m["doc"] for m in matches],
            "term_docs": {t: list(self.index[t].keys())
                          for t in terms if t in self.index},
            "rank_terms": terms if rank_terms is None else rank_terms
        }


    def boolean_and(self, query1, query2):
        """Documents that contain BOTH operands (each one is a word or a phrase)."""
        terms1, found1 = self._find(query1)
        terms2, found2 = self._find(query2)

        matches = []

        for doc in self.doc_ids:
            if doc in found1 and doc in found2:
                positions = sorted(set(found1[doc] + found2[doc]))
                matches.append({
                    "doc": doc,
                    "positions": positions,
                    "count": len(positions)
                })

        return self._bool_result(
            "boolean_and",
            f"{query1.strip()} AND {query2.strip()}",
            terms1 + terms2,
            matches
        )


    def boolean_and_not(self, query1, query2):
        """Documents that contain the first operand but NOT the second one."""
        terms1, found1 = self._find(query1)
        terms2, found2 = self._find(query2)

        matches = []

        for doc in self.doc_ids:
            if doc in found1 and doc not in found2:
                positions = sorted(set(found1[doc]))
                matches.append({
                    "doc": doc,
                    "positions": positions,
                    "count": len(positions)
                })

        return self._bool_result(
            "boolean_and_not",
            f"{query1.strip()} AND NOT {query2.strip()}",
            terms1 + terms2,
            matches,
            rank_terms=terms1
        )


    def boolean_chain(self, operands, operators):
        """A AND B AND NOT C ... evaluated from left to right."""
        terms, found = self._find(operands[0])
        positive = list(terms)
        docs = {d: list(p) for d, p in found.items()}

        for op, operand in zip(operators, operands[1:]):
            t, f = self._find(operand)
            terms += t
            if op == "AND":
                positive += t
                docs = {d: sorted(set(p + f[d])) for d, p in docs.items() if d in f}
            else:
                docs = {d: p for d, p in docs.items() if d not in f}

        matches = [
            {"doc": d, "positions": sorted(set(docs[d])), "count": len(set(docs[d]))}
            for d in self.doc_ids if d in docs
        ]
        kind = "boolean_and_not" if "AND NOT" in operators else "boolean_and"
        text = " ".join(
            [operands[0].strip()]
            + [f"{op} {o.strip()}" for op, o in zip(operators, operands[1:])]
        )
        return self._bool_result(kind, text, terms, matches, rank_terms=positive)

    def process_query(self, query):
        """
        Detect the query type and run it:
          customer service           -> phrase (or one word)
          sales AND growth           -> Boolean AND
          customer AND NOT service   -> Boolean AND NOT
          a AND b AND NOT c          -> chained, left to right
        AND / AND NOT must be written in capital letters, because the word
        "and" can be a normal word inside a phrase (research and business).
        """
        query = query.strip()

        parts = re.split(r"\s+(AND NOT|AND)\s+", query)
        operands, operators = parts[0::2], parts[1::2]

        if not operators or not all(o.strip() for o in operands):
            return self.search(query)

        if len(operators) == 1:
            if operators[0] == "AND":
                return self.boolean_and(operands[0], operands[1])
            return self.boolean_and_not(operands[0], operands[1])

        return self.boolean_chain(operands, operators)


    # ------------------------------------------------------------------
    # Similarity and ranking (cosine similarity on normalized TF-IDF)
    # ------------------------------------------------------------------
    def _weights(self):
        """TF-IDF / lengths / normalized doc vectors, computed once per index."""
        if getattr(self, "_w", None) is None:
            self._w = self.tfidf_data()
        return self._w

    def query_vector(self, terms):
        """
        Query vector with the same weighting as the documents:
          tf-raw = count of the word in the query, w-tf = 1 + log10(tf-raw),
          idf    = log10(N / DF), tf-idf = w-tf * idf, normalized = tf-idf / query length.
        Words that are not in the index are ignored (their DF is 0).
        Returns (rows, query_length) - rows is a list of dicts, one per distinct query term.
        """
        n = len(self.doc_ids)
        rows = []
        for t in dict.fromkeys(terms):                 # distinct, keeps order
            if t not in self.index:
                continue
            tf = terms.count(t)
            df = self.stats[t][1]
            w = weighted_tf(tf)
            i = idf(n, df)
            rows.append({"term": t, "tf": tf, "df": df, "w_tf": w, "idf": i, "tfidf": w * i})
        length = math.sqrt(sum(r["tfidf"] ** 2 for r in rows))
        for r in rows:
            r["norm"] = r["tfidf"] / length if length > 0 else 0.0
        return rows, length

    def rank(self, terms, only_docs=None):
        """
        cosine(query, doc) = sum over query terms of  norm_query[t] * norm_doc[t][d].
        Returns [(doc_id, score)] from the highest to the lowest score.
        only_docs: restrict the ranking to these documents (e.g. the Boolean/phrase matches);
        None ranks every document that shares at least one term with the query.
        """
        rows, _ = self.query_vector(terms)
        _tfidf, _len, normalized = self._weights()
        docs = self.doc_ids if only_docs is None else only_docs
        scores = [(d, sum(r["norm"] * normalized[r["term"]][d] for r in rows)) for d in docs]
        if only_docs is None:
            scores = [x for x in scores if x[1] > 0]
        scores.sort(key=lambda x: (-x[1], natural_key(x[0])))
        return scores

    def run_query(self, mode, query1, query2=""):
        """
        One entry point for the GUI mode selector and the command line.
          mode: auto | word | phrase | and | and_not | ranked
          auto    -> detect from the text (word / phrase / A AND B / A AND NOT B)
          word    -> query1 must be a single word
          phrase  -> query1 is a phrase (words next to each other, in order)
          and     -> documents that contain query1 AND query2
          and_not -> documents that contain query1 but NOT query2
          ranked  -> free text: every document that shares a word with it, by similarity
        The result has the same format as search(), plus "ranking" = [(doc, score)].
        """
        mode = (mode or "auto").lower()
        if mode == "and":
            res = self.boolean_and(query1, query2)
        elif mode == "and_not":
            res = self.boolean_and_not(query1, query2)
        elif mode == "ranked":
            res = self.search(query1)
            res["kind"] = "ranked"
            scored = self.rank(res["terms"])
            res["matches"] = [
                {"doc": d, "positions": sorted({p for t in res["terms"] if t in self.index
                                                for p in self.index[t].get(d, [])}),
                 "count": sum(len(self.index[t].get(d, [])) for t in res["terms"] if t in self.index)}
                for d, _ in scored
            ]
            res["found"] = bool(res["matches"])
            res["matching_docs"] = [d for d, _ in scored]
            res["ranking"] = scored
            return res
        elif mode in ("word", "phrase"):
            res = self.search(query1)
            if mode == "word" and len(res["terms"]) > 1:
                res.update(error="Word mode needs one word only - use Phrase mode for several words.",
                           found=False, matches=[], matching_docs=[])
        else:
            res = self.process_query(query1)

        res["ranking"] = self.rank(res["rank_terms"], res["matching_docs"]) if res["found"] else []
        return res

    def similarity_text(self, res):
        """Readable calculation tables for one query: query vector + ranking."""
        rows, length = self.query_vector(res["rank_terms"])
        lines = [f'Query: {res["query"]}   (type: {res["kind"]})', ""]
        if not rows:
            return "\n".join(lines + ["No query word exists in the index - nothing to rank.", ""])
        lines.append("Query vector (same formulas as the documents)")
        lines.append("Term".ljust(16) + "TF".rjust(4) + "DF".rjust(4) + "w-TF".rjust(9)
                     + "IDF".rjust(9) + "TF-IDF".rjust(9) + "Norm".rjust(9))
        for r in rows:
            lines.append(r["term"].ljust(16) + str(r["tf"]).rjust(4) + str(r["df"]).rjust(4)
                         + f'{r["w_tf"]:.4f}'.rjust(9) + f'{r["idf"]:.4f}'.rjust(9)
                         + f'{r["tfidf"]:.4f}'.rjust(9) + f'{r["norm"]:.4f}'.rjust(9))
        lines += [f"Query length = sqrt(sum of TF-IDF^2) = {length:.4f}", "",
                  "Cosine similarity = sum( normalized query weight * normalized document weight )",
                  "", "Ranking of the matching documents (highest similarity first)",
                  "Rank".rjust(4) + "  " + "Document".ljust(12) + "Similarity".rjust(11)]
        if not res["ranking"]:
            lines.append("  (no matching documents)")
        for i, (d, sc) in enumerate(res["ranking"], 1):
            lines.append(str(i).rjust(4) + "  " + d.ljust(12) + f"{sc:.4f}".rjust(11))
        return "\n".join(lines) + "\n"

    def queries_text(self, queries):
        """For every query: its type, the matching documents and their similarity ranking."""
        lines = []

        for q in queries:
            res = self.run_query("auto", q)
            docs = ", ".join(res["matching_docs"]) or "(none)"

            lines.append(f"Query: {q}")
            lines.append(f"Type: {res['kind']}")
            lines.append(f"Matching documents: {docs}")
            if res["ranking"]:
                lines.append("Ranking: " + " > ".join(f"{d} ({sc:.4f})" for d, sc in res["ranking"]))
            lines.append("")

        return "\n".join(lines)

    def save_query_results(self, queries, out_dir=None):
        out_dir = Path(out_dir) if out_dir else OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        (out_dir / "query_results_output.txt").write_text(
            self.queries_text(queries), encoding="utf-8"
        )

        return out_dir