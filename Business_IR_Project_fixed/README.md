# Business IR Project

An information-retrieval system for a small collection of business documents, built with **Python and PySpark**.

It builds a **positional index**, computes **TF / DF / IDF / TF-IDF**, and answers **term, phrase and Boolean (AND / AND NOT) queries**, ranking the results by **cosine similarity**. It can be used from the command line or from a graphical interface.

## Features

- Reads any folder of `.txt` documents (any number of files, any file names)
- Builds the positional index with **PySpark** (automatic fallback to plain Python if Spark is not available)
- Calculates raw TF, weighted TF, DF, IDF, TF-IDF, document vector lengths and normalized TF-IDF
- Query types: single word, phrase, `A AND B`, `A AND NOT B`, chained operators, and free-text ranked search
- Query-document cosine similarity with ranking from highest to lowest
- Tkinter GUI with a search-mode selector, ranking table and match highlighting
- Results are saved automatically in `output/`

## Project structure

```
Business_IR_Project/
├── data/                        Input documents (d1.txt ... d10.txt)
├── expected/
│   └── positional_index.txt     Reference index of the sample data
├── output/                      Generated automatically (do not edit)
│   ├── positional_index_output.txt
│   ├── tf_df_idf_output.txt
│   └── query_results_output.txt
├── ir_core.py                   The engine: all the logic
├── project.py                   Command-line interface
├── gui.py                       Graphical interface
├── tfidf.py                     TF-IDF functions (wrapper over ir_core.py)
├── queries.txt                  Optional sample queries, one per line
├── requirements.txt             Dependencies (pyspark)
└── README.md
```

| File | Role |
|---|---|
| `ir_core.py` | Tokenizer, document loading, Spark session, positional index, term statistics, TF-IDF / length / normalization, query processing, cosine similarity and ranking |
| `project.py` | Runs the whole pipeline from the terminal and prints the results |
| `gui.py` | Opens the graphical interface (uses the same engine, so results are identical) |
| `tfidf.py` | The TF-IDF functions under their original names; running it prints a few sample values. Not needed to run the project |
| `queries.txt` | A list of example queries. Optional: used only by `--queries` or the **Run queries file...** button |

## Requirements

- Python 3.9 or newer (Tkinter is included with the standard Windows installer)
- Java (required by Spark)
- PySpark

```bash
pip install -r requirements.txt
```

## How to run

Open a terminal **inside the project folder**.

### Command line

```bash
python project.py                              # build everything, save output/
python project.py --no-spark                   # same, without Spark
python project.py --search "customer service"  # run one query
python project.py --ranked --search "customer service improves"   # free-text ranking
python project.py --queries                    # run every query in queries.txt
python project.py "path/to/other/folder"       # use another folder of .txt files
```

### Graphical interface

```bash
python gui.py
```

1. Check the **Documents folder** (default: `data/`) or press **Browse...**
2. Keep **Use Spark** ticked, then press **Build Index**
3. Choose a **Search mode**, type the query, and press **Search**
4. The table shows each matching document with its similarity, **frequency match** (how many times the query matches in it) and positions. All matching documents are displayed below it with the matches highlighted; click a row to jump to its document
5. Use the tabs to see the documents, positional index, TF / DF / IDF, TF-IDF & normalization, and the similarity calculation

> If your path contains spaces, put it in quotes: `cd "C:\Users\My Name\Desktop\Business_IR_Project"`

## Query syntax

| Query | Type | Meaning |
|---|---|---|
| `customer` | Term | Documents containing the word |
| `customer service` | Phrase | The words next to each other, in this order |
| `sales AND growth` | Boolean AND | Documents containing both |
| `customer AND NOT service` | Boolean AND NOT | Contains the first, not the second |
| `a AND b AND NOT c` | Chained | Evaluated from left to right |

For a **phrase**, the reported position is the position of the **last word** of the phrase. For example, `customer service` in `d5` ("customer service drives sales growth customer service improves sales") is reported at positions `2, 7`.

`AND` and `AND NOT` must be written in **capital letters**, because a lowercase `and` is an ordinary word (for example `research and business`).

The GUI search modes are: Auto-detect, Term, Phrase, Boolean AND, Boolean AND NOT, and Ranked retrieval (free text).

## Formulas

| Quantity | Formula |
|---|---|
| Weighted TF | `1 + log10(TF)` (0 if TF = 0) |
| IDF | `log10(N / DF)` |
| TF-IDF | `weighted TF * IDF` |
| Document length | `sqrt(sum of TF-IDF^2 over all terms)` |
| Normalized TF-IDF | `TF-IDF / document length` |
| Query vector | The same formulas applied to the query words, then normalized |
| Cosine similarity | `sum(normalized query weight * normalized document weight)` |

## Role of PySpark

Spark is used to read and process the documents and to build the positional index (`local[*]`, all CPU cores):

| Step | Spark operation | Purpose |
|---|---|---|
| 1 | `parallelize` | Distribute the `(doc_id, text)` pairs as an RDD |
| 2 | `flatMap` | Split each document into words with their positions |
| 3 | `groupByKey` | Collect all positions of the same word |
| 4 | `mapValues` | Build `{doc_id: [positions]}` for each word |
| 5 | `sortByKey` | Sort the terms alphabetically |

A second `map` computes the raw TF and DF of every term. If Spark or Java is not available, the program prints a message and continues with an equivalent plain-Python implementation that gives the same result.

## Using your own data

1. Put your `.txt` files in `data/` and delete the old ones. File names can be anything; the name without `.txt` becomes the document id.
2. Run `python project.py` or press **Build Index** in the GUI. The index is rebuilt from the files at every run.
3. Edit `queries.txt` if you want to run a query file with your own words.

Notes:

- Only `.txt` files directly inside the folder are read (no sub-folders). UTF-8 text is recommended; Arabic is supported.
- Files named `readme.txt`, `queries.txt` and `requirements.txt` are ignored. Every other `.txt` in the folder is indexed, so remove old documents you do not want.
- `output/positional_index_output.txt` and `output/tf_df_idf_output.txt` are overwritten automatically at every run. `output/query_results_output.txt` is written when queries are run.
- `expected/positional_index.txt` is used only to check the sample data. It is skipped automatically for any other dataset.

## Sample output

For the query `customer service` (phrase), ranked by cosine similarity:

```
Rank  Document     Similarity
   1  d1               1.0000
   2  d2               0.6147
   3  d5               0.4159
   4  d10              0.2875
```

## Limitations

- Words are matched exactly after lowercasing: no stemming and no stop-word removal
- A word that appears in every document has IDF = 0 and does not affect the ranking
- `AND NOT` queries are ranked using the first operand only
- Spark builds the index and term statistics; the weights and similarity are computed in the driver because the collection is small
