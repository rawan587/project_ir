"""Tkinter interface of the Business IR project (uses ir_core for everything)."""
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import ir_core

GREEN = "#1b7f3b"
RED = "#b3261e"
GREY = "#555555"

# label shown in the mode selector -> mode name used by IREngine.run_query
MODES = {
    "Auto-detect (word / phrase / AND / AND NOT)": "auto",
    "Term search (one word)": "word",
    "Phrase query": "phrase",
    "Boolean AND": "and",
    "Boolean AND NOT": "and_not",
    "Ranked retrieval (free text)": "ranked",
}
HINTS = {
    "auto": ("Query:", "", "Examples:  customer   |   customer service   |   sales AND growth   |   customer AND NOT service"),
    "word": ("Word:", "", "One word, e.g.  customer"),
    "phrase": ("Phrase:", "", "Words next to each other, in order, e.g.  customer service"),
    "and": ("Documents with:", "AND:", "Each box can be a word or a phrase,  e.g.  sales  AND  growth"),
    "and_not": ("Documents with:", "but NOT:", "Each box can be a word or a phrase,  e.g.  customer  but NOT  service"),
    "ranked": ("Free text:", "", "Any words, e.g.  customer service improves  - every related document is ranked"),
}


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Business IR - Positional Index, TF-IDF and Search")
        self.geometry("1100x760")
        self.minsize(900, 600)

        self.engine = ir_core.IREngine()
        self.spark = None
        self.sc = None
        self.last_result = None
        self.doc_pos = {}                      # doc id -> text index where its block starts
        self.results_queue = queue.Queue()
        self.use_spark = tk.BooleanVar(value=True)
        self.folder_var = tk.StringVar(value=str(ir_core.DATA_DIR))
        self.mode_var = tk.StringVar(value=next(iter(MODES)))
        self.query_var = tk.StringVar()
        self.query2_var = tk.StringVar()

        self._build_ui()
        self._on_mode_change()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ layout
    def _build_ui(self):
        top = ttk.Frame(self, padding=(10, 10, 10, 4))
        top.pack(fill="x")
        ttk.Label(top, text="Documents folder:").pack(side="left")
        ttk.Entry(top, textvariable=self.folder_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(top, text="Browse...", command=self._browse).pack(side="left")
        ttk.Checkbutton(top, text="Use Spark", variable=self.use_spark).pack(side="left", padx=8)
        self.build_btn = ttk.Button(top, text="Build Index", command=self._build_index)
        self.build_btn.pack(side="left")

        self.status = ttk.Label(self, text="Choose a folder of .txt documents and press Build Index.",
                                foreground=GREY, padding=(10, 0, 10, 6))
        self.status.pack(fill="x")

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.search_tab = ttk.Frame(self.tabs, padding=8)
        self.docs_tab = ttk.Frame(self.tabs, padding=4)
        self.index_tab = ttk.Frame(self.tabs, padding=4)
        self.tf_tab = ttk.Frame(self.tabs, padding=4)
        self.tfidf_tab = ttk.Frame(self.tabs, padding=4)
        self.sim_tab = ttk.Frame(self.tabs, padding=4)
        for tab, name in ((self.search_tab, "Search"), (self.docs_tab, "Documents"),
                          (self.index_tab, "Positional Index"), (self.tf_tab, "TF / DF / IDF"),
                          (self.tfidf_tab, "TF-IDF & Normalization"),
                          (self.sim_tab, "Similarity & Ranking")):
            self.tabs.add(tab, text=f"  {name}  ")

        self._build_search_tab()
        self.docs_text = self._make_text(self.docs_tab)
        self.index_text = self._make_text(self.index_tab)
        self.tf_text = self._make_text(self.tf_tab, wrap="none", xscroll=True)
        self.tfidf_text = self._make_text(self.tfidf_tab, wrap="none", xscroll=True)
        self.sim_text = self._make_text(self.sim_tab, wrap="none", xscroll=True)
        self._fill(self.sim_text, "Run a search first - the query vector, the cosine similarity "
                                  "scores and the ranking will appear here.")

    def _make_text(self, parent, wrap="word", xscroll=False, height=None):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        kw = {"height": height} if height else {}
        text = tk.Text(frame, wrap=wrap, font=("Consolas", 10), state="disabled", **kw)
        ys = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=ys.set)
        if xscroll:
            xs = ttk.Scrollbar(frame, orient="horizontal", command=text.xview)
            text.configure(xscrollcommand=xs.set)
            xs.pack(side="bottom", fill="x")
        ys.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        return text

    def _build_search_tab(self):
        mode_row = ttk.Frame(self.search_tab)
        mode_row.pack(fill="x")
        ttk.Label(mode_row, text="Search mode:").pack(side="left")
        self.mode_box = ttk.Combobox(mode_row, textvariable=self.mode_var, values=list(MODES),
                                     state="readonly", width=44)
        self.mode_box.pack(side="left", padx=6)
        self.mode_box.bind("<<ComboboxSelected>>", lambda e: self._on_mode_change())

        row1 = ttk.Frame(self.search_tab)
        row1.pack(fill="x", pady=(8, 0))
        self.lbl1 = ttk.Label(row1, text="Query:", width=16)
        self.lbl1.pack(side="left")
        self.entry = ttk.Entry(row1, textvariable=self.query_var, font=("Segoe UI", 12))
        self.entry.pack(side="left", fill="x", expand=True, padx=6)
        self.entry.bind("<Return>", lambda e: self._search())
        self.search_btn = ttk.Button(row1, text="Search", command=self._search, state="disabled")
        self.search_btn.pack(side="left")
        self.batch_btn = ttk.Button(row1, text="Run queries file...", command=self._run_queries_file,
                                    state="disabled")
        self.batch_btn.pack(side="left", padx=(6, 0))

        row2 = ttk.Frame(self.search_tab)
        row2.pack(fill="x", pady=(6, 0))
        self.lbl2 = ttk.Label(row2, text="", width=16)
        self.lbl2.pack(side="left")
        self.entry2 = ttk.Entry(row2, textvariable=self.query2_var, font=("Segoe UI", 12))
        self.entry2.pack(side="left", fill="x", expand=True, padx=6)
        self.entry2.bind("<Return>", lambda e: self._search())

        self.hint = ttk.Label(self.search_tab, text="", foreground=GREY)
        self.hint.pack(fill="x", pady=(4, 0))

        self.verdict = tk.Label(self.search_tab, text="", font=("Segoe UI", 12, "bold"),
                                anchor="w", justify="left", wraplength=1000)
        self.verdict.pack(fill="x", pady=(8, 4))

        cols = ("rank", "doc", "similarity", "count", "positions")
        self.tree = ttk.Treeview(self.search_tab, columns=cols, show="headings", height=8)
        for col, text, width, anchor in (
                ("rank", "Rank", 60, "center"), ("doc", "Document", 120, "w"),
                ("similarity", "Similarity", 100, "center"), ("count", "Frequency Match", 120, "center"),
                ("positions", "Positions (word number in the document)", 600, "w")):
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, anchor=anchor)
        self.tree.pack(fill="x")
        self.tree.bind("<<TreeviewSelect>>", self._show_selected_doc)

        ttk.Label(self.search_tab, text="Matching documents (matches highlighted, in ranking order - click a row above to jump to its document):").pack(anchor="w", pady=(10, 2))
        self.doc_view = self._make_text(self.search_tab, height=12)
        self.doc_view.tag_configure("hit", background="#ffe066", foreground="black")
        self.doc_view.tag_configure("dochead", font=("Segoe UI", 11, "bold"), foreground="#1f3a5f",
                                    spacing1=6)
        self.doc_view.configure(font=("Segoe UI", 11))

    # ------------------------------------------------------------------ helpers
    def _mode(self):
        return MODES[self.mode_var.get()]

    def _on_mode_change(self):
        mode = self._mode()
        l1, l2, hint = HINTS[mode]
        self.lbl1.configure(text=l1)
        self.lbl2.configure(text=l2)
        self.hint.configure(text=hint)
        self.entry2.configure(state="normal" if mode in ("and", "and_not") else "disabled")

    def _fill(self, widget, content):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", content)
        widget.configure(state="disabled")

    def _browse(self):
        folder = filedialog.askdirectory(initialdir=self.folder_var.get() or None)
        if folder:
            self.folder_var.set(folder)

    def _set_status(self, text, color=GREY):
        self.status.configure(text=text, foreground=color)

    # ------------------------------------------------------------------ building
    def _build_index(self):
        folder = self.folder_var.get().strip()
        if not folder:
            return
        self.build_btn.configure(state="disabled")
        self.search_btn.configure(state="disabled")
        self.batch_btn.configure(state="disabled")
        self._set_status("Building index... (Spark can take a few seconds to start)")
        use_spark = self.use_spark.get()          # read Tk variables in the main thread only
        threading.Thread(target=self._build_worker, args=(folder, use_spark), daemon=True).start()
        self.after(100, self._poll_queue)

    def _build_worker(self, folder, use_spark):
        try:
            sc = None
            if use_spark:
                if self.sc is None:
                    self.spark, self.sc = ir_core.start_spark()
                sc = self.sc
            engine = ir_core.IREngine().build(folder, sc)
            out_dir = engine.save_outputs()
            self.results_queue.put((engine, out_dir, None))
        except Exception as exc:
            self.results_queue.put((None, None, exc))

    def _poll_queue(self):
        try:
            engine, out_dir, error = self.results_queue.get_nowait()
        except queue.Empty:
            self.after(100, self._poll_queue)
            return
        self._build_done(engine, out_dir, error)

    def _build_done(self, engine, out_dir, error):
        self.build_btn.configure(state="normal")
        if error:
            self._set_status("Failed to build the index.", RED)
            messagebox.showerror("Error", str(error))
            return
        self.engine = engine
        self.search_btn.configure(state="normal")
        self.batch_btn.configure(state="normal")
        mode = "Spark" if engine.used_spark else "plain Python"
        cmp_ = engine.compare_expected()
        check = ("" if cmp_ is None else
                 " | matches the expected index" if cmp_["match"] else " | differs from the sample reference index (normal if you edited the documents)")
        self._set_status(
            f"Index ready: {len(engine.doc_ids)} documents, {len(engine.index)} unique terms "
            f"(built with {mode}){check}. Output saved in: {out_dir}",
            GREEN)

        self._fill(self.docs_text, "\n\n".join(
            f"{d}  ({len(engine.texts[d].split())} words)\n    {engine.texts[d].strip()}"
            for d in engine.doc_ids))
        self._fill(self.index_text, engine.index_text())
        self._fill(self.tf_text, engine.tf_df_idf_text())
        self._fill(self.tfidf_text, engine.tfidf_norm_text())
        self._fill(self.sim_text, "Run a search first - the query vector, the cosine similarity "
                                  "scores and the ranking will appear here.")
        self._clear_results()
        self.verdict.configure(text="")
        self.entry.focus_set()

    # ------------------------------------------------------------------ searching
    def _clear_results(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.doc_pos = {}
        self._set_doc_text("")

    def _set_doc_text(self, text, spans=()):
        self.doc_view.configure(state="normal")
        self.doc_view.delete("1.0", "end")
        self.doc_view.insert("1.0", text)
        for start, end in spans:
            self.doc_view.tag_add("hit", f"1.0+{start}c", f"1.0+{end}c")
        self.doc_view.configure(state="disabled")

    def _search(self):
        if not self.engine.index:
            return
        mode = self._mode()
        q1, q2 = self.query_var.get().strip(), self.query2_var.get().strip()
        self._clear_results()
        if not q1 or (mode in ("and", "and_not") and not q2):
            self.verdict.configure(text="Please fill in the query box(es) for this search mode.", fg=GREY)
            return

        res = self.engine.run_query(mode, q1, q2)
        self.last_result = res
        if res.get("error"):
            self.verdict.configure(text=res["error"], fg=RED)
            return
        if not res["terms"]:
            self.verdict.configure(text="Nothing to search for (no letters or digits).", fg=RED)
            return

        kind = res["kind"]
        label = {"phrase": "Phrase", "term": "Word", "ranked": "Ranked query"}.get(kind, "Query")
        shown = res["query"]
        if res["found"]:
            docs = ", ".join(res["matching_docs"])
            self.verdict.configure(
                text=f'✔ {label} "{shown}" EXISTS in {len(res["matches"])} document(s): {docs}', fg=GREEN)
            by_doc = {m["doc"]: m for m in res["matches"]}
            scores = dict(res["ranking"])
            # table order = ranking order (highest similarity first)
            for rank, (doc, score) in enumerate(res["ranking"], 1):
                m = by_doc[doc]
                self.tree.insert("", "end", iid=doc, values=(
                    rank, doc, f"{score:.4f}", m["count"], ", ".join(map(str, m["positions"]))))
            self._show_matches(res)
            self.tree.selection_set(res["ranking"][0][0])
        else:
            msg = f'✘ {label} "{shown}" does NOT exist in any document.'
            if kind == "phrase" and not res["missing_terms"]:
                parts = [f'"{t}" in {", ".join(d)}' for t, d in res["term_docs"].items()]
                msg += ("\nThe words exist separately (" + "; ".join(parts)
                        + "), but never next to each other in this order.")
            elif res["missing_terms"]:
                msg += "\nNot in the index: " + ", ".join(f'"{t}"' for t in res["missing_terms"])
            elif kind.startswith("boolean"):
                msg += "\nThe words exist, but no document satisfies the condition."
            self.verdict.configure(text=msg, fg=RED)

        self._fill(self.sim_text, self.engine.similarity_text(res))

    def _show_matches(self, res):
        """Fill the content box with EVERY matching document (ranking order), matches highlighted."""
        plen = len(res["terms"]) if res["kind"] == "phrase" else 1
        by_doc = {m["doc"]: m for m in res["matches"]}
        scores = dict(res["ranking"])
        box = self.doc_view
        box.configure(state="normal")
        box.delete("1.0", "end")
        self.doc_pos = {}
        for doc, _ in res["ranking"]:
            m = by_doc[doc]
            self.doc_pos[doc] = box.index("end-1c")
            box.insert("end", f"{doc}   (similarity {scores[doc]:.4f}  |  "
                              f"frequency match {m['count']})\n", "dochead")
            base = box.index("end-1c")
            text = self.engine.texts[doc].strip("\n")
            box.insert("end", text + "\n\n")
            # a phrase match is stored at its last word; highlight from the first word
            first_words = m.get("starts", m["positions"])
            for start, end in self.engine.highlight_spans(doc, first_words, plen):
                box.tag_add("hit", f"{base}+{start}c", f"{base}+{end}c")
        box.configure(state="disabled")
        box.yview("1.0")

    def _show_selected_doc(self, _event=None):
        """Clicking a row scrolls the content box to that document."""
        sel = self.tree.selection()
        if sel and sel[0] in self.doc_pos:
            self.doc_view.yview(self.doc_pos[sel[0]])

    def _run_queries_file(self):
        path = filedialog.askopenfilename(
            initialdir=str(ir_core.PROJECT_DIR), initialfile=ir_core.QUERIES_FILE.name,
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if not path:
            return
        queries = ir_core.load_queries(path)
        out = self.engine.save_query_results(queries)
        self._clear_results()
        self.verdict.configure(text=f"{len(queries)} queries done. Results saved in: {out}", fg=GREEN)
        self._fill(self.sim_text, self.engine.queries_text(queries))
        self.tabs.select(self.sim_tab)

    def _on_close(self):
        try:
            if self.spark:
                self.spark.stop()
        finally:
            self.destroy()


if __name__ == "__main__":
    App().mainloop()
