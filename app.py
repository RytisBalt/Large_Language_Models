"""Desktop interface for asking questions against the Wikipedia corpus."""

import queue
import threading
import tkinter as tk
import webbrowser
from tkinter import ttk

from retrieve import CONDITIONS, Retriever, condition_settings


BACKGROUND = "#FFFFFF"
SURFACE = BACKGROUND
INK = "#242124"
MUTED = "#625B60"
ACCENT = "#78003F"
ACCENT_HOVER = "#5E0031"
ACCENT_TINT = "#F5E8EF"
BORDER = "#DED7DB"


class RagWindow:
    def __init__(self, root):
        self.root = root
        self.events = queue.Queue()
        self.retriever = None
        self.answerer = None
        self.sources = []
        self.busy = False

        root.title("Lithuanian Wikipedia RAG")
        root.geometry("1000x660")
        root.minsize(800, 570)
        root.configure(background=BACKGROUND)

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TEntry", fieldbackground=SURFACE, foreground=INK,
                        bordercolor=BORDER, selectbackground=ACCENT, selectforeground=SURFACE)
        style.configure("TCombobox", padding=6, background=SURFACE, foreground=INK,
                        bordercolor=BORDER, arrowcolor=ACCENT)
        style.map("TEntry", bordercolor=[("focus", ACCENT)])
        style.map("TCombobox", fieldbackground=[("readonly", SURFACE)],
                  bordercolor=[("focus", ACCENT)])
        style.configure("Action.TButton", padding=(14, 8), background=ACCENT,
                        foreground=SURFACE, font=("Segoe UI", 10, "bold"))
        style.map("Action.TButton", background=[("disabled", BORDER), ("active", ACCENT_HOVER)],
                  foreground=[("disabled", MUTED)])

        page = tk.Frame(root, background=BACKGROUND, padx=30, pady=24)
        page.pack(fill="both", expand=True)
        tk.Label(page, text="Lithuanian Wikipedia RAG", background=BACKGROUND,
                 foreground=ACCENT, font=("Segoe UI", 25, "bold")).pack(anchor="w", pady=(0, 20))

        form = tk.Frame(page, background=BACKGROUND)
        form.pack(fill="x")
        form.columnconfigure(0, weight=1)
        self.label(form, "Question", BACKGROUND).grid(row=0, column=0, sticky="w")
        self.label(form, "Configuration", BACKGROUND).grid(row=0, column=1, sticky="w", padx=12)

        self.question = ttk.Entry(form, font=("Segoe UI", 12))
        self.question.grid(row=1, column=0, sticky="ew", ipady=6)
        self.question.bind("<Return>", self.submit)
        self.configuration = ttk.Combobox(form, values=CONDITIONS, width=24, state="readonly")
        self.configuration.set("dense")
        self.configuration.grid(row=1, column=1, padx=12, sticky="ns")
        self.ask_button = ttk.Button(form, text="Ask", command=self.submit, style="Action.TButton")
        self.ask_button.grid(row=1, column=2, sticky="ns")

        self.status = tk.StringVar(value="First use may download model weights.")
        tk.Label(page, textvariable=self.status, background=BACKGROUND, foreground=MUTED,
                 font=("Segoe UI", 10), anchor="w").pack(fill="x", pady=(9, 15))

        results = tk.Frame(page, background=BACKGROUND)
        results.pack(fill="both", expand=True)
        results.rowconfigure(0, weight=1)
        results.columnconfigure(0, weight=3, uniform="results")
        results.columnconfigure(1, weight=2, uniform="results")

        answer_panel = self.panel(results)
        answer_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self.label(answer_panel, "Answer").pack(anchor="w", pady=(0, 10))
        self.answer_text = self.text_area(answer_panel, 12)

        sources_panel = self.panel(results)
        sources_panel.grid(row=0, column=1, sticky="nsew")
        self.label(sources_panel, "Retrieved sources").pack(anchor="w", pady=(0, 10))
        self.source_list = tk.Listbox(sources_panel, height=5, background=SURFACE,
                                      foreground=INK, selectbackground=ACCENT_TINT,
                                      selectforeground=ACCENT, highlightthickness=1,
                                      highlightbackground=BORDER, highlightcolor=ACCENT,
                                      relief="flat", font=("Segoe UI", 10),
                                      exportselection=False)
        self.source_list.pack(fill="x")
        self.source_list.bind("<<ListboxSelect>>", self.show_source)
        self.open_button = ttk.Button(sources_panel, text="Open article", command=self.open_source,
                                      state="disabled")
        self.open_button.pack(side="bottom", anchor="w", pady=(8, 0))
        self.source_text = self.text_area(sources_panel, 10, top=8)
        self.set_text(self.source_text, "Select a source to read the retrieved passage.")
        self.question.focus_set()

    @staticmethod
    def label(parent, text, background=SURFACE):
        return tk.Label(parent, text=text, background=background, foreground=INK,
                        font=("Segoe UI", 11, "bold"))

    @staticmethod
    def panel(parent):
        return tk.Frame(parent, background=SURFACE, padx=16, pady=14,
                        highlightthickness=1, highlightbackground=BORDER)

    @staticmethod
    def text_area(parent, font_size, top=0):
        frame = tk.Frame(parent, background=SURFACE)
        frame.pack(fill="both", expand=True, pady=(top, 0))
        text = tk.Text(frame, background=SURFACE, foreground=INK,
                       font=("Segoe UI", font_size), wrap="word", state="disabled",
                       relief="flat", borderwidth=0, padx=0, pady=0,
                       spacing3=5, width=1, height=1)
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        text.pack(fill="both", expand=True)
        return text

    @staticmethod
    def set_text(widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.yview_moveto(0)
        widget.configure(state="disabled")

    def submit(self, _event=None):
        if self.busy:
            return
        question = self.question.get().strip()
        if not question:
            self.status.set("Enter a question to get started.")
            self.question.focus_set()
            return

        configuration = self.configuration.get()
        self.busy = True
        self.ask_button.configure(state="disabled")
        self.configuration.configure(state="disabled")
        self.set_text(self.answer_text, "")
        self.set_text(self.source_text, "")
        self.sources = []
        self.source_list.delete(0, "end")
        self.open_button.configure(state="disabled")
        self.status.set("Preparing retrieval…")
        threading.Thread(target=self.infer, args=(question, configuration), daemon=True).start()
        self.root.after(75, self.poll)

    def infer(self, question, configuration):
        try:
            from answer import ABSTAIN, Answerer

            settings = condition_settings(configuration)
            if self.answerer and self.answerer.model_name != settings["llm"]:
                self.answerer = None
            if self.retriever is None or self.retriever.condition != configuration:
                self.retriever = None
                self.retriever = Retriever(configuration)
            self.events.put(("status", "Retrieving passages…"))
            sources = self.retriever.search(question, k=settings["k"])
            answer = ABSTAIN
            if sources:
                if self.answerer is None:
                    self.events.put(("status", "Loading the answer model…"))
                    self.answerer = Answerer(settings["llm"])
                self.events.put(("status", "Generating an answer…"))
                answer = self.answerer.answer(question, sources)["answer"]
            self.events.put(("result", (answer, sources)))
        except Exception as error:
            self.events.put(("error", str(error) or type(error).__name__))

    def poll(self):
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                self.root.after(75, self.poll)
                return
            if kind == "status":
                self.status.set(value)
                continue
            if kind == "result":
                answer, self.sources = value
                self.set_text(self.answer_text, answer)
                for position, source in enumerate(self.sources, start=1):
                    self.source_list.insert("end", f"[{position}] {source['title']} ({source['lang']})")
                if self.sources:
                    self.source_list.selection_set(0)
                    self.show_source()
                self.status.set("Answer ready" if self.sources else "No passages retrieved")
            else:
                self.status.set("Inference failed")
                self.set_text(self.answer_text, value)
            self.busy = False
            self.ask_button.configure(state="normal")
            self.configuration.configure(state="readonly")
            return

    def show_source(self, _event=None):
        selection = self.source_list.curselection()
        if selection:
            source = self.sources[selection[0]]
            self.set_text(self.source_text, f"{source['chunk_id']}\n\n{source['text']}")
            self.open_button.configure(state="normal" if source.get("url") else "disabled")

    def open_source(self):
        selection = self.source_list.curselection()
        if selection:
            url = self.sources[selection[0]].get("url")
            if url:
                webbrowser.open(url)


def main():
    root = tk.Tk()
    RagWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
