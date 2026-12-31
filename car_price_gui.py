"""
GUI for the Used Car Price Analyzer (CLO 3)
Student: Muhammad Malahim Bhatti
Run : python car_price_gui.py
Keep car_price_analyzer.py and used_cars_pakistan.csv in the same folder.
All calculations come from car_price_analyzer.py; this file only shows them.
"""
import contextlib
import io
import os
import random
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import car_price_analyzer as core

DARK, ACCENT, BG, CARD = "#1f2a37", "#2563eb", "#f3f4f6", "#ffffff"
TAILS = ["Two-tailed (not equal)", "Right-tailed (greater)", "Left-tailed (less)"]


# ---------- connect the analyzer to the GUI ----------
answers = []
figures = []

def gui_ask(question, default=None, kind=str, check=lambda v: True):
    """Replaces input(): takes the next value typed in the GUI and validates it."""
    text = str(answers.pop(0)).strip()
    if not text and default is not None:
        return default
    try:
        value = kind(text)
        if text and check(value):
            return value
    except ValueError:
        pass
    raise ValueError(f"Please check this value:\n{question}")

def gui_graph(name):
    """Replaces plt.show(): save the graph and keep it for the window."""
    fig = plt.gcf()
    fig.tight_layout()
    fig.savefig(os.path.join(core.OUT, name), dpi=160)
    plt.close(fig)
    fig.set_layout_engine("tight")
    figures.append((name, fig))

core.ask = gui_ask
core.finish_graph = gui_graph

def run_core(function, values, *args):
    """Run one analyzer function. Returns (result, printed working, graphs)."""
    answers[:] = values
    figures.clear()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = function(*args)
    return result, out.getvalue().strip(), list(figures)


GRAPH_NAMES = {"t1_mean.png": "Mean", "t1_variance.png": "Variance", "t1_sd.png": "Std Dev",
               "t2_mean.png": "Mean test", "t2_variance_sd.png": "Variance / SD test",
               "t3_scatter.png": "Scatter diagram", "t3_models.png": "All models"}


class ResultView(ttk.Frame):
    """Working on the left, graphs on the right."""

    def __init__(self, parent):
        super().__init__(parent)
        pane = ttk.PanedWindow(self, orient="horizontal")
        pane.pack(fill="both", expand=True)
        left = ttk.Frame(pane)
        self.text = tk.Text(left, wrap="none", font=("Consolas", 10), bg=CARD, fg="#111827",
                            relief="flat", padx=12, pady=10, width=40)
        yscroll = ttk.Scrollbar(left, orient="vertical", command=self.text.yview)
        xscroll = ttk.Scrollbar(left, orient="horizontal", command=self.text.xview)
        self.text.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.text.tag_configure("head", font=("Consolas", 10, "bold"), foreground=ACCENT)
        self.text.tag_configure("key", font=("Consolas", 10, "bold"))
        self.text.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.graphs = ttk.Notebook(pane)
        pane.add(left, weight=1)
        pane.add(self.graphs, weight=1)
        self.sized = False
        pane.bind("<Configure>", lambda e: self.split(pane, e.width))
        self.clear()

    def split(self, pane, width):
        """First time the panel appears, give working and graphs half each."""
        if not self.sized and width > 200:
            self.sized = True
            pane.after(50, lambda: pane.sashpos(0, width // 2))

    def clear(self, message="Fill in the values above and press Run."):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("end", message)
        self.text.configure(state="disabled")
        for tab in self.graphs.tabs():
            self.graphs.nametowidget(tab).destroy()

    def show(self, working, graphs):
        self.clear("")
        self.text.configure(state="normal")
        for line in working.splitlines():
            tag = ()
            if line.startswith(("---", "===", "TOPIC")):
                tag = "head"
            elif line.startswith(("Decision", "Comment", "Result", "ACCEPTED")):
                tag = "key"
            self.text.insert("end", line + "\n", tag)
        self.text.configure(state="disabled")
        for name, fig in graphs:
            frame = ttk.Frame(self.graphs)
            canvas = FigureCanvasTkAgg(fig, master=frame)
            bar = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
            bar.pack(side="bottom", fill="x")
            canvas.get_tk_widget().pack(fill="both", expand=True)
            canvas.draw()
            self.graphs.add(frame, text=GRAPH_NAMES.get(name, name))


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Used Car Price Analyzer")
        self.geometry("1280x780")
        self.minsize(1000, 650)
        self.configure(bg=BG)
        with contextlib.suppress(tk.TclError):
            self.state("zoomed")          # start maximised on Windows
        self.df = core.load_data()
        self.car = None
        self.sample = None
        self.working = {}
        self.style_widgets()
        self.build_header()
        self.build_car_bar()
        self.build_tabs()
        self.set_make()

    # ---------- layout ----------
    def style_widgets(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", font=("Segoe UI", 10), background=BG)
        s.configure("Card.TFrame", background=CARD)
        s.configure("Card.TLabel", background=CARD)
        s.configure("Card.TRadiobutton", background=CARD)
        s.configure("Run.TButton", background=ACCENT, foreground="white",
                    font=("Segoe UI", 10, "bold"), padding=(18, 6), borderwidth=0)
        s.map("Run.TButton", background=[("active", "#1d4ed8"), ("disabled", "#9ca3af")])
        s.configure("TNotebook.Tab", padding=(16, 6))
        s.map("TNotebook.Tab", background=[("selected", CARD)])

    def build_header(self):
        head = tk.Frame(self, bg=DARK)
        head.pack(fill="x")
        tk.Label(head, text="Used Car Price Analyzer", bg=DARK, fg="white",
                 font=("Segoe UI", 18, "bold")).pack(side="left", padx=18, pady=12)
        tk.Label(head, text="Muhammad Malahim Bhatti",
                 bg=DARK, fg="#d1d5db", font=("Segoe UI", 10)).pack(side="right", padx=18)

    def build_car_bar(self):
        bar = ttk.Frame(self, style="Card.TFrame", padding=10)
        bar.pack(fill="x", padx=10, pady=(10, 6))
        makes = list(self.df.Make.value_counts().index)
        self.make = self.combo(bar, "Make", makes, "Toyota", 16)
        self.model = self.combo(bar, "Model", [], "", 16)
        self.year = self.combo(bar, "Model year", [], "", 8)
        self.make.bind("<<ComboboxSelected>>", lambda e: self.set_make())
        self.model.bind("<<ComboboxSelected>>", lambda e: self.set_model())
        self.year.bind("<<ComboboxSelected>>", lambda e: self.set_year())
        self.info = ttk.Label(bar, style="Card.TLabel", foreground=ACCENT)
        self.info.pack(side="left", padx=10)
        ttk.Button(bar, text="Save working...", command=self.save_working).pack(side="right")

    def combo(self, parent, label, values, value, width):
        ttk.Label(parent, text=label, style="Card.TLabel").pack(side="left", padx=(6, 4))
        box = ttk.Combobox(parent, values=values, state="readonly", width=width)
        box.set(value)
        box.pack(side="left", padx=(0, 10))
        return box

    def field(self, parent, label, value="", width=9):
        cell = ttk.Frame(parent, style="Card.TFrame")
        cell.pack(side="left", padx=(0, 14))
        ttk.Label(cell, text=label, style="Card.TLabel").pack(anchor="w")
        var = tk.StringVar(value=value)
        entry = ttk.Entry(cell, textvariable=var, width=width)
        entry.pack(anchor="w")
        var.entry = entry
        return var

    def tail_box(self, parent, label):
        cell = ttk.Frame(parent, style="Card.TFrame")
        cell.pack(side="left", padx=(0, 14))
        ttk.Label(cell, text=label, style="Card.TLabel").pack(anchor="w")
        box = ttk.Combobox(cell, values=TAILS, state="readonly", width=21)
        box.current(0)
        box.pack()
        return box

    def page(self, title):
        frame = ttk.Frame(self.tabs, padding=6)
        self.tabs.add(frame, text=title)
        form = ttk.Frame(frame, style="Card.TFrame", padding=10)
        form.pack(fill="x", pady=(0, 6))
        view = ResultView(frame)
        view.pack(fill="both", expand=True)
        return form, view

    def build_tabs(self):
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        # Topic 1
        form, self.view1 = self.page("1. Estimation")
        top = ttk.Frame(form, style="Card.TFrame")
        top.pack(fill="x", pady=(0, 6))
        self.mode = tk.IntVar(value=1)
        for value, text in ((1, "Random sample from data"), (2, "Enter my own values")):
            ttk.Radiobutton(top, text=text, value=value, variable=self.mode, command=self.set_mode,
                            style="Card.TRadiobutton").pack(side="left", padx=(0, 16))
        row = ttk.Frame(form, style="Card.TFrame")
        row.pack(fill="x")
        self.n = self.field(row, "Sample size n", "25")
        self.seed = self.field(row, "Seed (blank = new)")
        self.xbar = self.field(row, "Sample mean (lakh)")
        self.sd = self.field(row, "Sample SD (lakh)")
        self.median = self.field(row, "Median (optional)")
        self.conf = self.field(row, "Confidence %", "95")
        ttk.Button(row, text="Run estimation", style="Run.TButton",
                   command=self.run_estimation).pack(side="left", anchor="s")
        self.set_mode()

        # Topic 2
        form, self.view2 = self.page("2. Hypothesis testing")
        self.sample_label = ttk.Label(form, style="Card.TLabel", foreground=ACCENT)
        self.sample_label.pack(anchor="w", pady=(0, 6))
        row = ttk.Frame(form, style="Card.TFrame")
        row.pack(fill="x")
        self.alpha = self.field(row, "Alpha", "0.05", 6)
        self.mu0 = self.field(row, "Claimed mean (lakh)")
        self.tail1 = self.tail_box(row, "H1 for mean")
        self.sig0 = self.field(row, "Claimed SD (lakh)")
        self.tail2 = self.tail_box(row, "H1 for SD")
        self.test_button = ttk.Button(row, text="Run tests", style="Run.TButton", command=self.run_tests)
        self.test_button.pack(side="left", anchor="s")

        # Topic 3
        form, self.view3 = self.page("3. Correlation and regression")
        ttk.Label(form, style="Card.TLabel",
                  text="X = age of the selected model in years (all model years), Y = price in lakh"
                  ).pack(anchor="w", pady=(0, 6))
        row = ttk.Frame(form, style="Card.TFrame")
        row.pack(fill="x")
        self.n3 = self.field(row, "Sample size n", "20")
        self.seed3 = self.field(row, "Seed (blank = new)")
        self.xa = self.field(row, "Predict Y when X = a", "5")
        ttk.Button(row, text="Run regression", style="Run.TButton",
                   command=self.run_regression).pack(side="left", anchor="s")

    # ---------- events ----------
    def set_make(self):
        models = self.df[self.df.Make == self.make.get()].Model.value_counts()
        names = list(models[models >= 30].index) or list(models.index)
        self.model.configure(values=names)
        self.model.set("Corolla" if "Corolla" in names else names[0])
        self.set_model()

    def set_model(self):
        car, years, recent = core.clean_car(self.df, self.make.get(), self.model.get())
        if not (years and len(recent) >= 30 and recent.Age.nunique() > 4):
            self.car = None
            self.year.configure(values=[])
            self.year.set("")
            self.info.configure(text="Not enough listings, choose another car.")
            self.reset()
            return
        self.car = car
        self.year.configure(values=years)
        self.year.set(2017 if 2017 in years else years[-1])
        self.set_year()

    def set_year(self):
        count = int((self.car.Make_Year == int(self.year.get())).sum())
        self.info.configure(text=f"{count} listings for this year")
        core.OUT = os.path.join(core.SAVE_DIR, "results_" + "".join(
            c if c.isalnum() else "_" for c in self.name()))
        self.reset()

    def reset(self):
        """A new car makes the old results invalid."""
        self.sample = None
        self.working = {}
        for view in (self.view1, self.view2, self.view3):
            view.clear()
        self.sample_label.configure(text="Run Topic 1 first: its sample is used here.")
        self.test_button.state(["disabled"])

    def set_mode(self):
        own = self.mode.get() == 2
        self.seed.entry.configure(state="disabled" if own else "normal")
        for var in (self.xbar, self.sd, self.median):
            var.entry.configure(state="normal" if own else "disabled")

    def name(self):
        return f"{self.make.get()} {self.model.get()} {self.year.get()}"

    def attempt(self, job):
        if self.car is None:
            messagebox.showwarning("Choose a car", "Please choose a car with enough listings.")
            return
        try:
            os.makedirs(core.OUT, exist_ok=True)
            self.configure(cursor="watch")
            self.update_idletasks()
            job()
        except (ValueError, SystemExit) as error:
            messagebox.showerror("Cannot run", str(error))
        finally:
            self.configure(cursor="")

    def run_estimation(self):
        def job():
            pop = self.car[self.car.Make_Year == int(self.year.get())].Price
            if self.mode.get() == 1:
                if not self.seed.get().strip():
                    self.seed.set(str(random.randint(1, 99999)))
                values = [1, self.n.get(), self.seed.get()]
            else:
                values = [2, self.n.get(), self.xbar.get(), self.sd.get(), self.median.get()]
            sample, first, _ = run_core(core.get_sample, values, pop)
            _, second, graphs = run_core(core.estimate, [self.conf.get()], *sample, self.name())
            self.sample = sample
            self.working = {1: first + "\n" + second, **({3: self.working[3]} if 3 in self.working else {})}
            self.view1.show(self.working[1], graphs)
            self.view2.clear()
            _, n, xbar, s, _ = sample
            self.sample_label.configure(
                text=f"Using the Topic 1 sample: n = {n}, mean = {xbar:.4f}, SD = {s:.4f} (lakh)")
            self.test_button.state(["!disabled"])
        self.attempt(job)

    def run_tests(self):
        def job():
            _, n, xbar, s, sk = self.sample
            values = [self.alpha.get(), self.mu0.get(), self.tail1.current() + 1,
                      self.sig0.get(), self.tail2.current() + 1]
            _, self.working[2], graphs = run_core(core.hypothesis, values, n, xbar, s, sk, self.name())
            self.view2.show(self.working[2], graphs)
        self.attempt(job)

    def run_regression(self):
        def job():
            if not self.seed3.get().strip():
                self.seed3.set(str(random.randint(1, 99999)))
            values = [self.n3.get(), self.seed3.get(), self.xa.get()]
            _, self.working[3], graphs = run_core(
                core.regression, values, self.car, f"{self.make.get()} {self.model.get()}")
            self.view3.show(self.working[3], graphs)
        self.attempt(job)

    def save_working(self):
        if not self.working:
            messagebox.showinfo("Nothing to save", "Run at least one topic first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".txt", initialfile="working.txt",
                                            filetypes=[("Text file", "*.txt")])
        if path:
            with open(path, "w", encoding="utf-8") as file:
                file.write("\n\n".join(self.working[k] for k in sorted(self.working)) + "\n")


if __name__ == "__main__":
    try:                      # sharp text on Windows
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    App().mainloop()
