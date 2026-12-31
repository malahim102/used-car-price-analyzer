"""
Used Car Price Analyzer - Probability & Statistics (CLO 3)
Student: Muhammad Malahim Bhatti
Data: used_cars_pakistan.csv (keep it in the same folder as this file)
Run : pip install pandas numpy scipy matplotlib
      python car_price_analyzer.py
Press Enter at a question to use the value shown in [brackets].
Close each graph window to continue.
"""
import os
import random
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
# In the .exe, graphs are saved next to the .exe (HERE is then a temporary folder)
SAVE_DIR = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else HERE
LAKH = 100_000
OUT = ""            # results folder, set after the car is chosen


# ================= HELPERS =================
def title(text):
    print("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70)

def step(text):
    print("\n--- " + text + " ---")

def ask(question, default=None, kind=str, check=lambda v: True):
    while True:
        hint = f" [{default}]" if default is not None else ""
        text = input(f"{question}{hint}: ").strip()
        if not text and default is not None:
            return default
        try:
            if text and check(kind(text)):
                return kind(text)
        except ValueError:
            pass
        print("  Please enter a valid value.")

def finish_graph(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=160)
    print(f"[Graph saved: {name}]")
    plt.show()
    plt.close()

def curve(dist, lo, hi, limits, cal=None, tail=None, label="", heading="", name=""):
    """Distribution graph. tail=None shades the confidence area, else the rejection region."""
    g = np.linspace(lo, hi, 1000)
    pdf = dist.pdf(g)
    plt.figure(figsize=(8, 4))
    plt.plot(g, pdf, "k")
    if tail is None:
        area = (g >= limits[0]) & (g <= limits[1])
        plt.fill_between(g, pdf, where=area, color="lightgray", label="Confidence area")
    else:
        if tail == "two":
            area = (g <= limits[0]) | (g >= limits[1])
        elif tail == "right":
            area = g >= limits[0]
        else:
            area = g <= limits[0]
        plt.fill_between(g, pdf, where=area, color="gray", hatch="///", label="Rejection region")
    for v in limits:
        plt.axvline(v, color="black", ls="--", lw=1)
        plt.text(v, pdf.max() * 0.6, f" {v:.3f}")
    if cal is not None:
        plt.axvline(cal, color="black", lw=2.5, label=f"Calculated = {cal:.3f}")
    plt.xlabel(label)
    plt.ylabel("Density")
    plt.title(heading)
    plt.legend(fontsize=9)
    finish_graph(name)

def interval_line(low, mid, high, label, heading, name):
    plt.figure(figsize=(8, 2.4))
    plt.plot([low, high], [0, 0], "k", lw=2)
    plt.plot([low, high], [0, 0], "k|", ms=25)
    plt.plot(mid, 0, "ko", ms=9)
    for v, t in ((low, "Lower"), (mid, "Estimate"), (high, "Upper")):
        plt.annotate(f"{t}\n{v:.3f}", (v, 0), xytext=(0, 14), textcoords="offset points", ha="center")
    plt.ylim(-0.5, 1)
    plt.yticks([])
    plt.xlabel(label)
    plt.title(heading)
    finish_graph(name)


def skewness(label, mean, median, sd):
    """Pearson's coefficient of skewness, with a comment about normality."""
    sk = 3 * (mean - median) / sd
    print(f"\nCoefficient of skewness of {label}")
    print("Formula : Sk = 3 (mean - median) / s")
    print(f"Values  : Sk = 3 * ({mean:.4f} - {median:.4f}) / {sd:.4f} = {sk:.4f}")
    print(f"Comment: {normality(sk)}")
    return sk

def normality(sk):
    side = "right (positively)" if sk > 0 else "left (negatively)"
    if abs(sk) <= 0.5:
        return f"Sk = {sk:.3f} is within -0.5 to +0.5: data is APPROXIMATELY NORMAL (nearly symmetric)."
    if abs(sk) <= 1:
        return f"Sk = {sk:.3f}: data is moderately skewed to the {side}, NOT exactly normal."
    return f"Sk = {sk:.3f}: data is highly skewed to the {side}, NOT NORMAL."


# ================= DATA AND CAR SELECTION =================
def load_data():
    raw = pd.read_csv(os.path.join(HERE, "used_cars_pakistan.csv"))
    return raw.drop_duplicates()

def pick(column, data, label, default):
    names = data[column].value_counts()
    print(f"\nPopular {label}s:", ", ".join(names.head(12).index))
    lookup = {n.lower(): n for n in names.index}
    default = default if default in names.index else names.index[0]
    text = ask(label, default, str, lambda v: v.lower() in lookup)
    return lookup[text.lower()]

def clean_car(df, make, model):
    """Clean listings of one car, the model years with 30+ cars and cars aged 15 or less."""
    car = df[(df.Make == make) & (df.Model == model)]
    mid = car.CC.median()      # remove wrong engine sizes and mileages
    car = car[car.CC.between(0.7 * mid, 1.7 * mid) & car.Mileage.between(100, 500_000)].copy()
    car["Price"] = car.Price / LAKH
    car["Age"] = 2022 - car.Make_Year      # a 2021 model is 1 year old
    counts = car.Make_Year.value_counts()
    good = sorted(int(y) for y in counts[counts >= 30].index)
    return car, good, car[car.Age <= 15]

def choose_car(df):
    while True:
        make = pick("Make", df, "make", "Toyota")
        model = pick("Model", df[df.Make == make], "model", "Corolla")
        car, good, recent = clean_car(df, make, model)
        if good and len(recent) >= 30 and recent.Age.nunique() > 4:
            break
        print("Not enough listings for this car, please choose another.")
    print("\nModel years with 30+ cars:", ", ".join(map(str, good)))
    year = ask("Model year", 2017 if 2017 in good else good[-1], int, lambda v: v in good)
    return make, model, year, car


# ================= TOPIC 1: ESTIMATION =================
def get_sample(pop):
    title("TOPIC 1: ESTIMATION OF MEAN, VARIANCE AND STANDARD DEVIATION")
    print("1) Take a random sample from the data\n2) Enter my own n, sample mean and standard deviation")
    choice = ask("Choose option", 1, int, lambda v: v in (1, 2))
    if choice == 1:
        n = ask(f"Sample size n (2 to {len(pop)})", 25, int, lambda v: 2 <= v <= len(pop))
        seed = ask("Seed (same seed = same sample)", random.randint(1, 99999), int, lambda v: v >= 0)
        x = pop.sample(n, random_state=seed).to_numpy()
        xbar, s = x.mean(), x.std(ddof=1)
        step("Step 1: Random sample (price in lakh PKR)")
        print(f"n = {n}, seed = {seed}")
        for i in range(0, min(n, 100), 10):
            print("  " + "  ".join(f"{v:6.2f}" for v in x[i:i + 10]))
        if n > 100:
            print(f"  ... ({n - 100} more values not shown)")
        step("Step 2: Sample mean, variance and standard deviation")
        ss = ((x - xbar) ** 2).sum()
        print(f"Mean     x_bar = Sum(x) / n = {x.sum():.3f} / {n} = {xbar:.4f}")
        print("\n       x    x - x_bar   (x - x_bar)^2")
        for v in x[:10]:
            print(f"  {v:7.2f}  {v - xbar:10.3f}  {(v - xbar) ** 2:13.3f}")
        if n > 10:
            print(f"  ... first 10 of {n} rows shown; the sum uses all rows")
        print(f"\nVariance s^2 = Sum(x - x_bar)^2 / (n - 1) = {ss:.3f} / {n - 1} = {s ** 2:.4f}")
        print(f"Std dev  s   = sqrt(s^2) = sqrt({s ** 2:.4f}) = {s:.4f}")
    else:
        x = None
        n = ask("Sample size n", None, int, lambda v: v >= 2)
        xbar = ask("Sample mean (lakh)", None, float, lambda v: v > 0)
        s = ask("Sample standard deviation (lakh)", None, float, lambda v: v > 0)
        step("Step 1 and 2: Given values")
        print(f"n = {n}, x_bar = {xbar}, s = {s}, s^2 = {s ** 2:.4f}")
        median = ask("Sample median (needed for skewness, Enter to skip)", "skip")
    if s == 0:
        raise SystemExit("All sample values are equal. Run again with a bigger sample.")
    step("Step 3: Skewness and normality")
    if x is not None:
        median = np.median(x)
        print(f"Median of the sample = {median:.4f}")
    if str(median) == "skip":
        sk = None
        print("Median not given, so skewness cannot be calculated and normality is not checked.")
    else:
        sk = skewness("the sample", xbar, float(median), s)
    return x, n, xbar, s, sk

def estimate(x, n, xbar, s, sk, name):
    conf = ask("\nConfidence level in %", 95.0, float, lambda v: 50 < v < 100)
    alpha = 1 - conf / 100
    df = n - 1

    step("MEAN: choose the distribution")
    if n >= 30:
        sym, dist = "Z", stats.norm()
        print(f"n = {n} >= 30 (large sample), so we use the Z distribution.")
    else:
        sym, dist = "t", stats.t(df)
        print(f"n = {n} < 30 and population SD unknown, so we use t with df = n - 1 = {df}.")
        print("Assumption: prices are approximately normal.")
    if sk is not None:
        print(f"Normality check: {normality(sk)}")
    crit = dist.ppf(1 - alpha / 2)
    se = s / np.sqrt(n)
    E = crit * se
    low, high = xbar - E, xbar + E
    print(f"\nPoint estimate of mu = x_bar = {xbar:.4f}")
    print(f"alpha = 1 - {conf / 100:.2f} = {alpha:.2f},  alpha/2 = {alpha / 2:.3f}")
    print(f"Table value {sym}(alpha/2) = {crit:.4f}")
    print(f"Formula : x_bar +/- {sym}(alpha/2) * s / sqrt(n)")
    print(f"Values  : {xbar:.4f} +/- {crit:.4f} * {s:.4f} / sqrt({n})")
    print(f"Std error = {se:.4f},  Margin of error E = {E:.4f}")
    print(f"Lower = {xbar:.4f} - {E:.4f} = {low:.4f}")
    print(f"Upper = {xbar:.4f} + {E:.4f} = {high:.4f}")
    print(f"Comment: We are {conf:g}% confident the average price of {name}")
    print(f"         is between {low:.3f} and {high:.3f} lakh.")
    curve(dist, -4.5, 4.5, [-crit, crit], label=sym,
          heading=f"Mean: {conf:g}% CI = ({low:.3f}, {high:.3f}) lakh", name="t1_mean.png")

    step("VARIANCE: Chi-square distribution")
    chi = stats.chi2(df)
    right, left = chi.ppf(1 - alpha / 2), chi.ppf(alpha / 2)
    num = df * s ** 2
    vlow, vhigh = num / right, num / left
    print(f"Point estimate of sigma^2 = s^2 = {s ** 2:.4f},  df = {df}")
    print(f"Table values: chi2(alpha/2) = {right:.4f},  chi2(1 - alpha/2) = {left:.4f}")
    print("Formula : (n-1)s^2 / chi2(alpha/2)  <  sigma^2  <  (n-1)s^2 / chi2(1-alpha/2)")
    print(f"Values  : {df} * {s ** 2:.4f} / {right:.4f}  <  sigma^2  <  {df} * {s ** 2:.4f} / {left:.4f}")
    print(f"Result  : {vlow:.4f}  <  sigma^2  <  {vhigh:.4f}")
    print(f"Comment: We are {conf:g}% confident the price variance is in this range.")
    lo_x, hi_x = chi.ppf(0.0001), chi.ppf(0.9999)
    curve(chi, lo_x, hi_x, [left, right], label="Chi-square",
          heading=f"Variance: {conf:g}% CI = ({vlow:.3f}, {vhigh:.3f})", name="t1_variance.png")

    step("STANDARD DEVIATION: square root of the variance limits")
    print(f"sqrt({vlow:.4f})  <  sigma  <  sqrt({vhigh:.4f})")
    print(f"Result  : {np.sqrt(vlow):.4f}  <  sigma  <  {np.sqrt(vhigh):.4f} lakh")
    print(f"Comment: Typical spread of prices around the mean is in this range ({conf:g}% confidence).")
    interval_line(np.sqrt(vlow), s, np.sqrt(vhigh), "Standard deviation (lakh)",
                  f"Standard deviation: {conf:g}% confidence interval", "t1_sd.png")


# ================= TOPIC 2: HYPOTHESIS TESTING =================
def ask_tail(symbol, value):
    print(f"1) H1: {symbol} != {value} (two-tailed)\n2) H1: {symbol} > {value} (right-tailed)"
          f"\n3) H1: {symbol} < {value} (left-tailed)")
    return {1: "two", 2: "right", 3: "left"}[ask("Choose H1", 1, int, lambda v: v in (1, 2, 3))]

def run_test(dist, sym, cal, tail, alpha):
    """Steps 3 and 4: decision rule, p-value and decision."""
    if tail == "two":
        limits = [dist.ppf(alpha / 2), dist.ppf(1 - alpha / 2)]
        rule = f"Reject H0 if {sym} < {limits[0]:.4f} or {sym} > {limits[1]:.4f}"
        reject = cal < limits[0] or cal > limits[1]
        p = min(1.0, 2 * min(dist.cdf(cal), dist.sf(cal)))
    elif tail == "right":
        limits = [dist.ppf(1 - alpha)]
        rule = f"Reject H0 if {sym} > {limits[0]:.4f}"
        reject, p = cal > limits[0], dist.sf(cal)
    else:
        limits = [dist.ppf(alpha)]
        rule = f"Reject H0 if {sym} < {limits[0]:.4f}"
        reject, p = cal < limits[0], dist.cdf(cal)
    step("Step 3: Decision rule")
    print(rule)
    print(f"p-value = {p:.6g}  (also reject H0 if p-value < alpha = {alpha})")
    step("Step 4: Conclusion")
    where = "REJECTION" if reject else "ACCEPTANCE"
    print(f"Calculated {sym} = {cal:.4f} falls in the {where} region.")
    print("Decision: " + ("REJECT H0" if reject else "DO NOT REJECT (accept) H0"))
    return limits, reject

def conclude(reject, tail, what, value):
    words = {"two": "different from", "right": "greater than", "left": "less than"}[tail]
    if reject:
        print(f"Comment: The sample gives enough evidence that {what} is {words} {value}.")
    else:
        print(f"Comment: There is not enough evidence that {what} is {words} {value}.")

def hypothesis(n, xbar, s, sk, name):
    title("TOPIC 2: HYPOTHESIS TESTING (same sample as Topic 1)")
    print(f"n = {n}, x_bar = {xbar:.4f}, s = {s:.4f}")
    if sk is not None:
        print(f"Coefficient of skewness (from Topic 1) = {sk:.4f}")
        print(f"Comment: {normality(sk)}")
    else:
        print("Skewness not available (no median given), so normality is assumed.")
    alpha = ask("Level of significance alpha", 0.05, float, lambda v: 0 < v < 0.5)
    df = n - 1

    step("TEST FOR MEAN")
    mu0 = ask("Claimed average price mu0 (lakh)", None, float, lambda v: v > 0)
    tail = ask_tail("mu", mu0)
    sign = {"two": "!=", "right": ">", "left": "<"}[tail]
    null = {"two": "=", "right": "<=", "left": ">="}[tail]
    step("Step 1: Hypotheses")
    print(f"H0: mu {null} {mu0}\nH1: mu {sign} {mu0}")
    sym, dist = ("Z", stats.norm()) if n >= 30 else ("t", stats.t(df))
    cal = (xbar - mu0) / (s / np.sqrt(n))
    step("Step 2: Test statistic")
    print(f"We use {sym} because n = {n} is " + (">= 30." if n >= 30 else f"< 30 (df = {df})."))
    print(f"Formula : {sym} = (x_bar - mu0) / (s / sqrt(n))")
    print(f"Values  : {sym} = ({xbar:.4f} - {mu0}) / ({s:.4f} / sqrt({n}))")
    print(f"Result  : {sym} = {xbar - mu0:.4f} / {s / np.sqrt(n):.4f} = {cal:.4f}")
    limits, reject = run_test(dist, sym, cal, tail, alpha)
    conclude(reject, tail, f"the average price of {name}", f"{mu0} lakh")
    edge = max(4.5, abs(cal) + 0.8)
    curve(dist, -edge, edge, limits, cal, tail, sym, f"Test for mean ({sym})", "t2_mean.png")

    step("TEST FOR STANDARD DEVIATION / VARIANCE")
    sig0 = ask("Claimed standard deviation sigma0 (lakh)", None, float, lambda v: v > 0)
    tail = ask_tail("sigma", sig0)
    sign = {"two": "!=", "right": ">", "left": "<"}[tail]
    null = {"two": "=", "right": "<=", "left": ">="}[tail]
    step("Step 1: Hypotheses")
    print(f"H0: sigma {null} {sig0}   (sigma^2 {null} {sig0 ** 2:.4f})")
    print(f"H1: sigma {sign} {sig0}   (sigma^2 {sign} {sig0 ** 2:.4f})")
    chi = stats.chi2(df)
    cal = df * s ** 2 / sig0 ** 2
    step("Step 2: Test statistic")
    print("Variance and SD use the same Chi-square test, because sigma = sqrt(sigma^2).")
    print("Formula : chi2 = (n-1) s^2 / sigma0^2")
    print(f"Values  : chi2 = {df} * {s ** 2:.4f} / {sig0 ** 2:.4f}")
    print(f"Result  : chi2 = {cal:.4f}   (df = {df})")
    limits, reject = run_test(chi, "chi2", cal, tail, alpha)
    conclude(reject, tail, "the standard deviation of price", f"{sig0} lakh")
    lo_x = min(chi.ppf(0.0001), cal * 0.9)
    hi_x = max(chi.ppf(0.9999), cal * 1.1)
    curve(chi, lo_x, hi_x, limits, cal, tail, "Chi-square",
          "Test for variance and standard deviation", "t2_variance_sd.png")


# ================= TOPIC 3: CORRELATION AND REGRESSION =================
def straight_fit(u, v, un, vn):
    """Least squares line v = a + b*u with full working."""
    n = len(u)
    Su, Sv, Suv, Su2 = u.sum(), v.sum(), (u * v).sum(), (u * u).sum()
    b = (n * Suv - Su * Sv) / (n * Su2 - Su ** 2)
    a = Sv / n - b * Su / n
    print(f"Sum {un} = {Su:.4f}, Sum {vn} = {Sv:.4f}, Sum {un}{vn} = {Suv:.4f}, Sum {un}^2 = {Su2:.4f}")
    print(f"b = (n*S{un}{vn} - S{un}*S{vn}) / (n*S{un}^2 - (S{un})^2)")
    print(f"  = ({n}*{Suv:.4f} - {Su:.4f}*{Sv:.4f}) / ({n}*{Su2:.4f} - {Su:.4f}^2) = {b:.6f}")
    print(f"a = mean({vn}) - b * mean({un}) = {Sv / n:.4f} - ({b:.6f})*{Su / n:.4f} = {a:.6f}")
    return a, b

def regression(car, name):
    title("TOPIC 3: CORRELATION AND REGRESSION")
    data = car[car.Age <= 15]
    print(f"X = age of {name} in years, Y = price in lakh ({len(data)} cars, age 1 to 15)")
    n = ask(f"Sample size (10 to {len(data)})", 20, int, lambda v: 10 <= v <= len(data))
    seed = ask("Seed (same seed = same sample)", random.randint(1, 99999), int, lambda v: v >= 0)
    smp = data.sample(n, random_state=seed).sort_values("Age")
    x, y = smp.Age.to_numpy(float), smp.Price.to_numpy(float)
    if len(np.unique(x)) < 3 or len(np.unique(y)) < 2:
        print("This sample has too little variety. Run again with a bigger sample.")
        return
    xa = ask(f"Predict Y when X = a. Enter a ({x.min():.0f} to {x.max():.0f})", min(max(5.0, x.min()), x.max()),
             float, lambda v: x.min() <= v <= x.max())

    step("Step 1: Scatter diagram")
    print("Comment: The graph shows how price (Y) changes as age (X) increases.")
    plt.figure(figsize=(8, 4.5))
    plt.scatter(x, y, color="black")
    plt.xlabel("X: Age (years)")
    plt.ylabel("Y: Price (lakh PKR)")
    plt.title("Scatter diagram")
    finish_graph("t3_scatter.png")

    step("Step 2: Calculation table and coefficient of correlation r")
    print(f"{'#':>4}{'X':>6}{'Y':>9}{'XY':>10}{'X^2':>8}{'Y^2':>11}")
    for i, (p, q) in enumerate(zip(x[:60], y[:60]), 1):
        print(f"{i:>4}{p:>6.0f}{q:>9.2f}{p * q:>10.2f}{p * p:>8.0f}{q * q:>11.2f}")
    if n > 60:
        print(f"  ... first 60 of {n} rows shown; the sums use all rows")
    Sx, Sy, Sxy = x.sum(), y.sum(), (x * y).sum()
    Sx2, Sy2 = (x * x).sum(), (y * y).sum()
    print(f"\nn = {n}\nSum X = {Sx:.2f}\nSum Y = {Sy:.2f}\nSum XY = {Sxy:.2f}")
    print(f"Sum X^2 = {Sx2:.2f}\nSum Y^2 = {Sy2:.2f}\n(Sum X)^2 = {Sx ** 2:.2f}\n(Sum Y)^2 = {Sy ** 2:.2f}")
    top = n * Sxy - Sx * Sy
    dx, dy = n * Sx2 - Sx ** 2, n * Sy2 - Sy ** 2
    r = top / np.sqrt(dx * dy)
    print("\nr = (n*SXY - SX*SY) / sqrt([n*SX^2 - (SX)^2] * [n*SY^2 - (SY)^2])")
    print(f"r = {top:.2f} / sqrt({dx:.2f} * {dy:.2f}) = {r:.4f}")
    print(f"r^2 = {r * r:.4f}")
    strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.3 else "weak"
    direction = "negative" if r < 0 else "positive"
    print("\nGuide: close to -1 = strong negative linear; close to +1 = strong positive linear;")
    print("       close to 0 = weak linear (the relation may be non-linear or absent).")
    print(f"Comment: r = {r:.4f} shows a {strength.upper()} {direction.upper()} linear relationship.")

    step("Mean, variance, standard deviation and skewness of X and Y")
    for label, v in (("X (age)", x), ("Y (price)", y)):
        mean, median, sd = v.mean(), np.median(v), v.std(ddof=1)
        print(f"\n{label}: mean = {mean:.4f}, median = {median:.4f}, variance = {sd ** 2:.4f}, SD = {sd:.4f}")
        skewness(label, mean, median, sd)

    step("Step 3: Fit different models")
    models = []    # (name, equation, function, number of constants)
    one = np.ones(n)

    print("\nModel 1: Simple linear  y = a + b x")
    a, b = straight_fit(x, y, "x", "y")
    models.append(("Linear", f"y = {a:.3f} + ({b:.3f})x", lambda t, a=a, b=b: a + b * t, 2))

    print("\nModel 2: Exponential  y = A e^(bx)  ->  ln y = ln A + b x   (Y' = ln y)")
    a, b = straight_fit(x, np.log(y), "x", "Y'")
    A = np.exp(a)
    print(f"A = e^a = {A:.4f}")
    models.append(("Exponential", f"y = {A:.3f} e^({b:.4f}x)", lambda t, A=A, b=b: A * np.exp(b * t), 2))

    print("\nModel 3: Power  y = A x^b  ->  ln y = ln A + b ln x   (X' = ln x, Y' = ln y)")
    a, b = straight_fit(np.log(x), np.log(y), "X'", "Y'")
    A = np.exp(a)
    print(f"A = e^a = {A:.4f}")
    models.append(("Power", f"y = {A:.3f} x^({b:.4f})", lambda t, A=A, b=b: A * t ** b, 2))

    print("\nModel 4: Logarithmic  y = a + b ln x   (X' = ln x)")
    a, b = straight_fit(np.log(x), y, "X'", "y")
    models.append(("Logarithmic", f"y = {a:.3f} + ({b:.3f}) ln x", lambda t, a=a, b=b: a + b * np.log(t), 2))

    print("\nModel 5: Reciprocal  y = a + b/x   (X' = 1/x)")
    a, b = straight_fit(one / x, y, "X'", "y")
    models.append(("Reciprocal", f"y = {a:.3f} + ({b:.3f})/x", lambda t, a=a, b=b: a + b / t, 2))

    print("\nModel 6: Quadratic  y = a + b x + c x^2  (normal equations in matrix form)")
    X = np.column_stack([one, x, x ** 2])
    M, V = X.T @ X, X.T @ y
    for row, v, lhs in zip(M, V, ("a", "b", "c")):
        print(f"  [{row[0]:>12.1f} {row[1]:>12.1f} {row[2]:>12.1f} ] [{lhs}]  =  [{v:>12.2f}]")
    a, b, c = np.linalg.solve(M, V)
    print(f"Solving: a = {a:.6f}, b = {b:.6f}, c = {c:.6f}")
    models.append(("Quadratic", f"y = {a:.3f} + ({b:.3f})x + ({c:.4f})x^2",
                   lambda t, a=a, b=b, c=c: a + b * t + c * t ** 2, 3))

    print(f"\nRange check: actual Y is from {y.min():.2f} to {y.max():.2f}. Prediction at X = {xa:g}:")
    print(f"{'Model':<13}{'Equation':<38}{'y at a':>8}  {'In range?':<10}{'Fitted in range':>16}")
    rows = []
    for mname, eq, f, k in models:
        pred = float(f(xa))
        fitted = f(x)
        ok = y.min() <= pred <= y.max()
        inside = int(((fitted >= y.min()) & (fitted <= y.max())).sum())
        print(f"{mname:<13}{eq:<38}{pred:>8.2f}  {'Yes' if ok else 'No':<10}{f'{inside}/{n}':>16}")
        rows.append((mname, eq, f, k, pred, ok))

    step("Step 4: Standard deviation of each model and comparison")
    print("Formula: S = sqrt( Sum(y - y_hat)^2 / (n - k) ), k = number of constants in the model")
    results = []
    for mname, eq, f, k, pred, ok in rows:
        sse = ((y - f(x)) ** 2).sum()
        S = np.sqrt(sse / (n - k))
        print(f"{mname:<13} S = sqrt({sse:.3f} / {n - k}) = {S:.4f}")
        results.append((S, mname, eq, f, pred, ok))
    fits = [m for m in results if m[5]]
    if not fits:
        print("No model predicts inside the range of Y.")
        return
    S, mname, eq, f, pred, ok = min(fits, key=lambda m: m[0])
    print("\nRanking (smallest S is best):")
    for i, m in enumerate(sorted(results, key=lambda m: m[0]), 1):
        print(f"  {i}. {m[1]:<13} S = {m[0]:.4f}" + ("" if m[5] else "  (rejected: prediction out of range)"))
    print(f"\nACCEPTED MODEL: {mname}:  {eq}")
    print(f"Prediction at X = {xa:g}: y = {pred:.3f} lakh, standard deviation of model S = {S:.3f} lakh")
    print(f"Comment: Among models that pass the range check, {mname} has the smallest error.")

    grid = np.linspace(x.min(), x.max(), 200)
    plt.figure(figsize=(8, 5))
    plt.scatter(x, y, color="black", label="Data")
    styles = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]
    for (m_name, _, g, _), style in zip(models, styles):
        plt.plot(grid, g(grid), color="black" if m_name == mname else "gray", ls=style,
                 lw=2.5 if m_name == mname else 1.2, label=m_name + (" (accepted)" if m_name == mname else ""))
    plt.plot(xa, pred, "ks", mfc="white", ms=11, label=f"Prediction at X={xa:g}")
    plt.xlabel("X: Age (years)")
    plt.ylabel("Y: Price (lakh PKR)")
    plt.title("All models compared")
    plt.legend(fontsize=8)
    finish_graph("t3_models.png")


# ================= MAIN =================
def main():
    global OUT
    title("USED CAR PRICE ANALYZER")
    make, model, year, car = choose_car(load_data())
    name = f"{make} {model} {year}"
    pop = car[car.Make_Year == year].Price
    OUT = os.path.join(SAVE_DIR, "results_" + "".join(c if c.isalnum() else "_" for c in name))
    os.makedirs(OUT, exist_ok=True)
    print(f"\nSelected: {name}  ({len(pop)} listings)")
    x, n, xbar, s, sk = get_sample(pop)
    estimate(x, n, xbar, s, sk, name)
    hypothesis(n, xbar, s, sk, name)
    regression(car, f"{make} {model}")
    print(f"\nDone. All graphs are saved in: {OUT}")


if __name__ == "__main__":
    main()
