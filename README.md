# Used Car Price Analyzer

![App screenshot](screenshot.png)

Probability & Statistics (CLO 3) project by Muhammad Malahim Bhatti. Built with Python, Tkinter, pandas, SciPy and Matplotlib.

Choose a car make, model and year from 72,655 Pakistani used car listings, then:

1. Estimation: random sample (or your own n, mean, SD), Z or t interval for the mean, Chi-square interval for variance and SD
2. Hypothesis testing: mean and SD, with decision rule, p-value, graphs and conclusion
3. Correlation and regression: scatter diagram, r, six models, range check and best model by standard deviation

The coefficient of skewness is reported with each mean and standard deviation of data.

Every step prints its formula, values and a comment.

## Run

    pip install pandas numpy scipy matplotlib
    python car_price_gui.py         # window version
    python car_price_analyzer.py    # terminal version

In the terminal version, press Enter to accept a value shown in [brackets]. Close each graph window to continue.
Graphs are also saved in a `results_<car>` folder.

## Build a Windows .exe

Put `used_cars_pakistan.csv` in the folder and double-click `build_exe.bat`.
The program is created at `dist/CarPriceAnalyzer.exe`.

## Data

[used_cars_pakistan.csv](https://huggingface.co/datasets/inria-soda/carte-benchmark/raw/89bf4c3a08f93ee7bf22c9c6c23e78ffbd2d3e8d/data_raw/used_cars_pakistan.csv)
(download it into this folder). Model years run up to 2021 and prices are asking prices, so results do not describe today's market.
