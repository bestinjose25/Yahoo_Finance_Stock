import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier, plot_tree

try:
    import yfinance as yf
except ImportError:  # pragma: no cover - exercised only when dependency is absent.
    yf = None


BASE_DIR = Path(__file__).resolve().parent
STATIC_GENERATED = BASE_DIR / "static" / "generated"
PRESENTATION_PATH = BASE_DIR / "stock_decision_tree_presentation.tex"

app = Flask(__name__)


def compute_rsi(close_prices, period=14):
    delta = close_prices.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    relative_strength = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + relative_strength))


def build_feature_frame(raw_prices):
    data = raw_prices.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.rename(columns=str.title)
    data = data.dropna(subset=["Close"])
    data["Return_1d"] = data["Close"].pct_change()
    data["Sma_10_Ratio"] = data["Close"] / data["Close"].rolling(10).mean() - 1
    data["Sma_20_Ratio"] = data["Close"] / data["Close"].rolling(20).mean() - 1
    data["Volatility_10d"] = data["Return_1d"].rolling(10).std()
    data["Rsi_14"] = compute_rsi(data["Close"], 14)

    ema_12 = data["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = data["Close"].ewm(span=26, adjust=False).mean()
    data["Macd"] = ema_12 - ema_26

    next_week_return = data["Close"].shift(-5) / data["Close"] - 1
    data["Target"] = (next_week_return > 0).astype(int)
    data["Target_Label"] = data["Target"].map({1: "UP", 0: "DOWN"})

    feature_columns = [
        "Return_1d",
        "Sma_10_Ratio",
        "Sma_20_Ratio",
        "Volatility_10d",
        "Rsi_14",
        "Macd",
    ]
    model_data = data.dropna(subset=feature_columns + ["Target"]).iloc[:-5].copy()
    return model_data, feature_columns


def download_prices(symbol):
    if yf is None:
        raise RuntimeError(
            "The yfinance package is not installed. Run: python3 -m pip install -r requirements.txt"
        )

    prices = yf.download(
        symbol,
        period="1y", #one year
        interval="1d", #one day
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if prices.empty:
        raise ValueError(f"No Yahoo Finance data was returned for symbol '{symbol}'.")
    return prices


def metrics_for_split(model, x_values, y_values):
    predictions = model.predict(x_values)
    report = classification_report(
        y_values,
        predictions,
        labels=[0, 1],
        target_names=["DOWN", "UP"],
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_values, predictions, labels=[0, 1])
    return {
        "accuracy": accuracy_score(y_values, predictions),
        "down_precision": report["DOWN"]["precision"],
        "down_recall": report["DOWN"]["recall"],
        "up_precision": report["UP"]["precision"],
        "up_recall": report["UP"]["recall"],
        "confusion_matrix": matrix.tolist(),
    }


def train_and_evaluate(symbol):
    raw_prices = download_prices(symbol)
    model_data, feature_columns = build_feature_frame(raw_prices)
    if len(model_data) < 80:
        raise ValueError("Not enough usable rows after feature engineering to train a model.")

    split_index = int(len(model_data) * 0.70)
    train_data = model_data.iloc[:split_index]
    test_data = model_data.iloc[split_index:]

    x_train = train_data[feature_columns]
    y_train = train_data["Target"]
    x_test = test_data[feature_columns]
    y_test = test_data["Target"]

    model = DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=8,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(x_train, y_train)

    tree_filename = f"{symbol.lower()}_decision_tree.png"
    tree_path = STATIC_GENERATED / tree_filename
    plot_decision_tree(model, feature_columns, tree_path, symbol)

    train_metrics = metrics_for_split(model, x_train, y_train)
    test_metrics = metrics_for_split(model, x_test, y_test)

    recent_rows = model_data[["Close", "Target_Label"] + feature_columns].tail(8).round(4)
    recent_rows = recent_rows.reset_index().rename(columns={"index": "Date"})
    recent_rows["Date"] = recent_rows["Date"].dt.strftime("%Y-%m-%d")

    result = {
        "symbol": symbol,
        "rows": len(model_data),
        "start_date": model_data.index.min().strftime("%Y-%m-%d"),
        "end_date": model_data.index.max().strftime("%Y-%m-%d"),
        "train_rows": len(train_data),
        "test_rows": len(test_data),
        "features": feature_columns,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "tree_image": f"generated/{tree_filename}",
        "recent_rows": recent_rows.to_dict(orient="records"),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    write_beamer_presentation(result)
    return result


def plot_decision_tree(model, feature_columns, output_path, symbol):
    STATIC_GENERATED.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(18, 9))
    plot_tree(
        model,
        feature_names=feature_columns,
        class_names=["DOWN", "UP"],
        filled=True,
        rounded=True,
        impurity=False,
        proportion=True,
        fontsize=9,
    )
    plt.title(f"{symbol} next-week direction decision tree")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def latex_escape(value):
    return str(value).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write_beamer_presentation(result):
    train = result["train_metrics"]
    test = result["test_metrics"]
    tex = rf"""\documentclass[aspectratio=169]{{beamer}}
\usetheme{{Madrid}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}

\title{{Decision Tree Forecast for {latex_escape(result["symbol"])}}}
\subtitle{{Yahoo Finance end-of-day data, one-year lookback}}
\author{{Generated by the Flask stock classifier}}
\date{{{latex_escape(result["generated_at"])}}}

\begin{{document}}

\begin{{frame}}
  \titlepage
\end{{frame}}

\begin{{frame}}{{Workflow and Features}}
  \begin{{itemize}}
    \item Download adjusted daily prices from Yahoo Finance for the previous year.
    \item Label each row as UP when the closing price is higher five trading days later; otherwise DOWN.
    \item Train chronologically: first 70\% of rows for fitting, final 30\% as a holdout set.
    \item Features: {", ".join(latex_escape(feature) for feature in result["features"])}.
  \end{{itemize}}
\end{{frame}}

\begin{{frame}}{{Classification Results}}
  \begin{{table}}
    \centering
    \begin{{tabular}}{{lrrrrr}}
      \toprule
      Split & Accuracy & DOWN Prec. & DOWN Rec. & UP Prec. & UP Rec. \\
      \midrule
      Train & {train["accuracy"]:.3f} & {train["down_precision"]:.3f} & {train["down_recall"]:.3f} & {train["up_precision"]:.3f} & {train["up_recall"]:.3f} \\
      Holdout & {test["accuracy"]:.3f} & {test["down_precision"]:.3f} & {test["down_recall"]:.3f} & {test["up_precision"]:.3f} & {test["up_recall"]:.3f} \\
      \bottomrule
    \end{{tabular}}
  \end{{table}}
  \vspace{{0.2cm}}
  Dataset: {result["rows"]} modeled rows from {result["start_date"]} to {result["end_date"]}.
\end{{frame}}

\begin{{frame}}{{Learned Decision Tree}}
  \centering
  \includegraphics[width=0.95\linewidth]{{static/{result["tree_image"]}}}
\end{{frame}}

\end{{document}}
"""
    PRESENTATION_PATH.write_text(tex, encoding="utf-8")


@app.route("/", methods=["GET", "POST"])
def index():
    symbol = request.form.get("symbol", "TSLA").strip().upper()
    result = None
    error = None

    if request.method == "POST":
        if not symbol.replace(".", "").replace("-", "").isalnum():
            error = "Please enter a valid ticker symbol, for example TSLA or AAPL."
        else:
            try:
                result = train_and_evaluate(symbol)
            except Exception as exc:
                error = str(exc)

    return render_template(
        "index.html",
        symbol=symbol,
        result=result,
        error=error,
        presentation_file=PRESENTATION_PATH.name,
    )


if __name__ == "__main__":
    app.run(debug=True)
