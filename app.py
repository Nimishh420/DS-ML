import argparse
import csv
import json
import math
import statistics
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "delivery_time.csv"
PAGE_FILE = BASE_DIR / "index.html"

MODEL_SPECS = {
    "linear": {
        "label": "Linear",
        "x_transform": lambda value: value,
        "y_transform": lambda value: value,
        "y_inverse": lambda value: value,
    },
    "log_x": {
        "label": "Log-X",
        "x_transform": math.log,
        "y_transform": lambda value: value,
        "y_inverse": lambda value: value,
    },
    "sqrt_x": {
        "label": "Sqrt-X",
        "x_transform": math.sqrt,
        "y_transform": lambda value: value,
        "y_inverse": lambda value: value,
    },
    "inverse_x": {
        "label": "Inverse-X",
        "x_transform": lambda value: 1 / value,
        "y_transform": lambda value: value,
        "y_inverse": lambda value: value,
    },
    "log_log": {
        "label": "Log-Log",
        "x_transform": math.log,
        "y_transform": math.log,
        "y_inverse": math.exp,
    },
}


def load_rows(path=DATA_FILE):
    with path.open("r", encoding="utf-8-sig", newline="") as dataset_file:
        reader = csv.DictReader(dataset_file)
        expected = {"Sorting_Time", "Delivery_Time"}
        if reader.fieldnames is None or not expected.issubset(reader.fieldnames):
            raise ValueError("CSV must contain Sorting_Time and Delivery_Time columns.")

        rows = []
        for line_number, row in enumerate(reader, start=2):
            try:
                sorting_time = float(row["Sorting_Time"])
                delivery_time = float(row["Delivery_Time"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid numeric value on CSV line {line_number}.") from error
            if not math.isfinite(sorting_time) or not math.isfinite(delivery_time):
                raise ValueError(f"Non-finite value on CSV line {line_number}.")
            rows.append((sorting_time, delivery_time))

    if len(rows) < 3:
        raise ValueError("At least three complete observations are required.")
    if any(x <= 0 or y <= 0 for x, y in rows):
        raise ValueError("Sorting_Time and Delivery_Time values must be positive.")
    return rows


def fit_model(rows, model_key):
    spec = MODEL_SPECS[model_key]
    transformed_x = [spec["x_transform"](x) for x, _ in rows]
    transformed_y = [spec["y_transform"](y) for _, y in rows]
    mean_x = statistics.mean(transformed_x)
    mean_y = statistics.mean(transformed_y)
    variance_x = sum((x - mean_x) ** 2 for x in transformed_x)
    if variance_x == 0:
        raise ValueError("Sorting_Time must contain more than one distinct value.")
    slope = sum(
        (x - mean_x) * (y - mean_y)
        for x, y in zip(transformed_x, transformed_y)
    ) / variance_x
    return mean_y - slope * mean_x, slope


def predict_value(sorting_time, model_key, coefficients):
    if not math.isfinite(sorting_time) or sorting_time <= 0:
        raise ValueError("Sorting time must be a positive finite number.")
    spec = MODEL_SPECS[model_key]
    intercept, slope = coefficients
    prediction = spec["y_inverse"](
        intercept + slope * spec["x_transform"](sorting_time)
    )
    if not math.isfinite(prediction):
        raise ValueError("The model could not produce a finite prediction.")
    return prediction


def leave_one_out_rmse(rows, model_key):
    errors = []
    for index, (sorting_time, actual) in enumerate(rows):
        training_rows = rows[:index] + rows[index + 1 :]
        coefficients = fit_model(training_rows, model_key)
        estimate = predict_value(sorting_time, model_key, coefficients)
        errors.append((estimate - actual) ** 2)
    return math.sqrt(statistics.mean(errors))


def percentile(values, proportion):
    ordered = sorted(values)
    position = (len(ordered) - 1) * proportion
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def skewness(values):
    deviation = statistics.pstdev(values)
    if deviation == 0:
        return 0.0
    mean = statistics.mean(values)
    return statistics.mean((value - mean) ** 3 for value in values) / deviation**3


def iqr_outlier_count(values):
    lower_quartile = percentile(values, 0.25)
    upper_quartile = percentile(values, 0.75)
    spread = upper_quartile - lower_quartile
    lower_fence = lower_quartile - 1.5 * spread
    upper_fence = upper_quartile + 1.5 * spread
    return sum(value < lower_fence or value > upper_fence for value in values)


def build_analysis(rows):
    model_scores = [
        {
            "key": key,
            "label": spec["label"],
            "cv_rmse": leave_one_out_rmse(rows, key),
        }
        for key, spec in MODEL_SPECS.items()
    ]
    model_scores.sort(key=lambda result: result["cv_rmse"])
    selected_key = model_scores[0]["key"]
    coefficients = fit_model(rows, selected_key)
    actual = [y for _, y in rows]
    fitted = [
        predict_value(x, selected_key, coefficients)
        for x, _ in rows
    ]
    residual_sum_squares = sum((y - estimate) ** 2 for y, estimate in zip(actual, fitted))
    total_sum_squares = sum((y - statistics.mean(actual)) ** 2 for y in actual)
    model_scores[0]["selected"] = True
    for result in model_scores[1:]:
        result["selected"] = False

    x_values = [x for x, _ in rows]
    y_values = [y for _, y in rows]
    x_min, x_max = min(x_values), max(x_values)
    line = []
    for step in range(41):
        x = x_min + (x_max - x_min) * step / 40
        line.append(
            {"x": x, "y": predict_value(x, selected_key, coefficients)}
        )

    intercept, slope = coefficients
    if selected_key == "log_log":
        equation = f"Delivery = {math.exp(intercept):.3f} * Sorting Time^{slope:.3f}"
    elif selected_key == "log_x":
        equation = f"Delivery = {intercept:.3f} + {slope:.3f} * ln(Sorting Time)"
    elif selected_key == "sqrt_x":
        equation = f"Delivery = {intercept:.3f} + {slope:.3f} * sqrt(Sorting Time)"
    elif selected_key == "inverse_x":
        equation = f"Delivery = {intercept:.3f} + {slope:.3f} / Sorting Time"
    else:
        equation = f"Delivery = {intercept:.3f} + {slope:.3f} * Sorting Time"

    return {
        "dataset": {
            "rows": len(rows),
            "x_mean": statistics.mean(x_values),
            "y_mean": statistics.mean(y_values),
            "x_min": x_min,
            "x_max": x_max,
            "y_min": min(y_values),
            "y_max": max(y_values),
            "correlation": statistics.correlation(x_values, y_values),
            "x_skew": skewness(x_values),
            "y_skew": skewness(y_values),
            "x_outliers": iqr_outlier_count(x_values),
            "y_outliers": iqr_outlier_count(y_values),
        },
        "points": [{"x": x, "y": y} for x, y in rows],
        "line": line,
        "models": model_scores,
        "model": {
            "key": selected_key,
            "label": MODEL_SPECS[selected_key]["label"],
            "intercept": intercept,
            "slope": slope,
            "equation": equation,
            "rmse": math.sqrt(residual_sum_squares / len(rows)),
            "r2": 1 - residual_sum_squares / total_sum_squares,
            "cv_rmse": model_scores[0]["cv_rmse"],
        },
    }


ROWS = load_rows()
ANALYSIS = build_analysis(ROWS)
COEFFICIENTS = fit_model(ROWS, ANALYSIS["model"]["key"])


class DashboardHandler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        request_path = urlparse(self.path).path
        if request_path == "/":
            body = PAGE_FILE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif request_path == "/api/analysis":
            self.send_json(200, ANALYSIS)
        else:
            self.send_json(404, {"error": "Not found."})

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            self.send_json(404, {"error": "Not found."})
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > 4096:
                raise ValueError("Request body must be between 1 and 4096 bytes.")
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            value = payload.get("sorting_time") if isinstance(payload, dict) else None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("sorting_time must be a number.")
            prediction = predict_value(
                float(value), ANALYSIS["model"]["key"], COEFFICIENTS
            )
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
            self.send_json(400, {"error": str(error)})
            return

        self.send_json(
            200,
            {
                "sorting_time": float(value),
                "delivery_time": prediction,
                "model": ANALYSIS["model"]["label"],
            },
        )

    def log_message(self, format_string, *args):
        print(f"{self.address_string()} - {format_string % args}")


def main():
    parser = argparse.ArgumentParser(description="Delivery-time regression dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"Dashboard running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
