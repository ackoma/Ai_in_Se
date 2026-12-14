from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import uuid
import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_BUNDLE_PATH = BASE_DIR / "models" / "best_stockout_model.joblib"
APP_DIR = BASE_DIR / "app"

import sys

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.models_lib import (  # noqa: F401
    NumpyLogisticRegression,
    NumpyMLPClassifier,
    NumpyPrototypeClassifier,
)

BUNDLE = joblib.load(MODEL_BUNDLE_PATH)
MODEL = BUNDLE["model"]
FEATURE_COLS = BUNDLE["feature_cols"]

# Simple demo users & active session tokens
USERS = {
    "manager": "stock123",
    "staff": "view123",
}
SESSIONS = {}
ALERTS_HISTORY = []
LOCK = threading.Lock()


def build_feature_vector(payload: dict) -> np.ndarray:
    """Map user input fields onto the exact processed feature columns expected by the model."""
    row = {col: 0.0 for col in FEATURE_COLS}

    numeric_mappings = {
        "Inventory Level": float(payload.get("inventory_level", 100.0)),
        "Units Sold": float(payload.get("units_sold", 20.0)),
        "Units Ordered": float(payload.get("units_ordered", 0.0)),
        "Demand Forecast": float(payload.get("demand_forecast", 25.0)),
        "Price": float(payload.get("price", 50.0)),
        "Discount": float(payload.get("discount", 0.0)),
        "Competitor Pricing": float(payload.get("competitor_pricing", 50.0)),
        "Month": float(payload.get("month", datetime.now().month)),
        "DayOfWeek": float(payload.get("day_of_week", datetime.now().weekday())),
    }

    for col, val in numeric_mappings.items():
        if col in row:
            row[col] = val

    # Handle one-hot encoded categorical columns if present in feature set
    category = str(payload.get("category", "")).strip()
    region = str(payload.get("region", "")).strip()
    weather = str(payload.get("weather_condition", "")).strip()
    seasonality = str(payload.get("seasonality", "")).strip()
    holiday_promo = int(payload.get("holiday_promotion", 0))

    if "Holiday/Promotion" in row:
        row["Holiday/Promotion"] = float(holiday_promo)

    for prefix, val in [
        ("Category_", category),
        ("Region_", region),
        ("Weather Condition_", weather),
        ("Seasonality_", seasonality),
    ]:
        col_name = f"{prefix}{val}"
        if col_name in row:
            row[col_name] = 1.0

    return np.array([[row[col] for col in FEATURE_COLS]], dtype=np.float64)


def apply_business_rules(prob_risk: float, inventory_level: float, units_sold: float, demand_forecast: float) -> dict:
    """Workflow & business rules layer on top of ML probability."""
    safe_sales = max(units_sold, 1.0)
    est_days_cover = round(inventory_level / safe_sales, 2)

    # target 5 days of cover + buffer for demand forecast
    recommended_order_qty = max(0, int(round((demand_forecast * 5.0) - inventory_level)))

    if prob_risk >= 0.75 or est_days_cover <= 1.5:
        severity = "CRITICAL"
        action = f"Urgent reorder recommended: order ~{recommended_order_qty} units immediately."
    elif prob_risk >= 0.50 or est_days_cover <= 2.5:
        severity = "WARNING"
        action = f"Schedule replenishment soon: suggested order ~{recommended_order_qty} units."
    else:
        severity = "NORMAL"
        action = "Stock levels healthy; monitor daily sales."

    return {
        "estimated_days_of_cover": est_days_cover,
        "severity": severity,
        "recommended_order_qty": recommended_order_qty,
        "action": action,
    }


class StockoutAPIHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, data: dict):
        body = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path: Path, content_type: str):
        if not file_path.exists():
            self._send_json(404, {"error": "File not found"})
            return
        content = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _read_json(self) -> dict:
        length_raw = self.headers.get("Content-Length", "0")
        try:
            length = int(length_raw)
        except ValueError:
            raise ValueError("Invalid Content-Length header.")
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Request body must be a JSON object.")
        return parsed

    def _is_authenticated(self) -> tuple[bool, str | None]:
        token = self.headers.get("Authorization", "").replace("Bearer ", "").strip()
        user = SESSIONS.get(token)
        return (user is not None, user)

    def do_OPTIONS(self):
        self._send_json(200, {"ok": True})

    def do_GET(self):
        if self.path in ("/", "/input"):
            self._send_file(APP_DIR / "input_ui.html", "text/html; charset=utf-8")
        elif self.path == "/results":
            self._send_file(APP_DIR / "results_ui.html", "text/html; charset=utf-8")
        elif self.path == "/api/alerts":
            ok, _ = self._is_authenticated()
            if not ok:
                self._send_json(401, {"error": "Unauthorized. Please log in first."})
                return
            with LOCK:
                self._send_json(200, {"alerts": list(reversed(ALERTS_HISTORY))})
        else:
            self._send_json(404, {"error": "Endpoint not found"})

    def do_POST(self):
        if self.path == "/api/login":
            try:
                data = self._read_json()
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(400, {"error": f"Invalid JSON payload: {exc}"})
                return

            username = str(data.get("username", "")).strip()
            password = str(data.get("password", "")).strip()
            if USERS.get(username) == password:
                token = str(uuid.uuid4())
                with LOCK:
                    SESSIONS[token] = username
                self._send_json(200, {"token": token, "username": username})
            else:
                self._send_json(401, {"error": "Invalid username or password"})
            return

        if self.path == "/api/predict":
            ok, username = self._is_authenticated()
            if not ok:
                self._send_json(401, {"error": "Unauthorized. Please log in first."})
                return

            try:
                data = self._read_json()
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(400, {"error": f"Invalid JSON payload: {exc}"})
                return

            try:
                inv = float(data["inventory_level"])
                sold = float(data["units_sold"])
                demand = float(data.get("demand_forecast", sold))
                if not (np.isfinite(inv) and np.isfinite(sold) and np.isfinite(demand)):
                    self._send_json(400, {"error": "Numeric fields must be finite numbers."})
                    return
                if inv < 0 or sold < 0 or demand < 0:
                    self._send_json(400, {"error": "Inventory, units sold, and demand must be non-negative."})
                    return
            except (KeyError, TypeError, ValueError):
                self._send_json(400, {"error": "Missing or invalid numeric fields (inventory_level, units_sold)."})
                return

            x_vec = build_feature_vector(data)
            prob_risk = float(MODEL.predict_proba(x_vec)[0, 1])
            pred_label = int(prob_risk >= 0.5)
            rules = apply_business_rules(prob_risk, inv, sold, demand)

            record = {
                "id": str(uuid.uuid4())[:8],
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "submitted_by": username,
                "product_id": str(data.get("product_id", "SKU-UNKNOWN")).strip() or "SKU-UNKNOWN",
                "category": str(data.get("category", "General")).strip() or "General",
                "inventory_level": inv,
                "units_sold": sold,
                "stockout_risk_prediction": pred_label,
                "stockout_probability": round(prob_risk, 4),
                **rules,
            }

            with LOCK:
                ALERTS_HISTORY.append(record)

            self._send_json(200, record)
            return

        self._send_json(404, {"error": "Endpoint not found"})
        
def run_server(host="127.0.0.1", port=8000):
    server = ThreadingHTTPServer((host, port), StockoutAPIHandler)
    print(f"Stockout Alerter API & UI running at http://{host}:{port}")
    print("Input UI:   http://127.0.0.1:8000/input")
    print("Results UI: http://127.0.0.1:8000/results")
    print("Demo login: manager / stock123")
    server.serve_forever()


if __name__ == "__main__":
    run_server()