from flask import Flask, render_template, request, redirect, url_for, flash, session, Response, jsonify, make_response
import sqlite3
import csv
import io
import json
import math
import os
import re
import shutil
from functools import wraps
from random import SystemRandom
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime

try:
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBRegressor = None
    XGBOOST_AVAILABLE = False


app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "cybercrime_secret_key_dev")

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DB_NAME = os.path.join(APP_DIR, "users.db")
APP_STORAGE_DIR = os.path.join(
    os.environ.get("LOCALAPPDATA", APP_DIR),
    "Cyber Crimes Forecasting"
)
APPDATA_DB_NAME = os.path.join(APP_STORAGE_DIR, "users.db")


def can_write_database(db_path):
    try:
        db_dir = os.path.dirname(db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

        conn = sqlite3.connect(db_path, timeout=5)
        cursor = conn.cursor()
        cursor.execute("CREATE TABLE IF NOT EXISTS __db_write_test (id INTEGER)")
        cursor.execute("DROP TABLE __db_write_test")
        conn.commit()
        conn.close()
        return True
    except sqlite3.Error:
        return False


def resolve_database_path():
    configured_path = str(os.environ.get("CYBERCRIME_DB_PATH", "")).strip()
    if configured_path:
        return configured_path

    if can_write_database(APPDATA_DB_NAME):
        return APPDATA_DB_NAME

    return PROJECT_DB_NAME


DB_NAME = resolve_database_path()
MAX_PREDICTION_YEARS_AHEAD = 4


def ensure_local_database_path():
    if os.path.exists(DB_NAME):
        return

    source_candidates = [PROJECT_DB_NAME, APPDATA_DB_NAME]

    for source_path in source_candidates:
        if source_path != DB_NAME and os.path.exists(source_path):
            db_dir = os.path.dirname(DB_NAME)
            if db_dir:
                os.makedirs(db_dir, exist_ok=True)
            shutil.copy2(source_path, DB_NAME)
            return


ensure_local_database_path()


def get_db_connection():
    conn = sqlite3.connect(DB_NAME, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash("Please login first!")
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function


def normalize_text(value):
    return str(value).strip()


def safe_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def parse_optional_non_negative_int(value):
    cleaned_value = normalize_text(value).replace(',', '')

    if not cleaned_value:
        return None

    try:
        parsed_value = int(float(cleaned_value))
    except ValueError:
        return None

    return max(0, parsed_value)


def format_status(status):
    allowed = ["Open", "Under Investigation", "Resolved", "Pending"]
    status = normalize_text(status)
    return status if status in allowed else "Pending"


def get_current_timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_current_date():
    return datetime.now().strftime("%Y-%m-%d")


def get_current_year():
    return datetime.now().year


def get_prediction_year_limit():
    latest_historical_year = get_latest_historical_year()
    if latest_historical_year is None:
        return get_current_year() + MAX_PREDICTION_YEARS_AHEAD
    return latest_historical_year + MAX_PREDICTION_YEARS_AHEAD


def build_recommendation_text(risk_level, crime_type, state, predicted_year):
    if risk_level == "High":
        return f"Increase monitoring and preventive controls for {crime_type} in {state} before {predicted_year}."
    if risk_level == "Moderate":
        return f"Keep regular monitoring and preventive checks for {crime_type} in {state} before {predicted_year}."
    return f"Maintain current controls for {crime_type} in {state} for {predicted_year}."

def get_demo_dataset():
    rng = SystemRandom()
    current_year = datetime.now().year
    start_year = current_year - 4
    dataset_templates = [
        ("Phishing", "Uttar Pradesh", 70, 14, 240000000, 95000000),
        ("Hacking", "Delhi", 52, 11, 33000000, 28500000),
        ("Identity Theft", "Maharashtra", 46, 12, 128000000, 98000000),
        ("Online Fraud", "Karnataka", 60, 15, 71000000, 52000000),
        ("Ransomware", "Tamil Nadu", 30, 9, 82000000, 61000000),
        ("Cyber Bullying", "Rajasthan", 34, 8, 81000000, 41000000),
        ("Digital Arrest Fraud", "Gujarat", 22, 13, 72000000, 47000000)
    ]

    dataset = []

    for crime_type, state, base_cases, yearly_growth, base_population, base_internet_users in dataset_templates:
        trend_boost = rng.randint(-6, 10)
        seasonal_shift = rng.randint(-4, 6)

        for index in range(5):
            year = start_year + index
            cases_reported = base_cases + (index * yearly_growth) + trend_boost + rng.randint(-5, 9)
            cases_reported = max(5, cases_reported + seasonal_shift)
            population = max(1000, base_population + (index * rng.randint(150000, 650000)))
            internet_users = max(500, base_internet_users + (index * rng.randint(120000, 550000)))

            if index == 2:
                status = "Resolved"
            elif index == 4:
                status = rng.choice(["Under Investigation", "Escalated", "Pending"])
            else:
                status = rng.choice(["Pending", "Resolved", "Under Investigation"])

            dataset.append((crime_type, year, state, cases_reported, status, population, internet_users))

    return dataset


def ensure_app_meta_table():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS app_meta (
            meta_key TEXT PRIMARY KEY,
            meta_value TEXT
        )
    """)
    conn.commit()
    conn.close()


def get_meta_value(meta_key, default_value=""):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT meta_value FROM app_meta WHERE meta_key = ?", (meta_key,))
    row = cursor.fetchone()
    conn.close()
    return row["meta_value"] if row else default_value


def set_meta_value(meta_key, meta_value):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO app_meta (meta_key, meta_value)
        VALUES (?, ?)
        ON CONFLICT(meta_key) DO UPDATE SET meta_value = excluded.meta_value
    """, (meta_key, str(meta_value)))
    conn.commit()
    conn.close()


def extract_score_year_columns(csv_columns):
    score_year_columns = {}

    for column in csv_columns:
        match = re.fullmatch(r"score_(\d{4})", column.strip().lower())
        if match:
            score_year_columns[int(match.group(1))] = column

    return score_year_columns


def parse_int_from_score(value):
    cleaned_value = normalize_text(value)

    if not cleaned_value:
        return None

    try:
        numeric_value = float(cleaned_value)
    except ValueError:
        return None

    return max(0, int(round(numeric_value * 100)))


def infer_status_from_change(score_change_value):
    cleaned_value = normalize_text(score_change_value).lower()

    if not cleaned_value:
        return "Pending"

    if cleaned_value == "inf":
        return "Under Investigation"

    try:
        score_change = float(cleaned_value)
    except ValueError:
        return "Pending"

    if score_change > 0.15:
        return "Resolved"
    if score_change < 0:
        return "Under Investigation"
    return "Pending"


def normalize_header_key(value):
    cleaned = normalize_text(value).lower()
    return re.sub(r'[^a-z0-9]+', '_', cleaned).strip('_')


COMMON_COLUMN_ALIASES = {
    "crime_type": {
        "crime_type", "crime", "crime_category", "category", "attack_type",
        "incident_type", "cybercrime_type", "offence_type", "offense_type",
        "type", "threat_type"
    },
    "year": {
        "year", "incident_year", "reported_year", "case_year", "report_year"
    },
    "state": {
        "state", "state_name", "location", "region", "country", "country_name",
        "area", "province", "district", "city", "location_name"
    },
    "cases_reported": {
        "cases_reported", "cases", "reported_cases", "total_cases", "case_count",
        "incident_count", "incidents", "count", "number_of_cases", "num_cases",
        "frequency", "value", "total_incidents"
    },
    "status": {
        "status", "case_status", "investigation_status", "resolution_status", "state_of_case"
    },
    "population": {
        "population", "state_population", "region_population", "total_population",
        "citizens", "people", "inhabitants", "population_count"
    },
    "internet_users": {
        "internet_users", "internet_user", "online_users", "active_internet_users",
        "broadband_users", "wireless_users", "digital_users", "connected_users",
        "internet_subscribers"
    },
    "date": {
        "date", "incident_date", "reported_date", "report_date", "timestamp", "time"
    }
}


def find_matching_column(columns, alias_group):
    for column in columns:
        if normalize_header_key(column) in COMMON_COLUMN_ALIASES[alias_group]:
            return column
    return None


def extract_year_from_text(value):
    match = re.search(r'(19|20)\d{2}', normalize_text(value))
    return match.group(0) if match else ""


def parse_uploaded_case_count(value):
    cleaned_value = normalize_text(value).replace(',', '')

    if not cleaned_value:
        return ""

    match = re.search(r'-?\d+(\.\d+)?', cleaned_value)
    if not match:
        return ""

    try:
        return str(max(0, int(round(float(match.group(0))))))
    except ValueError:
        return ""


def infer_tabular_columns(csv_columns):
    return {
        "crime_type": find_matching_column(csv_columns, "crime_type"),
        "year": find_matching_column(csv_columns, "year"),
        "state": find_matching_column(csv_columns, "state"),
        "cases_reported": find_matching_column(csv_columns, "cases_reported"),
        "status": find_matching_column(csv_columns, "status"),
        "population": find_matching_column(csv_columns, "population"),
        "internet_users": find_matching_column(csv_columns, "internet_users"),
        "date": find_matching_column(csv_columns, "date")
    }


def extract_plain_year_columns(csv_columns):
    year_columns = {}

    for column in csv_columns:
        normalized = normalize_header_key(column)
        if re.fullmatch(r'(19|20)\d{2}', normalized):
            year_columns[int(normalized)] = column

    return year_columns


def normalize_from_standard_rows(csv_columns, rows):
    standard_required_columns = ['crime_type', 'year', 'state', 'cases_reported', 'status']

    if all(col in csv_columns for col in standard_required_columns):
        normalized_rows = []

        for row in rows:
            normalized_rows.append({
                "crime_type": normalize_text(row.get('crime_type', '')),
                "year": normalize_text(row.get('year', '')),
                "state": normalize_text(row.get('state', '')),
                "cases_reported": normalize_text(row.get('cases_reported', '')),
                "status": format_status(row.get('status', '')),
                "population": parse_uploaded_case_count(row.get('population', '')),
                "internet_users": parse_uploaded_case_count(row.get('internet_users', ''))
            })

        return normalized_rows, "standard"

    return None


def normalize_from_regulation_rows(csv_columns, rows):
    regulation_required_columns = {'country_name', 'score_change'}
    score_year_columns = extract_score_year_columns(csv_columns)

    if regulation_required_columns.issubset(set(csv_columns)) and score_year_columns:
        normalized_rows = []

        for row in rows:
            country_name = normalize_text(row.get('country_name', ''))
            region = normalize_text(row.get('region', ''))
            income_level = normalize_text(row.get('income_level', ''))
            score_change_value = row.get('score_change', '')

            if not country_name:
                continue

            if income_level:
                crime_type = f"Cyber Regulation Score - {income_level}"
            elif region:
                crime_type = f"Cyber Regulation Score - {region}"
            else:
                crime_type = "Cyber Regulation Score"

            for year, score_column in sorted(score_year_columns.items()):
                cases_reported = parse_int_from_score(row.get(score_column, ''))
                if cases_reported is None:
                    continue

                normalized_rows.append({
                    "crime_type": crime_type,
                    "year": str(year),
                    "state": country_name,
                    "cases_reported": str(cases_reported),
                    "status": infer_status_from_change(score_change_value),
                    "population": "",
                    "internet_users": ""
                })

        return normalized_rows, "regulation_change"

    return None


def normalize_from_inferred_rows(csv_columns, rows):
    inferred = infer_tabular_columns(csv_columns)

    if not inferred["state"] or not inferred["cases_reported"]:
        return None

    normalized_rows = []

    for row in rows:
        state = normalize_text(row.get(inferred["state"], ""))
        cases_reported = parse_uploaded_case_count(row.get(inferred["cases_reported"], ""))

        if not state or cases_reported == "":
            continue

        year = ""
        if inferred["year"]:
            year = normalize_text(row.get(inferred["year"], ""))
        if not year and inferred["date"]:
            year = extract_year_from_text(row.get(inferred["date"], ""))

        crime_type = ""
        if inferred["crime_type"]:
            crime_type = normalize_text(row.get(inferred["crime_type"], ""))
        if not crime_type:
            crime_type = "General Cyber Crime"

        status = "Pending"
        if inferred["status"]:
            status = format_status(row.get(inferred["status"], ""))

        normalized_rows.append({
            "crime_type": crime_type,
            "year": year,
            "state": state,
            "cases_reported": cases_reported,
            "status": status,
            "population": parse_uploaded_case_count(row.get(inferred["population"], "")) if inferred["population"] else "",
            "internet_users": parse_uploaded_case_count(row.get(inferred["internet_users"], "")) if inferred["internet_users"] else ""
        })

    if normalized_rows:
        return normalized_rows, "inferred_tabular"

    return None


def normalize_from_wide_year_rows(csv_columns, rows):
    year_columns = extract_plain_year_columns(csv_columns)

    if not year_columns:
        return None

    inferred = infer_tabular_columns(csv_columns)
    state_column = inferred["state"]

    if not state_column:
        for column in csv_columns:
            normalized = normalize_header_key(column)
            if normalized not in COMMON_COLUMN_ALIASES["crime_type"] and normalized not in COMMON_COLUMN_ALIASES["status"]:
                if normalized not in [normalize_header_key(col) for col in year_columns.values()]:
                    state_column = column
                    break

    if not state_column:
        return None

    normalized_rows = []

    for row in rows:
        state = normalize_text(row.get(state_column, ""))
        if not state:
            continue

        crime_type = "General Cyber Crime"
        if inferred["crime_type"]:
            crime_type = normalize_text(row.get(inferred["crime_type"], "")) or crime_type

        status = "Pending"
        if inferred["status"]:
            status = format_status(row.get(inferred["status"], ""))

        for year, column in sorted(year_columns.items()):
            cases_reported = parse_uploaded_case_count(row.get(column, ""))
            if cases_reported == "":
                continue

            normalized_rows.append({
                "crime_type": crime_type,
                "year": str(year),
                "state": state,
                "cases_reported": cases_reported,
                "status": status,
                "population": parse_uploaded_case_count(row.get(inferred["population"], "")) if inferred["population"] else "",
                "internet_users": parse_uploaded_case_count(row.get(inferred["internet_users"], "")) if inferred["internet_users"] else ""
            })

    if normalized_rows:
        return normalized_rows, "wide_year_table"

    return None


def normalize_uploaded_records_from_rows(rows, fieldnames):
    if not fieldnames:
        raise ValueError("Uploaded file is empty or invalid!")

    csv_columns = [col.strip() for col in fieldnames if col and col.strip()]

    for strategy in (
        normalize_from_standard_rows,
        normalize_from_regulation_rows,
        normalize_from_inferred_rows,
        normalize_from_wide_year_rows,
    ):
        result = strategy(csv_columns, rows)
        if result:
            return result

    raise ValueError(
        "Dataset format not recognized automatically. Supported inputs include standard cybercrime CSVs, "
        "regulation-score files, alias-based tabular datasets, and wide tables with year columns such as 2020, 2021, 2022."
    )


def parse_uploaded_file(file_storage):
    filename = normalize_text(file_storage.filename).lower()
    raw_bytes = file_storage.stream.read()

    if filename.endswith(".json"):
        decoded = raw_bytes.decode("utf-8-sig")
        payload = json.loads(decoded)

        if isinstance(payload, dict):
            for key in ("data", "records", "items", "results"):
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break

        if not isinstance(payload, list):
            raise ValueError("JSON file must contain a list of records or an object with a records/data/items array.")

        rows = [row for row in payload if isinstance(row, dict)]
        if not rows:
            raise ValueError("JSON file does not contain valid object records.")

        fieldnames = list({key for row in rows for key in row.keys()})
        return normalize_uploaded_records_from_rows(rows, fieldnames)

    decoded = raw_bytes.decode("utf-8-sig")
    sample = decoded[:4096]

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except Exception:
        delimiter = ","

    reader = csv.DictReader(io.StringIO(decoded), delimiter=delimiter)
    rows = list(reader)
    return normalize_uploaded_records_from_rows(rows, reader.fieldnames)

def ensure_users_table_columns():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("PRAGMA table_info(users)")
    columns = [row["name"] for row in cursor.fetchall()]

    if "role" not in columns:
        cursor.execute("ALTER TABLE users ADD COLUMN role TEXT DEFAULT 'Analyst'")

    if "created_at" not in columns:
        cursor.execute("ALTER TABLE users ADD COLUMN created_at TEXT")

    cursor.execute("""
        UPDATE users
        SET role = 'Analyst'
        WHERE role IS NULL OR TRIM(role) = ''
    """)

    cursor.execute("""
        UPDATE users
        SET created_at = ?
        WHERE created_at IS NULL OR TRIM(created_at) = ''
    """, (get_current_timestamp(),))

    conn.commit()
    conn.close()


def ensure_predictions_table_columns():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("PRAGMA table_info(predictions)")
    columns = [row["name"] for row in cursor.fetchall()]

    if "model_used" not in columns:
        cursor.execute("ALTER TABLE predictions ADD COLUMN model_used TEXT DEFAULT 'Historical Trend Logic'")

    if "mae" not in columns:
        cursor.execute("ALTER TABLE predictions ADD COLUMN mae REAL")

    if "mse" not in columns:
        cursor.execute("ALTER TABLE predictions ADD COLUMN mse REAL")

    if "rmse" not in columns:
        cursor.execute("ALTER TABLE predictions ADD COLUMN rmse REAL")

    if "r2_score" not in columns:
        cursor.execute("ALTER TABLE predictions ADD COLUMN r2_score REAL")

    if "created_at" not in columns:
        cursor.execute("ALTER TABLE predictions ADD COLUMN created_at TEXT")

    cursor.execute("""
        UPDATE predictions
        SET created_at = ?
        WHERE created_at IS NULL OR TRIM(created_at) = ''
    """, (get_current_timestamp(),))

    conn.commit()
    conn.close()


def ensure_cybercrime_table_columns():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("PRAGMA table_info(cybercrime_data)")
    columns = [row["name"] for row in cursor.fetchall()]

    if "population" not in columns:
        cursor.execute("ALTER TABLE cybercrime_data ADD COLUMN population INTEGER")

    if "internet_users" not in columns:
        cursor.execute("ALTER TABLE cybercrime_data ADD COLUMN internet_users INTEGER")

    conn.commit()
    conn.close()


def get_prediction_table_columns():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(predictions)")
    columns = [row["name"] for row in cursor.fetchall()]
    conn.close()
    return columns


def get_cybercrime_table_columns():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(cybercrime_data)")
    columns = [row["name"] for row in cursor.fetchall()]
    conn.close()
    return columns


def save_prediction_record(cursor, crime_type, state, previous_year, previous_cases, predicted_year, predicted_cases, model_used, mae, mse, rmse, r2_val, prediction_columns=None):
    if prediction_columns is None:
        prediction_columns = get_prediction_table_columns()

    if all(col in prediction_columns for col in ["model_used", "mae", "mse", "rmse", "r2_score", "created_at"]):
        cursor.execute("""
            INSERT INTO predictions (
                crime_type, state, previous_year, previous_cases,
                predicted_year, predicted_cases, model_used,
                mae, mse, rmse, r2_score, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            crime_type,
            state,
            previous_year,
            previous_cases,
            predicted_year,
            predicted_cases,
            model_used,
            mae,
            mse,
            rmse,
            r2_val,
            get_current_timestamp()
        ))
    else:
        cursor.execute("""
            INSERT INTO predictions (
                crime_type, state, previous_year, previous_cases,
                predicted_year, predicted_cases
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            crime_type,
            state,
            previous_year,
            previous_cases,
            predicted_year,
            predicted_cases
        ))

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password TEXT NOT NULL,
            role TEXT DEFAULT 'Analyst',
            created_at TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS cybercrime_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            crime_type TEXT NOT NULL,
            year INTEGER NOT NULL,
            state TEXT NOT NULL,
            cases_reported INTEGER NOT NULL,
            status TEXT NOT NULL,
            population INTEGER,
            internet_users INTEGER
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            crime_type TEXT NOT NULL,
            state TEXT NOT NULL,
            previous_year INTEGER NOT NULL,
            previous_cases INTEGER NOT NULL,
            predicted_year INTEGER NOT NULL,
            predicted_cases INTEGER NOT NULL,
            model_used TEXT DEFAULT 'Historical Trend Logic',
            mae REAL,
            mse REAL,
            rmse REAL,
            r2_score REAL,
            created_at TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS app_meta (
            meta_key TEXT PRIMARY KEY,
            meta_value TEXT
        )
    """)

    conn.commit()
    conn.close()

    ensure_users_table_columns()
    ensure_predictions_table_columns()
    ensure_cybercrime_table_columns()
    ensure_app_meta_table()

def fetch_all_training_rows():
    columns = get_cybercrime_table_columns()
    select_fields = ["crime_type", "state", "year", "cases_reported"]
    latest_historical_year = get_latest_historical_year()

    if "population" in columns:
        select_fields.append("population")

    if "internet_users" in columns:
        select_fields.append("internet_users")

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT {}
        FROM cybercrime_data
        WHERE year <= ?
        ORDER BY year ASC, id ASC
    """.format(", ".join(select_fields)), (latest_historical_year or get_current_year(),))
    rows = cursor.fetchall()
    conn.close()
    return rows


def build_prediction_history_lookup(rows):
    grouped_rows = {}

    for row in rows:
        crime_type = normalize_text(row["crime_type"])
        state = normalize_text(row["state"])
        key = (crime_type.lower(), state.lower())

        if key not in grouped_rows:
            grouped_rows[key] = {
                "crime_type": crime_type,
                "state": state,
                "history_rows": []
            }

        grouped_rows[key]["history_rows"].append({
            "year": safe_int(row["year"]),
            "cases_reported": safe_int(row["cases_reported"])
        })

    for entry in grouped_rows.values():
        entry["history_rows"].sort(key=lambda item: (item["year"], item["cases_reported"]))

    return [
        grouped_rows[key]
        for key in sorted(grouped_rows.keys(), key=lambda item: (item[0], item[1]))
    ]


def get_distinct_crime_types_and_states():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT DISTINCT crime_type FROM cybercrime_data ORDER BY crime_type ASC")
    crime_types = [row["crime_type"] for row in cursor.fetchall()]

    cursor.execute("SELECT DISTINCT state FROM cybercrime_data ORDER BY state ASC")
    states = [row["state"] for row in cursor.fetchall()]

    conn.close()
    return crime_types, states


def get_history_for_selection(crime_type, state):
    columns = get_cybercrime_table_columns()
    select_fields = ["year", "cases_reported"]
    latest_historical_year = get_latest_historical_year()

    if "population" in columns:
        select_fields.append("population")

    if "internet_users" in columns:
        select_fields.append("internet_users")

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT {}
        FROM cybercrime_data
        WHERE LOWER(TRIM(crime_type)) = LOWER(TRIM(?))
          AND LOWER(TRIM(state)) = LOWER(TRIM(?))
          AND year <= ?
        ORDER BY year ASC, id ASC
    """.format(", ".join(select_fields)), (crime_type, state, latest_historical_year or get_current_year()))
    rows = cursor.fetchall()
    conn.close()
    return rows


def calculate_prediction_from_history(history_rows, predicted_year):
    if not history_rows:
        return None

    years = [int(row["year"]) for row in history_rows]
    cases = [int(row["cases_reported"]) for row in history_rows]

    latest_year = years[-1]
    latest_cases = cases[-1]

    if len(history_rows) == 1:
        year_gap = predicted_year - latest_year
        predicted_cases = latest_cases + (year_gap * 10)
        return max(0, int(round(predicted_cases)))

    n = len(years)
    x_mean = sum(years) / n
    y_mean = sum(cases) / n

    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(years, cases))
    denominator = sum((x - x_mean) ** 2 for x in years)

    if denominator == 0:
        year_gap = predicted_year - latest_year
        predicted_cases = latest_cases + (year_gap * 10)
        return max(0, int(round(predicted_cases)))

    slope = numerator / denominator
    intercept = y_mean - (slope * x_mean)
    predicted_cases = intercept + (slope * predicted_year)

    return max(0, int(round(predicted_cases)))


def build_model_feature_vector(crime_type_map, state_map, crime_key, state_key, year):
    return [
        crime_type_map[crime_key],
        state_map[state_key],
        safe_int(year)
    ]


def build_encoded_dataset(rows):
    if not rows or len(rows) < 3:
        return None

    crime_types = sorted(list(set(normalize_text(row["crime_type"]).lower() for row in rows)))
    states = sorted(list(set(normalize_text(row["state"]).lower() for row in rows)))

    crime_type_map = {crime: idx for idx, crime in enumerate(crime_types)}
    state_map = {state: idx for idx, state in enumerate(states)}

    X = []
    y = []

    for row in rows:
        crime_key = normalize_text(row["crime_type"]).lower()
        state_key = normalize_text(row["state"]).lower()
        year = safe_int(row["year"])
        cases_reported = safe_int(row["cases_reported"])

        if crime_key not in crime_type_map or state_key not in state_map:
            continue

        X.append(build_model_feature_vector(
            crime_type_map,
            state_map,
            crime_key,
            state_key,
            year
        ))
        y.append(cases_reported)

    if len(X) < 3:
        return None

    return X, y, crime_type_map, state_map


def evaluate_models_and_pick_best(rows=None):
    if not SKLEARN_AVAILABLE:
        return None

    if rows is None:
        rows = fetch_all_training_rows()

    dataset = build_encoded_dataset(rows)

    if not dataset:
        return None

    X, y, crime_type_map, state_map = dataset

    if len(X) < 4:
        return None

    try:
        test_ratio = 0.25 if len(X) >= 8 else max(0.25, 1 / len(X))
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_ratio, random_state=42
        )
    except Exception:
        return None

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=120, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42)
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBRegressor(
            n_estimators=160,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42
        )

    best = None

    for name, model in models.items():
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = math.sqrt(mse)
            r2 = r2_score(y_test, y_pred)

            candidate = {
                "name": name,
                "model": model,
                "mae": float(mae),
                "mse": float(mse),
                "rmse": float(rmse),
                "r2": float(r2),
                "crime_type_map": crime_type_map,
                "state_map": state_map
            }

            if best is None or candidate["mae"] < best["mae"]:
                best = candidate

        except Exception:
            continue

    return best


def predict_cases_with_best_model(crime_type, state, predicted_year, model_info=None, source_rows=None):
    if model_info is None:
        model_info = evaluate_models_and_pick_best(source_rows)

    if not model_info:
        return None

    crime_key = normalize_text(crime_type).lower()
    state_key = normalize_text(state).lower()

    if crime_key not in model_info["crime_type_map"]:
        return None

    if state_key not in model_info["state_map"]:
        return None

    features = [build_model_feature_vector(
        model_info["crime_type_map"],
        model_info["state_map"],
        crime_key,
        state_key,
        predicted_year
    )]

    try:
        predicted_cases = model_info["model"].predict(features)[0]
        return {
            "predicted_cases": max(0, int(round(predicted_cases))),
            "model_used": model_info["name"],
            "mae": round(model_info["mae"], 4),
            "mse": round(model_info["mse"], 4),
            "rmse": round(model_info["rmse"], 4),
            "r2_score": round(model_info["r2"], 4)
        }
    except Exception:
        return None


def predict_cases_with_specific_model(crime_type, state, predicted_year, model_name):
    if not SKLEARN_AVAILABLE:
        return None

    rows = fetch_all_training_rows()
    dataset = build_encoded_dataset(rows)

    if not dataset:
        return None

    X, y, crime_type_map, state_map = dataset

    if len(X) < 3:
        return None

    crime_key = normalize_text(crime_type).lower()
    state_key = normalize_text(state).lower()

    if crime_key not in crime_type_map or state_key not in state_map:
        return None

    features = [build_model_feature_vector(
        crime_type_map,
        state_map,
        crime_key,
        state_key,
        predicted_year
    )]

    try:
        if model_name == "Random Forest":
            try:
                model = RandomForestRegressor(n_estimators=120, random_state=42)
                model.fit(X, y)
                predicted_cases = model.predict(features)[0]
            except Exception:
                return predict_cases_with_best_model(crime_type, state, predicted_year)

        elif model_name == "Gradient Boosting":
            try:
                model = GradientBoostingRegressor(random_state=42)
                model.fit(X, y)
                predicted_cases = model.predict(features)[0]
            except Exception:
                return predict_cases_with_best_model(crime_type, state, predicted_year)

        elif model_name == "XGBoost":
            if not XGBOOST_AVAILABLE:
                return predict_cases_with_best_model(crime_type, state, predicted_year)

            model = XGBRegressor(
                n_estimators=160,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="reg:squarederror",
                random_state=42
            )
            model.fit(X, y)
            predicted_cases = model.predict(features)[0]

        else:
            return None

        return {
            "predicted_cases": max(0, int(round(predicted_cases))),
            "model_used": model_name,
            "mae": None,
            "mse": None,
            "rmse": None,
            "r2_score": None
        }

    except Exception:
        return predict_cases_with_best_model(crime_type, state, predicted_year)


def refresh_automatic_predictions():
    # Preserve prediction history by only filling missing forecast rows.
    return generate_all_predictions(replace_existing=False)


def generate_all_predictions(replace_existing=True):
    source_rows = fetch_all_training_rows()
    history_lookup = build_prediction_history_lookup(source_rows)
    model_info = evaluate_models_and_pick_best(source_rows)
    prediction_columns = get_prediction_table_columns()
    prediction_year_limit = get_prediction_year_limit()

    conn = get_db_connection()
    cursor = conn.cursor()

    if replace_existing:
        cursor.execute("DELETE FROM predictions")

    generated_count = 0
    skipped_count = 0

    for entry in history_lookup:
        crime_type = entry["crime_type"]
        state = entry["state"]
        history_rows = entry["history_rows"]

        if not history_rows:
            skipped_count += 1
            continue

        previous_year = int(history_rows[-1]["year"])
        previous_cases = int(history_rows[-1]["cases_reported"])
        predicted_year = previous_year + 1

        if predicted_year > prediction_year_limit:
            skipped_count += 1
            continue

        if not replace_existing:
            cursor.execute("""
                SELECT id FROM predictions
                WHERE LOWER(crime_type) = LOWER(?)
                  AND LOWER(state) = LOWER(?)
                  AND predicted_year = ?
            """, (crime_type, state, predicted_year))
            existing_prediction = cursor.fetchone()

            if existing_prediction:
                skipped_count += 1
                continue

        ml_result = predict_cases_with_best_model(
            crime_type,
            state,
            predicted_year,
            model_info=model_info,
            source_rows=source_rows
        )

        if ml_result:
            predicted_cases = ml_result["predicted_cases"]
            model_used = ml_result["model_used"]
            mae = ml_result["mae"]
            mse = ml_result["mse"]
            rmse = ml_result["rmse"]
            r2_val = ml_result["r2_score"]
        else:
            predicted_cases = calculate_prediction_from_history(history_rows, predicted_year)
            model_used = "Historical Trend Logic"
            mae = None
            mse = None
            rmse = None
            r2_val = None

        save_prediction_record(
            cursor,
            crime_type,
            state,
            previous_year,
            previous_cases,
            predicted_year,
            predicted_cases,
            model_used,
            mae,
            mse,
            rmse,
            r2_val,
            prediction_columns=prediction_columns
        )
        generated_count += 1

    conn.commit()
    conn.close()
    return generated_count, skipped_count


def get_top_state_and_crime():
    conn = get_db_connection()
    cursor = conn.cursor()
    current_year = get_current_year()

    cursor.execute("""
        SELECT state, SUM(cases_reported) AS total
        FROM cybercrime_data
        WHERE year <= ?
        GROUP BY state
        ORDER BY total DESC
        LIMIT 1
    """, (current_year,))
    top_state_row = cursor.fetchone()
    top_state = top_state_row["state"] if top_state_row else "No Data"

    cursor.execute("""
        SELECT crime_type, SUM(cases_reported) AS total
        FROM cybercrime_data
        WHERE year <= ?
        GROUP BY crime_type
        ORDER BY total DESC
        LIMIT 1
    """, (current_year,))
    top_crime_row = cursor.fetchone()
    top_crime = top_crime_row["crime_type"] if top_crime_row else "No Data"

    conn.close()
    return top_state, top_crime


def get_latest_historical_year():
    conn = get_db_connection()
    cursor = conn.cursor()
    current_year = get_current_year()
    cursor.execute("""
        SELECT MAX(year) AS latest_year
        FROM cybercrime_data
        WHERE year <= ?
    """, (current_year,))
    row = cursor.fetchone()
    conn.close()
    return row["latest_year"] if row and row["latest_year"] else None


def get_latest_forecast_year():
    conn = get_db_connection()
    cursor = conn.cursor()
    current_year = get_current_year()
    prediction_year_limit = get_prediction_year_limit()

    cursor.execute("""
        SELECT MAX(year) AS latest_year
        FROM cybercrime_data
        WHERE year > ?
          AND year <= ?
    """, (current_year, prediction_year_limit))
    data_row = cursor.fetchone()

    cursor.execute("""
        SELECT MAX(predicted_year) AS latest_prediction_year
        FROM predictions
        WHERE predicted_year <= ?
    """, (prediction_year_limit,))
    prediction_row = cursor.fetchone()
    conn.close()

    data_year = data_row["latest_year"] if data_row and data_row["latest_year"] else None
    prediction_year = prediction_row["latest_prediction_year"] if prediction_row and prediction_row["latest_prediction_year"] else None

    return max([year for year in [data_year, prediction_year] if year is not None], default=None)


def get_high_risk_state():
    conn = get_db_connection()
    cursor = conn.cursor()
    current_year = get_current_year()

    cursor.execute("""
        SELECT state, SUM(cases_reported) AS total_cases
        FROM cybercrime_data
        WHERE year <= ?
        GROUP BY state
        ORDER BY total_cases DESC
        LIMIT 1
    """, (current_year,))
    row = cursor.fetchone()
    conn.close()

    if row:
        return row["state"], row["total_cases"]
    return "No Data", 0


def get_alert_message():
    state, cases = get_high_risk_state()
    latest_year = get_latest_historical_year()

    if state == "No Data" or not latest_year:
        return "No alert available because dataset is empty."

    return f"High-risk alert: {state} reported the highest total cases ({cases}) up to year {latest_year}."


def get_automation_summary():
    conn = get_db_connection()
    cursor = conn.cursor()
    prediction_year_limit = get_prediction_year_limit()

    cursor.execute("SELECT COUNT(*) AS total_records FROM cybercrime_data")
    total_records = cursor.fetchone()["total_records"]

    cursor.execute("""
        SELECT COUNT(*) AS total_predictions
        FROM predictions
        WHERE predicted_year <= ?
    """, (prediction_year_limit,))
    total_predictions = cursor.fetchone()["total_predictions"]

    cursor.execute("""
        SELECT MAX(created_at) AS last_prediction_time
        FROM predictions
        WHERE predicted_year <= ?
    """, (prediction_year_limit,))
    last_prediction_time = cursor.fetchone()["last_prediction_time"]

    cursor.execute("""
        SELECT model_used, COUNT(*) AS total_used
        FROM predictions
        WHERE model_used IS NOT NULL AND TRIM(model_used) != ''
          AND predicted_year <= ?
        GROUP BY model_used
        ORDER BY total_used DESC, model_used ASC
        LIMIT 1
    """, (prediction_year_limit,))
    model_row = cursor.fetchone()
    best_model_used = model_row["model_used"] if model_row else "Historical Trend Logic"

    cursor.execute("""
        SELECT MAX(predicted_year) AS latest_prediction_year
        FROM predictions
        WHERE predicted_year <= ?
    """, (prediction_year_limit,))
    latest_prediction_year_row = cursor.fetchone()
    latest_prediction_year = latest_prediction_year_row["latest_prediction_year"] if latest_prediction_year_row else None

    cursor.execute("""
        SELECT crime_type, state, predicted_cases, predicted_year
        FROM predictions
        WHERE predicted_year <= ?
        ORDER BY predicted_cases DESC, predicted_year DESC
        LIMIT 1
    """, (prediction_year_limit,))
    top_prediction_row = cursor.fetchone()

    conn.close()

    return {
        "auto_data_loaded": total_records > 0,
        "auto_predictions_ready": total_predictions > 0,
        "total_predictions": total_predictions,
        "best_model_used": best_model_used,
        "last_prediction_time": last_prediction_time or "Not available",
        "latest_prediction_year": latest_prediction_year or "Not available",
        "top_prediction_label": f'{top_prediction_row["crime_type"]} - {top_prediction_row["state"]}' if top_prediction_row else "Not available",
        "top_prediction_cases": top_prediction_row["predicted_cases"] if top_prediction_row else 0
    }


def get_yearly_growth_summary():
    conn = get_db_connection()
    cursor = conn.cursor()
    current_year = get_current_year()
    cursor.execute("""
        SELECT year, SUM(cases_reported) AS total_cases
        FROM cybercrime_data
        WHERE year <= ?
        GROUP BY year
        ORDER BY year ASC
    """, (current_year,))
    rows = cursor.fetchall()
    conn.close()

    if not rows:
        return {
            "latest_year": "No Data",
            "previous_year": "No Data",
            "latest_total": 0,
            "previous_total": 0,
            "growth_percent": 0,
            "trend_label": "No Trend",
            "trend_direction": "stable"
        }

    latest_row = rows[-1]
    latest_year = latest_row["year"]
    latest_total = latest_row["total_cases"] or 0

    if len(rows) == 1:
        return {
            "latest_year": latest_year,
            "previous_year": latest_year,
            "latest_total": latest_total,
            "previous_total": latest_total,
            "growth_percent": 0,
            "trend_label": "Initial Dataset",
            "trend_direction": "stable"
        }

    previous_row = rows[-2]
    previous_year = previous_row["year"]
    previous_total = previous_row["total_cases"] or 0

    if previous_total == 0:
        growth_percent = 100.0 if latest_total > 0 else 0.0
    else:
        growth_percent = ((latest_total - previous_total) / previous_total) * 100

    if growth_percent > 5:
        trend_label = "Increasing Trend"
        trend_direction = "up"
    elif growth_percent < -5:
        trend_label = "Decreasing Trend"
        trend_direction = "down"
    else:
        trend_label = "Stable Trend"
        trend_direction = "stable"

    return {
        "latest_year": latest_year,
        "previous_year": previous_year,
        "latest_total": int(latest_total),
        "previous_total": int(previous_total),
        "growth_percent": round(growth_percent, 2),
        "trend_label": trend_label,
        "trend_direction": trend_direction
    }


def get_risk_level():
    state, cases = get_high_risk_state()
    conn = get_db_connection()
    cursor = conn.cursor()
    current_year = get_current_year()
    cursor.execute("""
        SELECT SUM(cases_reported) AS grand_total
        FROM cybercrime_data
        WHERE year <= ?
    """, (current_year,))
    grand_total_row = cursor.fetchone()
    conn.close()

    grand_total = grand_total_row["grand_total"] if grand_total_row and grand_total_row["grand_total"] else 0
    if not grand_total:
        return {"level": "Low", "share_percent": 0, "state": "No Data", "cases": 0}

    share_percent = round((cases / grand_total) * 100, 2)

    if share_percent >= 24:
        level = "Critical"
    elif share_percent >= 16:
        level = "High"
    elif share_percent >= 10:
        level = "Moderate"
    else:
        level = "Low"

    return {
        "level": level,
        "share_percent": share_percent,
        "state": state,
        "cases": cases
    }


def build_prediction_explanation(crime_type, state, history_rows, previous_year, previous_cases, predicted_year, predicted_cases):
    cases = [safe_int(row["cases_reported"]) for row in history_rows]
    total_years = len(history_rows)

    if previous_cases <= 0:
        growth_percent = 100.0 if predicted_cases > 0 else 0.0
    else:
        growth_percent = ((predicted_cases - previous_cases) / previous_cases) * 100

    if growth_percent > 10:
        trend_label = "Strong Increasing Trend"
        pattern_label = "Strong upward pattern"
    elif growth_percent > 3:
        trend_label = "Moderate Increasing Trend"
        pattern_label = "Gradual rise"
    elif growth_percent < -10:
        trend_label = "Strong Decreasing Trend"
        pattern_label = "Strong decline"
    elif growth_percent < -3:
        trend_label = "Moderate Decreasing Trend"
        pattern_label = "Slow decline"
    else:
        trend_label = "Stable Trend"
        pattern_label = "Stable pattern"

    if predicted_cases >= previous_cases * 1.25:
        risk_level = "High"
    elif predicted_cases >= previous_cases * 1.10:
        risk_level = "Moderate"
    else:
        risk_level = "Low"

    year_gap = max(1, predicted_year - previous_year)
    avg_change = round((predicted_cases - previous_cases) / year_gap, 2)

    if total_years >= 3:
        recent_changes = []
        for i in range(1, len(cases)):
            recent_changes.append(cases[i] - cases[i - 1])
        pattern_consistency = "Recent years move in the same direction." if len(set([1 if x > 0 else -1 if x < 0 else 0 for x in recent_changes])) == 1 else "Recent history is mixed."
    else:
        pattern_consistency = "Limited history; based on available records."

    if risk_level == "High":
        insight = f"Cases have risen since {history_rows[0]['year']}; stronger action is needed for {predicted_year}."
    elif risk_level == "Moderate":
        insight = f"A moderate increase is projected for {predicted_year}; keep monitoring and alerts active."
    else:
        insight = "The forecast stays close to the latest observed level."

    recommendation = build_recommendation_text(risk_level, crime_type, state, predicted_year)

    return {
        "growth_percent": round(growth_percent, 2),
        "trend_label": trend_label,
        "pattern_label": pattern_label,
        "risk_level": risk_level,
        "history_years": total_years,
        "average_yearly_change": avg_change,
        "pattern_consistency": pattern_consistency,
        "insight": insight,
        "recommendation": recommendation
    }


def render_predict_page(
    crime_types,
    states,
    result=None,
    selected_crime_type="",
    selected_state="",
    selected_predicted_year="",
    selected_model="",
):
    return render_template(
        'predict.html',
        result=result,
        crime_types=crime_types,
        states=states,
        selected_crime_type=selected_crime_type,
        selected_state=selected_state,
        selected_predicted_year=selected_predicted_year,
        selected_model=selected_model
    )


def build_dashboard_payload():
    conn = get_db_connection()
    cursor = conn.cursor()
    current_year = get_current_year()

    cursor.execute("""
        SELECT COUNT(*) AS total_records
        FROM cybercrime_data
        WHERE year <= ?
    """, (current_year,))
    total_records = cursor.fetchone()['total_records']

    cursor.execute("""
        SELECT SUM(cases_reported) AS total_cases
        FROM cybercrime_data
        WHERE year <= ?
    """, (current_year,))
    total_cases_result = cursor.fetchone()['total_cases']
    total_cases = total_cases_result if total_cases_result is not None else 0

    cursor.execute("""
        SELECT COUNT(DISTINCT state) AS total_states
        FROM cybercrime_data
        WHERE year <= ?
    """, (current_year,))
    total_states = cursor.fetchone()['total_states']

    cursor.execute("""
        SELECT year, SUM(cases_reported) AS total
        FROM cybercrime_data
        WHERE year <= ?
        GROUP BY year
        ORDER BY year
    """, (current_year,))
    year_data_rows = cursor.fetchall()
    year_labels = [str(row['year']) for row in year_data_rows]
    year_values = [row['total'] for row in year_data_rows]

    cursor.execute("""
        SELECT state, SUM(cases_reported) AS total
        FROM cybercrime_data
        WHERE year <= ?
        GROUP BY state
        ORDER BY total DESC
    """, (current_year,))
    state_data_rows = cursor.fetchall()
    state_labels = [row['state'] for row in state_data_rows]
    state_values = [row['total'] for row in state_data_rows]

    cursor.execute("""
        SELECT crime_type, SUM(cases_reported) AS total
        FROM cybercrime_data
        WHERE year <= ?
        GROUP BY crime_type
        ORDER BY total DESC
    """, (current_year,))
    crime_data_rows = cursor.fetchall()
    crime_labels = [row['crime_type'] for row in crime_data_rows]
    crime_values = [row['total'] for row in crime_data_rows]

    conn.close()

    automation_summary = get_automation_summary()
    top_state, top_crime = get_top_state_and_crime()
    latest_year = get_latest_historical_year()
    latest_forecast_year = get_latest_forecast_year()
    growth_summary = get_yearly_growth_summary()
    risk_summary = get_risk_level()
    return {
        "total_records": total_records,
        "total_cases": total_cases,
        "total_states": total_states,
        "year_labels": year_labels,
        "year_values": year_values,
        "state_labels": state_labels,
        "state_values": state_values,
        "crime_labels": crime_labels,
        "crime_values": crime_values,
        "top_state": top_state,
        "top_crime": top_crime,
        "latest_year": latest_year or "No Data",
        "latest_forecast_year": latest_forecast_year or "No Forecast",
        "alert_message": get_alert_message(),
        "trend_label": growth_summary["trend_label"],
        "growth_percent": growth_summary["growth_percent"],
        "previous_total": growth_summary["previous_total"],
        "latest_total": growth_summary["latest_total"],
        "risk_level": risk_summary["level"],
        "risk_share_percent": risk_summary["share_percent"],
        "risk_state": risk_summary["state"],
        "risk_cases": risk_summary["cases"],
        "auto_data_loaded": automation_summary['auto_data_loaded'],
        "auto_predictions_ready": automation_summary['auto_predictions_ready'],
        "auto_total_predictions": automation_summary['total_predictions'],
        "auto_best_model": automation_summary['best_model_used'],
        "auto_last_updated": automation_summary['last_prediction_time'],
        "auto_latest_prediction_year": automation_summary['latest_prediction_year'],
        "auto_top_prediction_label": automation_summary['top_prediction_label'],
        "auto_top_prediction_cases": automation_summary['top_prediction_cases'],
        "server_time": get_current_timestamp()
    }

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = normalize_text(request.form.get('username', ''))
        email = normalize_text(request.form.get('email', ''))
        password = normalize_text(request.form.get('password', ''))
        confirm_password = normalize_text(request.form.get('confirm_password', ''))

        if not username or not email or not password or not confirm_password:
            flash("All fields are required!")
            return redirect(url_for('register'))

        if password != confirm_password:
            flash("Passwords do not match!")
            return redirect(url_for('register'))

        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
        existing_user = cursor.fetchone()

        if existing_user:
            conn.close()
            flash("Email already registered!")
            return redirect(url_for('register'))

        hashed_password = generate_password_hash(password)

        cursor.execute("""
            INSERT INTO users (username, email, password, role, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, (
            username,
            email,
            hashed_password,
            "Analyst",
            get_current_timestamp()
        ))

        conn.commit()
        conn.close()

        flash("Registration successful! Please login.", "success")
        return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    current_email = ""
    assistant_message = ""

    if request.method == 'POST':
        email = normalize_text(request.form.get('email', ''))
        password = normalize_text(request.form.get('password', ''))
        current_email = email

        if not email or not password:
            flash("Please enter both email and password.", "warning")
            assistant_message = "Please enter both your email and password to continue."
            return render_template('login.html', current_email=current_email, assistant_message=assistant_message), 400

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
        user = cursor.fetchone()
        conn.close()

        if user:
            stored_password = user['password']

            password_valid = (
                check_password_hash(stored_password, password)
                if stored_password.startswith("pbkdf2:") or stored_password.startswith("scrypt:")
                else stored_password == password
            )

            if password_valid:
                session['user_id'] = user['id']
                session['username'] = user['username']
                session['email'] = user['email']
                session['role'] = user['role'] if 'role' in user.keys() else "Analyst"
                flash("Login successful!")
                return redirect(url_for('dashboard'))

            flash("The password you entered is incorrect. Please try again.", "error_auth")
            assistant_message = "The password looks incorrect. Please try again carefully."
            return render_template('login.html', current_email=current_email, assistant_message=assistant_message), 401

        flash("No account is registered with this email. Please register before signing in.", "error_register")
        assistant_message = "I could not find an account with that email. Please register first or check the email address."
        return render_template('login.html', current_email=current_email, assistant_message=assistant_message), 404

    return render_template('login.html', current_email=current_email, assistant_message=assistant_message)


@app.route('/logout')
def logout():
    session.clear()
    flash("Logged out successfully!")
    return redirect(url_for('login'))


@app.route('/dashboard')
@login_required
def dashboard():
    dashboard_payload = build_dashboard_payload()
    response = make_response(render_template(
        'dashboard.html',
        username=session.get('username', ''),
        email=session.get('email', ''),
        dashboard_payload=dashboard_payload,
        dashboard_refresh_reason=request.args.get('refresh', '')
    ))
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.route('/dashboard_live_data')
@login_required
def dashboard_live_data():
    response = jsonify(build_dashboard_payload())
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.route('/add_data', methods=['GET', 'POST'])
@login_required
def add_data():
    if request.method == 'POST':
        current_year = get_current_year()
        crime_type = normalize_text(request.form.get('crime_type', ''))
        year = normalize_text(request.form.get('year', ''))
        state = normalize_text(request.form.get('state', ''))
        cases_reported = normalize_text(request.form.get('cases_reported', ''))
        status_input = normalize_text(request.form.get('status', ''))
        status = format_status(status_input) if status_input else "Pending"
        population = parse_optional_non_negative_int(request.form.get('population', ''))
        internet_users = parse_optional_non_negative_int(request.form.get('internet_users', ''))

        if not crime_type or not year or not state or not cases_reported:
            flash("All fields are required!")
            return redirect(url_for('add_data'))

        try:
            year = int(year)
            cases_reported = int(cases_reported)
        except ValueError:
            flash("Year and Cases Reported must be numbers!")
            return redirect(url_for('add_data'))

        if year <= 0:
            flash("Year must be greater than 0!")
            return redirect(url_for('add_data'))

        if year > current_year:
            flash(f"Historical records cannot use a future year. Please enter {current_year} or earlier.")
            return redirect(url_for('add_data'))

        if cases_reported < 0:
            flash("Cases Reported cannot be negative!")
            return redirect(url_for('add_data'))

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO cybercrime_data (
                crime_type, year, state, cases_reported, status, population, internet_users
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (crime_type, year, state, cases_reported, status, population, internet_users))
        conn.commit()
        conn.close()
        refresh_automatic_predictions()

        flash("Record added.")
        return redirect(url_for('view_data'))

    return render_template('add_data.html')

@app.route('/upload_data', methods=['GET', 'POST'])
@login_required
def upload_data():
    if request.method == 'POST':
        current_year = get_current_year()
        file = request.files.get('csv_file')

        if not file or file.filename == '':
            flash("Choose a file.")
            return redirect(url_for('upload_data'))

        allowed_extensions = ('.csv', '.tsv', '.txt', '.json')
        if not file.filename.lower().endswith(allowed_extensions):
            flash("Supported files: CSV, TSV, TXT, and JSON.")
            return redirect(url_for('upload_data'))

        try:
            normalized_rows, detected_format = parse_uploaded_file(file)

            conn = get_db_connection()
            cursor = conn.cursor()

            inserted_count = 0
            skipped_count = 0

            for row in normalized_rows:
                try:
                    crime_type = normalize_text(row.get('crime_type', ''))
                    year = int(normalize_text(row.get('year', '')))
                    state = normalize_text(row.get('state', ''))
                    cases_reported = int(normalize_text(row.get('cases_reported', '')))
                    status = format_status(row.get('status', ''))
                    population = parse_optional_non_negative_int(row.get('population', ''))
                    internet_users = parse_optional_non_negative_int(row.get('internet_users', ''))

                    if not crime_type or not state:
                        skipped_count += 1
                        continue

                    if year <= 0 or year > current_year or cases_reported < 0:
                        skipped_count += 1
                        continue

                    cursor.execute("""
                        INSERT INTO cybercrime_data (
                            crime_type, year, state, cases_reported, status, population, internet_users
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (crime_type, year, state, cases_reported, status, population, internet_users))

                    inserted_count += 1

                except Exception:
                    skipped_count += 1

            conn.commit()
            conn.close()

            try:
                generated_count, _ = refresh_automatic_predictions()
                flash(
                    f"Upload complete. Inserted: {inserted_count}, Skipped: {skipped_count}, "
                    f"Predictions: {generated_count}. Format: {detected_format}."
                )
            except Exception as refresh_error:
                flash(
                    f"Upload complete, but prediction refresh failed: {str(refresh_error)}. Format: {detected_format}.",
                    "warning"
                )

            return redirect(url_for('dashboard', refresh='upload'))

        except Exception as e:
            flash(f"Error reading CSV file: {str(e)}")
            return redirect(url_for('upload_data'))

    return render_template('upload_data.html')


@app.route('/download_sample_csv')
@login_required
def download_sample_csv():
    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(['crime_type', 'year', 'state', 'cases_reported', 'status', 'population', 'internet_users'])
    for row in get_demo_dataset():
        writer.writerow(list(row))

    output.seek(0)

    return Response(
        output.getvalue(),
        mimetype='text/csv',
        headers={'Content-Disposition': 'attachment; filename=sample_cybercrime_data.csv'}
    )


@app.route('/view_data')
@login_required
def view_data():
    crime_type = normalize_text(request.args.get('crime_type', ''))
    year = normalize_text(request.args.get('year', ''))
    state = normalize_text(request.args.get('state', ''))
    status = normalize_text(request.args.get('status', ''))

    query = "SELECT * FROM cybercrime_data WHERE 1=1"
    params = []

    if crime_type:
        query += " AND crime_type LIKE ?"
        params.append(f"%{crime_type}%")

    if year:
        query += " AND year = ?"
        params.append(year)

    if state:
        query += " AND state LIKE ?"
        params.append(f"%{state}%")

    if status:
        query += " AND status = ?"
        params.append(status)

    query += " ORDER BY id DESC"

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(query, params)
    records = cursor.fetchall()
    conn.close()

    return render_template(
        'view_data.html',
        records=records,
        crime_type=crime_type,
        year=year,
        state=state,
        status=status
    )


@app.route('/edit_data/<int:record_id>', methods=['GET', 'POST'])
@login_required
def edit_data(record_id):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM cybercrime_data WHERE id = ?", (record_id,))
    record = cursor.fetchone()

    if record is None:
        conn.close()
        flash("Record not found!")
        return redirect(url_for('view_data'))

    if request.method == 'POST':
        current_year = get_current_year()
        crime_type = normalize_text(request.form.get('crime_type', ''))
        year = normalize_text(request.form.get('year', ''))
        state = normalize_text(request.form.get('state', ''))
        cases_reported = normalize_text(request.form.get('cases_reported', ''))
        status = format_status(request.form.get('status', ''))
        population = parse_optional_non_negative_int(request.form.get('population', ''))
        internet_users = parse_optional_non_negative_int(request.form.get('internet_users', ''))

        if not crime_type or not year or not state or not cases_reported:
            conn.close()
            flash("All fields are required!")
            return redirect(url_for('edit_data', record_id=record_id))

        try:
            year = int(year)
            cases_reported = int(cases_reported)
        except ValueError:
            conn.close()
            flash("Year and Cases Reported must be numbers!")
            return redirect(url_for('edit_data', record_id=record_id))

        if year <= 0:
            conn.close()
            flash("Year must be greater than 0!")
            return redirect(url_for('edit_data', record_id=record_id))

        if year > current_year:
            conn.close()
            flash(f"Historical records cannot use a future year. Please enter {current_year} or earlier.")
            return redirect(url_for('edit_data', record_id=record_id))

        if cases_reported < 0:
            conn.close()
            flash("Cases Reported cannot be negative!")
            return redirect(url_for('edit_data', record_id=record_id))

        cursor.execute("""
            UPDATE cybercrime_data
            SET crime_type = ?, year = ?, state = ?, cases_reported = ?, status = ?, population = ?, internet_users = ?
            WHERE id = ?
        """, (crime_type, year, state, cases_reported, status, population, internet_users, record_id))

        conn.commit()
        conn.close()
        refresh_automatic_predictions()

        flash("Record updated.")
        return redirect(url_for('view_data'))

    conn.close()
    return render_template('edit_data.html', record=record)


@app.route('/delete_data/<int:record_id>', methods=['POST'])
@login_required
def delete_data(record_id):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM cybercrime_data WHERE id = ?", (record_id,))
    record = cursor.fetchone()

    if record is None:
        conn.close()
        flash("Record not found!")
        return redirect(url_for('view_data'))

    cursor.execute("DELETE FROM cybercrime_data WHERE id = ?", (record_id,))
    conn.commit()
    conn.close()
    refresh_automatic_predictions()

    flash("Record deleted.")
    return redirect(url_for('view_data'))


@app.route('/delete_selected_data', methods=['POST'])
@login_required
def delete_selected_data():
    selected_ids = request.form.getlist('selected_ids')

    cleaned_ids = []
    for record_id in selected_ids:
        try:
            cleaned_ids.append(int(record_id))
        except (TypeError, ValueError):
            continue

    if not cleaned_ids:
        flash("Please select at least one record to delete!", "warning")
        return redirect(url_for('view_data'))

    conn = get_db_connection()
    cursor = conn.cursor()

    placeholders = ",".join("?" for _ in cleaned_ids)
    cursor.execute(
        f"SELECT COUNT(*) AS total FROM cybercrime_data WHERE id IN ({placeholders})",
        cleaned_ids
    )
    matched_count = cursor.fetchone()["total"]

    if matched_count == 0:
        conn.close()
        flash("No matching records were found for deletion.", "warning")
        return redirect(url_for('view_data'))

    cursor.execute(
        f"DELETE FROM cybercrime_data WHERE id IN ({placeholders})",
        cleaned_ids
    )
    conn.commit()
    conn.close()

    refresh_automatic_predictions()
    flash(f"{matched_count} record(s) deleted.")
    return redirect(url_for('view_data'))

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    crime_types, states = get_distinct_crime_types_and_states()
    result = None
    selected_crime_type = ""
    selected_state = ""
    selected_predicted_year = ""
    selected_model = ""
    prediction_year_limit = get_prediction_year_limit()

    def render_page():
        return render_predict_page(
            crime_types,
            states,
            result=result,
            selected_crime_type=selected_crime_type,
            selected_state=selected_state,
            selected_predicted_year=selected_predicted_year,
            selected_model=selected_model
        )

    if request.method == 'POST':
        selected_crime_type = normalize_text(request.form.get('crime_type', ''))
        selected_state = normalize_text(request.form.get('state', ''))
        selected_predicted_year = normalize_text(request.form.get('predicted_year', ''))
        selected_model = normalize_text(request.form.get('model', ''))

        if not selected_crime_type or not selected_state or not selected_predicted_year:
            flash("All fields are required!")
            return render_page()

        try:
            predicted_year = int(selected_predicted_year)
        except ValueError:
            flash("Predicted year must be a number!")
            return render_page()

        if predicted_year <= 0:
            flash("Predicted year must be greater than 0!")
            return render_page()

        history_rows = get_history_for_selection(selected_crime_type, selected_state)

        if not history_rows:
            flash("No matching data found for this crime type and state. Please add or upload data first.")
            return render_page()

        previous_year = safe_int(history_rows[-1]['year'])
        previous_cases = safe_int(history_rows[-1]['cases_reported'])

        if predicted_year <= previous_year:
            flash(
                f"Latest available data for {selected_crime_type} in {selected_state} is {previous_year}. "
                f"Choose {previous_year + 1} or later."
            )
            return render_page()

        if predicted_year > prediction_year_limit:
            flash(
                f"Predictions are limited to {MAX_PREDICTION_YEARS_AHEAD} years beyond the latest historical year. "
                f"Please choose {prediction_year_limit} or earlier."
            )
            return render_page()

        if selected_model:
            ml_result = predict_cases_with_specific_model(
                selected_crime_type, selected_state, predicted_year, selected_model
            )
        else:
            ml_result = predict_cases_with_best_model(
                selected_crime_type, selected_state, predicted_year
            )

        if ml_result:
            predicted_cases = ml_result["predicted_cases"]
            model_used = ml_result["model_used"]
            mae = ml_result["mae"]
            mse = ml_result["mse"]
            rmse = ml_result["rmse"]
            r2_val = ml_result["r2_score"]
        else:
            predicted_cases = calculate_prediction_from_history(history_rows, predicted_year)
            model_used = "Historical Trend Logic"
            mae = None
            mse = None
            rmse = None
            r2_val = None

        prediction_columns = get_prediction_table_columns()

        conn = get_db_connection()
        cursor = conn.cursor()

        if all(col in prediction_columns for col in ["model_used", "mae", "mse", "rmse", "r2_score", "created_at"]):
            cursor.execute("""
                INSERT INTO predictions (
                    crime_type, state, previous_year, previous_cases,
                    predicted_year, predicted_cases, model_used,
                    mae, mse, rmse, r2_score, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                selected_crime_type,
                selected_state,
                previous_year,
                previous_cases,
                predicted_year,
                predicted_cases,
                model_used,
                mae,
                mse,
                rmse,
                r2_val,
                get_current_timestamp()
            ))
        else:
            cursor.execute("""
                INSERT INTO predictions (
                    crime_type, state, previous_year, previous_cases,
                    predicted_year, predicted_cases
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                selected_crime_type,
                selected_state,
                previous_year,
                previous_cases,
                predicted_year,
                predicted_cases
            ))

        conn.commit()
        conn.close()

        prediction_explanation = build_prediction_explanation(
            selected_crime_type,
            selected_state,
            history_rows,
            previous_year,
            previous_cases,
            predicted_year,
            predicted_cases
        )

        result = {
            'crime_type': selected_crime_type,
            'state': selected_state,
            'previous_year': previous_year,
            'previous_cases': previous_cases,
            'predicted_year': predicted_year,
            'predicted_cases': predicted_cases,
            'model_used': model_used,
            'selected_model': selected_model if selected_model else "Auto Select Best Model",
            'growth_percent': prediction_explanation['growth_percent'],
            'trend_label': prediction_explanation['trend_label'],
            'pattern_label': prediction_explanation['pattern_label'],
            'risk_level': prediction_explanation['risk_level'],
            'history_years': prediction_explanation['history_years'],
            'average_yearly_change': prediction_explanation['average_yearly_change'],
            'pattern_consistency': prediction_explanation['pattern_consistency'],
            'insight': prediction_explanation['insight'],
            'recommendation': prediction_explanation['recommendation']
        }

        flash(f"Prediction ready: {model_used}.")

    return render_page()


@app.route('/auto_generate_predictions', methods=['POST'])
@login_required
def auto_generate_predictions():
    try:
        generated_count, skipped_count = generate_all_predictions(replace_existing=False)
        flash(
            f"Predictions generated. New: {generated_count}, Skipped: {skipped_count}",
            "success"
        )
    except Exception as prediction_error:
        flash(f"Prediction generation failed: {str(prediction_error)}", "error")
    return redirect(url_for('view_predictions'))


@app.route('/delete_prediction/<int:prediction_id>', methods=['POST'])
@login_required
def delete_prediction(prediction_id):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT id FROM predictions WHERE id = ?", (prediction_id,))
        record = cursor.fetchone()

        if record is None:
            conn.close()
            flash("Prediction record not found!", "warning")
            return redirect(url_for('view_predictions'))

        cursor.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))
        conn.commit()
        conn.close()
        flash("Prediction record deleted.", "success")
    except sqlite3.Error as db_error:
        flash(f"Could not delete prediction record: {str(db_error)}", "error")

    return redirect(url_for('view_predictions'))


@app.route('/delete_selected_predictions', methods=['POST'])
@login_required
def delete_selected_predictions():
    selected_ids = request.form.getlist('selected_ids')

    cleaned_ids = []
    for prediction_id in selected_ids:
        try:
            cleaned_ids.append(int(prediction_id))
        except (TypeError, ValueError):
            continue

    if not cleaned_ids:
        flash("Please select at least one prediction to delete!", "warning")
        return redirect(url_for('view_predictions'))

    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        placeholders = ",".join("?" for _ in cleaned_ids)

        cursor.execute(
            f"SELECT COUNT(*) AS total FROM predictions WHERE id IN ({placeholders})",
            cleaned_ids
        )
        matched_count = cursor.fetchone()["total"]

        if matched_count == 0:
            conn.close()
            flash("No matching predictions were found for deletion.", "warning")
            return redirect(url_for('view_predictions'))

        cursor.execute(
            f"DELETE FROM predictions WHERE id IN ({placeholders})",
            cleaned_ids
        )
        conn.commit()
        conn.close()
        flash(f"{matched_count} prediction record(s) deleted.", "success")
    except sqlite3.Error as db_error:
        flash(f"Could not delete selected predictions: {str(db_error)}", "error")

    return redirect(url_for('view_predictions'))


@app.route('/view_predictions')
@login_required
def view_predictions():
    crime_type = normalize_text(request.args.get('crime_type', ''))
    predicted_year = normalize_text(request.args.get('predicted_year', ''))
    state = normalize_text(request.args.get('state', ''))
    model_used = normalize_text(request.args.get('model_used', ''))
    predictions = []
    prediction_year_limit = get_prediction_year_limit()

    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        prediction_columns = get_prediction_table_columns()
        available_columns = {"id", "crime_type", "state", "previous_year", "previous_cases", "predicted_year", "predicted_cases"}

        if "model_used" in prediction_columns:
            available_columns.add("model_used")
        if "mae" in prediction_columns:
            available_columns.add("mae")
        if "mse" in prediction_columns:
            available_columns.add("mse")
        if "rmse" in prediction_columns:
            available_columns.add("rmse")
        if "r2_score" in prediction_columns:
            available_columns.add("r2_score")
        if "created_at" in prediction_columns:
            available_columns.add("created_at")

        select_columns = [
            "id", "crime_type", "state", "previous_year", "previous_cases",
            "predicted_year", "predicted_cases"
        ]

        optional_columns = ["model_used", "mae", "mse", "rmse", "r2_score", "created_at"]
        for column_name in optional_columns:
            if column_name in available_columns:
                select_columns.append(column_name)

        query = f"SELECT {', '.join(select_columns)} FROM predictions WHERE predicted_year <= ?"
        params = [prediction_year_limit]

        if crime_type:
            query += " AND crime_type LIKE ?"
            params.append(f"%{crime_type}%")

        if predicted_year:
            query += " AND predicted_year = ?"
            params.append(predicted_year)

        if state:
            query += " AND state LIKE ?"
            params.append(f"%{state}%")

        if model_used and "model_used" in available_columns:
            query += " AND model_used = ?"
            params.append(model_used)

        query += " ORDER BY id DESC"

        cursor.execute(query, params)
        predictions = cursor.fetchall()
        conn.close()
    except sqlite3.Error as db_error:
        flash(f"Could not load prediction history: {str(db_error)}", "error")

    return render_template(
        'view_predictions.html',
        predictions=predictions,
        crime_type=crime_type,
        predicted_year=predicted_year,
        state=state,
        model_used=model_used
    )

@app.route('/evaluation')
@login_required
def evaluation():
    evaluation_data = evaluate_models_and_pick_best()

    if evaluation_data:
        evaluation_result = {
            "model_name": evaluation_data["name"],
            "mae": round(evaluation_data["mae"], 4),
            "mse": round(evaluation_data["mse"], 4),
            "rmse": round(evaluation_data["rmse"], 4),
            "r2_score": round(evaluation_data["r2"], 4)
        }
    else:
        evaluation_result = None

    return render_template("evaluation.html", evaluation=evaluation_result)

@app.route('/reports')
@login_required
def reports():
    conn = get_db_connection()
    cursor = conn.cursor()
    current_year = get_current_year()
    prediction_year_limit = get_prediction_year_limit()

    cursor.execute("""
        SELECT COUNT(*) AS total_records
        FROM cybercrime_data
        WHERE year <= ?
    """, (current_year,))
    total_records = cursor.fetchone()['total_records']

    cursor.execute("""
        SELECT SUM(cases_reported) AS total_cases
        FROM cybercrime_data
        WHERE year <= ?
    """, (current_year,))
    total_cases_result = cursor.fetchone()['total_cases']
    total_cases = total_cases_result if total_cases_result is not None else 0

    cursor.execute("""
        SELECT COUNT(DISTINCT state) AS total_states
        FROM cybercrime_data
        WHERE year <= ?
    """, (current_year,))
    total_states = cursor.fetchone()['total_states']

    cursor.execute("""
        SELECT COUNT(*) AS total_predictions
        FROM predictions
        WHERE predicted_year <= ?
    """, (prediction_year_limit,))
    total_predictions = cursor.fetchone()['total_predictions']

    latest_year = get_latest_historical_year() or "No Data"

    cursor.execute("""
        SELECT crime_type, SUM(cases_reported) AS total
        FROM cybercrime_data
        WHERE year <= ?
        GROUP BY crime_type
        ORDER BY total DESC
        LIMIT 1
    """, (current_year,))
    top_crime_row = cursor.fetchone()
    top_crime_type = top_crime_row['crime_type'] if top_crime_row else "No Data"

    cursor.execute("""
        SELECT state, SUM(cases_reported) AS total
        FROM cybercrime_data
        WHERE year <= ?
        GROUP BY state
        ORDER BY total DESC
        LIMIT 1
    """, (current_year,))
    top_state_row = cursor.fetchone()
    top_state = top_state_row['state'] if top_state_row else "No Data"

    cursor.execute("""
        SELECT * FROM cybercrime_data
        WHERE year <= ?
        ORDER BY id DESC
        LIMIT 5
    """, (current_year,))
    recent_records = cursor.fetchall()

    prediction_columns = get_prediction_table_columns()
    if all(col in prediction_columns for col in ["model_used", "mae", "mse", "rmse", "r2_score", "created_at"]):
        cursor.execute("""
            SELECT id, crime_type, state, previous_year, previous_cases,
                   predicted_year, predicted_cases, model_used, mae, mse, rmse, r2_score, created_at
            FROM predictions
            WHERE predicted_year <= ?
            ORDER BY id DESC
            LIMIT 5
        """, (prediction_year_limit,))
    elif "model_used" in prediction_columns:
        cursor.execute("""
            SELECT id, crime_type, state, previous_year, previous_cases,
                   predicted_year, predicted_cases, model_used
            FROM predictions
            WHERE predicted_year <= ?
            ORDER BY id DESC
            LIMIT 5
        """, (prediction_year_limit,))
    else:
        cursor.execute("""
            SELECT id, crime_type, state, previous_year, previous_cases,
                   predicted_year, predicted_cases
            FROM predictions
            WHERE predicted_year <= ?
            ORDER BY id DESC
            LIMIT 5
        """, (prediction_year_limit,))

    recent_predictions = cursor.fetchall()

    conn.close()

    return render_template(
        'reports.html',
        username=session.get('username', ''),
        email=session.get('email', ''),
        total_records=total_records,
        total_cases=total_cases,
        total_states=total_states,
        total_predictions=total_predictions,
        latest_year=latest_year,
        top_crime_type=top_crime_type,
        top_state=top_state,
        alert_message=get_alert_message(),
        recent_records=recent_records,
        recent_predictions=recent_predictions
    )

@app.route('/download_records_csv')
@login_required
def download_records_csv():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM cybercrime_data ORDER BY id DESC")
    records = cursor.fetchall()
    conn.close()

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        'ID', 'Crime Type', 'Year', 'State', 'Cases Reported',
        'Status', 'Population', 'Internet Users'
    ])

    for row in records:
        writer.writerow([
            row['id'],
            row['crime_type'],
            row['year'],
            row['state'],
            row['cases_reported'],
            row['status'],
            row['population'] if 'population' in row.keys() else '',
            row['internet_users'] if 'internet_users' in row.keys() else ''
        ])

    output.seek(0)

    return Response(
        output.getvalue(),
        mimetype='text/csv',
        headers={'Content-Disposition': 'attachment; filename=cybercrime_records.csv'}
    )


@app.route('/download_predictions_csv')
@login_required
def download_predictions_csv():
    conn = get_db_connection()
    cursor = conn.cursor()

    prediction_columns = get_prediction_table_columns()
    prediction_year_limit = get_prediction_year_limit()

    if all(col in prediction_columns for col in ["model_used", "mae", "mse", "rmse", "r2_score", "created_at"]):
        cursor.execute("""
            SELECT id, crime_type, state, previous_year, previous_cases,
                   predicted_year, predicted_cases, model_used, mae, mse, rmse, r2_score, created_at
            FROM predictions
            WHERE predicted_year <= ?
            ORDER BY id DESC
        """, (prediction_year_limit,))
    elif "model_used" in prediction_columns:
        cursor.execute("""
            SELECT id, crime_type, state, previous_year, previous_cases,
                   predicted_year, predicted_cases, model_used
            FROM predictions
            WHERE predicted_year <= ?
            ORDER BY id DESC
        """, (prediction_year_limit,))
    else:
        cursor.execute("""
            SELECT id, crime_type, state, previous_year, previous_cases,
                   predicted_year, predicted_cases
            FROM predictions
            WHERE predicted_year <= ?
            ORDER BY id DESC
        """, (prediction_year_limit,))

    predictions = cursor.fetchall()
    conn.close()

    output = io.StringIO()
    writer = csv.writer(output)

    if all(col in prediction_columns for col in ["model_used", "mae", "mse", "rmse", "r2_score", "created_at"]):
        writer.writerow([
            'ID', 'Crime Type', 'State', 'Previous Year',
            'Previous Cases', 'Predicted Year', 'Predicted Cases',
            'Model Used', 'MAE', 'MSE', 'RMSE', 'R2 Score', 'Created At'
        ])

        for row in predictions:
            writer.writerow([
                row['id'],
                row['crime_type'],
                row['state'],
                row['previous_year'],
                row['previous_cases'],
                row['predicted_year'],
                row['predicted_cases'],
                row['model_used'],
                row['mae'],
                row['mse'],
                row['rmse'],
                row['r2_score'],
                row['created_at']
            ])
    elif "model_used" in prediction_columns:
        writer.writerow([
            'ID', 'Crime Type', 'State', 'Previous Year',
            'Previous Cases', 'Predicted Year', 'Predicted Cases', 'Model Used'
        ])

        for row in predictions:
            writer.writerow([
                row['id'],
                row['crime_type'],
                row['state'],
                row['previous_year'],
                row['previous_cases'],
                row['predicted_year'],
                row['predicted_cases'],
                row['model_used']
            ])
    else:
        writer.writerow([
            'ID', 'Crime Type', 'State', 'Previous Year',
            'Previous Cases', 'Predicted Year', 'Predicted Cases'
        ])

        for row in predictions:
            writer.writerow([
                row['id'],
                row['crime_type'],
                row['state'],
                row['previous_year'],
                row['previous_cases'],
                row['predicted_year'],
                row['predicted_cases']
            ])

    output.seek(0)

    return Response(
        output.getvalue(),
        mimetype='text/csv',
        headers={'Content-Disposition': 'attachment; filename=prediction_records.csv'}
    )


@app.route('/download_summary_txt')
@login_required
def download_summary_txt():
    payload = build_dashboard_payload()
    content = f"""Cyber Crime Analysis & Forecasting System Report

User: {session.get('username', '')}
Email: {session.get('email', '')}
Role: {session.get('role', 'Analyst')}

Total Records: {payload.get('total_records', 0)}
Total Cases: {payload.get('total_cases', 0)}
Total States: {payload.get('total_states', 0)}
Total Predictions: {payload.get('auto_total_predictions', 0)}
Top Crime Type: {payload.get('top_crime', 'No Data')}
Top State: {payload.get('top_state', 'No Data')}
Latest Historical Year: {payload.get('latest_year', 'No Data')}
Risk Level: {payload.get('risk_level', 'Low')}
Alert: {payload.get('alert_message', 'No alert available.')}
"""

    return Response(
        content,
        mimetype='text/plain',
        headers={'Content-Disposition': 'attachment; filename=system_summary_report.txt'}
    )

if __name__ == '__main__':
    init_db()
    app.run(debug=False)
