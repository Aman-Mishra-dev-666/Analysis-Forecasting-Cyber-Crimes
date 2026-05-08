# Cyber Crime Forecasting and Analysis System

This project is a Flask-based web application for analysing historical cyber crime records and forecasting future cyber crime cases using machine learning. It is built according to the project synopsis titled **Analysis & Forecasting of Cyber Crime**.

## Main Features

- User registration and login
- Cyber crime data entry, editing, deletion, and CSV upload
- Dashboard with trend summaries and visualization
- Model evaluation using Random Forest, Gradient Boosting, and XGBoost
- Future case prediction by crime type, state, and year
- High-risk state identification and alert generation
- Downloadable records, predictions, and summary reports

## Synopsis Alignment

The application currently covers the main modules mentioned in the synopsis:

- Data Upload and Management
- Data Preprocessing and Normalization
- Data Storage using SQLite
- Exploratory Data Analysis through dashboard charts and summaries
- Machine Learning Training and Evaluation
- Prediction and Visualization
- Alert and Risk Identification
- Report Generation
- User Interface and Dashboard

## Technology Stack

- Python
- Flask
- SQLite
- HTML, CSS, JavaScript
- Plotly
- Scikit-learn

## Screenshot

![Cyber Crime Forecasting home page](presentation_assets/screenshots/01_home.png)

## Machine Learning Models

The prediction module compares multiple models based on evaluation metrics:

- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

Metrics used:

- MAE
- MSE
- RMSE
- R2 Score

## Project Structure

```text
Cyber Crimes Forecasting/
|-- app.py
|-- users.db
|-- requirements.txt
|-- README.md
|-- sample_csv_sets/
|-- static/
|-- templates/
```

## Database Tables

- `users`: stores login and account data
- `cybercrime_data`: stores crime records by crime type, year, state, and cases reported
- `predictions`: stores generated forecast results and model details
- `app_meta`: stores application metadata

## How to Run

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

If `xgboost` is not already available in your environment, install it as part of the same step from `requirements.txt`.

3. Start the Flask app:

```bash
python app.py
```

4. Open the local URL shown in the terminal.

## Suggested Demo Flow

1. Register or log in.
2. Load sample data or upload a CSV file.
3. Open the dashboard and explain totals, top states, and top crime categories.
4. Visit the evaluation page and explain the compared models and metrics.
5. Use the prediction page to generate a forecast for a selected state and crime type.
6. Open the reports page and download the CSV or TXT outputs.

## Recommended Submission Items

Along with the source code, keep these items ready for your project submission or viva:

- Project synopsis
- Screenshots of dashboard, prediction page, evaluation page, and reports page
- Flowchart or system architecture diagram
- ER diagram or database schema
- Sample dataset files
- Final PPT or report document

## Important Note

Use cyber crime datasets for demonstration. The file `kc_house_data.csv` is unrelated to this project and should not be used in the final presentation.
