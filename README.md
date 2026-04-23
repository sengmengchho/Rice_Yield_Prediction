# Rice Yield Prediction System

An ML-powered Streamlit app for predicting rice yield from agricultural and environmental input features.

## Overview

This project contains:

- A Streamlit UI for making rice yield predictions
- A trained regression model with preprocessing artifacts
- A notebook used for the coursework and model preparation
- A sample dataset for rice production analysis

## Features

- Interactive web app built with Streamlit
- Single-prediction input form for model features
- Preprocessing support with scaler and Box-Cox/log-style inverse handling
- Multiple app entry points for different model views
- Model details and configuration view inside the app

## Project Structure

```text
Mini_Project_AI/
├── README.md
├── src/
│   ├── App/
│   │   ├── App_option1.py
│   │   └── App_options.py
│   ├── Dataset/
│   │   └── rice_production_by_country.csv
│   └── notebook/
│       ├── Assignment_AI_Course.ipynb
│       ├── model.pkl
│       ├── scaler.pkl
│       ├── selected_features.pkl
│       └── lambda.pkl
└── .gitignore
```

## Requirements

The app uses:

- Python 3.10+
- streamlit
- numpy
- pandas
- scikit-learn
- matplotlib

If you do not already have these installed, install them with:

```bash
pip install streamlit numpy pandas scikit-learn matplotlib
```

## Run the App

From the project root, start the Streamlit app with one of these commands:

```bash
streamlit run src/App/App_options.py
```

or

```bash
streamlit run src/App/App_option1.py
```

`App_options.py` is the multi-option interface, while `App_option1.py` is the simpler single-model version.

## Data and Model Files

The app expects the trained artifacts in `src/notebook/`:

- `model.pkl`
- `scaler.pkl`
- `selected_features.pkl`
- `lambda.pkl`

The dataset used in the project is:

- `src/Dataset/rice_production_by_country.csv`

## Notes

- The app is designed to work with the provided pickled model files.
- If you retrain the model, keep the artifact filenames consistent or update the loading paths in the app.
- The project currently does not include a `requirements.txt`, so install the dependencies manually or create one if you want reproducible setup.

## Troubleshooting

- If the app says a file is missing, confirm the `.pkl` files exist in `src/notebook/`.
- If Streamlit is not found, make sure your Python environment is activated before running the command.
- If the app fails to load inputs, verify that the selected features in `selected_features.pkl` match the model.

## License

No license has been specified yet.
