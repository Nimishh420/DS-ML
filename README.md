# Delivery-time regression dashboard

The project loads `delivery_time.csv`, performs a small exploratory analysis, compares transformed single-variable linear regressions using leave-one-out cross-validation, and selects the model with the lowest validation RMSE.

## Run

In PowerShell from this folder:

```powershell
& '.venv\Scripts\python.exe' app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The server binds to localhost by default; use `--port 8080` to choose another port.

## Validate

```powershell
& '.venv\Scripts\python.exe' -m unittest
```

The dashboard uses only Python's standard library. The dataset contains 21 observations, so cross-validation and model comparisons are exploratory rather than a production guarantee.
