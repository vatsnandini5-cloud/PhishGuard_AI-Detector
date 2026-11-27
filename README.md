# Phishing Website Detector (ML + Flask)

A web app that checks whether a URL is likely **phishing** or **legitimate** using machine learning.
It extends [shreyagopal/Phishing-Website-Detection-by-Machine-Learning-Techniques](https://github.com/shreyagopal/Phishing-Website-Detection-by-Machine-Learning-Techniques), which only contains notebooks, into a deployable app:

- Web UI with verdict, phishing probability, red flags and a per-feature breakdown
- JSON API (`POST /api/predict`) and health check (`GET /health`)
- Training script that compares 4 models and keeps the best
- Offline mode (address-bar-only model, no internet needed per check)
- One-click run scripts, Dockerfile and Procfile for cloud deployment
- Unit tests

---

## Quick start

**Needs:** Python 3.10 or newer ([download](https://www.python.org/downloads/); on Windows tick *"Add python.exe to PATH"*) and internet for the first run.

### Windows
- Unzip the folder
- Double-click **`run.bat`**

### macOS / Linux
```bash
cd phishing-detector
bash run.sh
```

The script will:
- create a virtual environment (`venv/`)
- install the packages
- download the dataset and train the model (first run only, about 1 min)
- start the app and open **http://127.0.0.1:5000**

Stop the app with `Ctrl + C`. Run the same script again to restart (setup is skipped after the first time).

### Manual steps (if you prefer)
```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
python train.py                # downloads data + trains, creates model/
python app.py                  # open http://127.0.0.1:5000
```

---

## Using the API
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
     -H "Content-Type: application/json" \
     -d "{\"url\": \"http://paypal-secure-login.info/verify\", \"online\": true}"
```
Response (shortened):
```json
{
  "prediction": "phishing",
  "phishing_probability": 0.93,
  "model": "XGBoost",
  "red_flags": ["Domain has a hyphen, common in look-alike domains", "Not using HTTPS"],
  "features": {"Have_IP": 0, "Prefix/Suffix": 1, "...": "..."}
}
```
- `online: false` skips WHOIS and the page fetch, giving an instant result from the address-bar-only model.

---

## How it works

**Dataset:** 10,000 URLs (5,000 phishing from PhishTank, 5,000 legitimate from the UNB URL 2016 dataset), already converted into features by the original project.

**Features (15):**
- **Address bar (offline):** IP in host, `@` sign, length ≥ 54, path depth, extra `//`, "https" inside the domain, URL shortener, `-` in the domain
- **Domain (WHOIS):** record found, domain age, time until expiry
- **Page (HTML/JS):** iframe, mouse-over script, right-click disabled, number of redirects

**Models compared** in `train.py`: Decision Tree, Random Forest, MLP neural net and XGBoost. The best on the 20% test split is saved to `model/phishing_model.joblib`, and scores go to `model/metrics.json` (shown in the UI).

**Changes from the original notebooks:**
- `Web_Traffic` is dropped because it used the Alexa rank API, which shut down in 2022.
- The IP check looks at the host, so `http://1.2.3.4/...` is detected.
- Network lookups have a 6-second timeout, so a slow site can't hang the app.
- The model is saved with `joblib` instead of a raw pickle.

---

## Deploying online

### Docker (any machine or cloud)
```bash
docker build -t phishing-detector .
docker run -p 5000:5000 phishing-detector
```

### Render.com (free tier)
- Push this folder to a GitHub repo
- In Render: *New → Web Service*, then pick the repo
- **Build command:** `pip install -r requirements.txt && python train.py`
- **Start command:** `gunicorn app:app --bind 0.0.0.0:$PORT --timeout 60`

### Railway / Heroku-style platforms
- The `Procfile` is included. Either commit the `model/` folder or add `python train.py` to the build step.

---

## Project structure
```
phishing-detector/
├── app.py              Flask app: UI + /api/predict + /health
├── features.py         URL -> feature vector, red-flag rules
├── train.py            Download data, train & compare models, save best
├── templates/index.html
├── static/style.css
├── tests/test_features.py
├── requirements.txt
├── run.bat / run.sh    One-click setup + run
├── Dockerfile, Procfile
├── data/               (created) dataset CSV
└── model/              (created) trained model + metrics
```

Run the tests with `python -m pytest -q`.

---

## Troubleshooting
- **"Could not download the dataset":** open the link printed in the terminal, save the file as `data/urldata.csv`, then run `python train.py` again.
- **`python` not found on Windows:** reinstall Python and tick *Add to PATH*, or try `py` instead of `python`.
- **Port 5000 already in use (common on macOS because of AirPlay):** run `PORT=8000 python app.py` (macOS/Linux) or `set PORT=8000 && python app.py` (Windows).
- **A check takes a while:** the online mode waits for WHOIS and the website. Untick *online checks* for instant results.
- **xgboost fails to install:** delete the `xgboost` line from `requirements.txt`. Training still works with the other 3 models.

## Limitations
- The dataset is from around 2020, and phishing tactics change. Treat a verdict as a hint, not a guarantee.
- Sites that block bots or are offline get "page unreachable" features, which pushes the score towards phishing (this matches how the training data was built).
