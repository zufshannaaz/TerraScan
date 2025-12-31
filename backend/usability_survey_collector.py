"""
usability_survey_collector.py

- Adds endpoints to collect and report usability survey responses (CSV storage).
- Run alongside your app, or import into backend/main.py and mount as router.

Run:
    uvicorn backend.usability_survey_collector:app --reload --port 8001

Endpoints:
 - GET  /survey_form       -> returns HTML form for participants
 - POST /submit_survey     -> accepts form and appends to backend/usability_responses.csv
 - GET  /survey_report     -> returns simple JSON aggregate (mean, count) and per-question stats
"""
import os, csv
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import statistics

BASE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE, "templates")
os.makedirs(TEMPLATE_DIR, exist_ok=True)

CSV_PATH = os.path.join(BASE, "usability_responses.csv")

app = FastAPI()
templates = Jinja2Templates(directory=TEMPLATE_DIR)

# Ensure CSV exists with header
if not os.path.exists(CSV_PATH):
    with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        header = ['timestamp','role','ease_of_use','clarity','confidence','recommend']
        writer.writerow(header)

@app.get("/survey_form", response_class=HTMLResponse)
def survey_form(request: Request):
    return templates.TemplateResponse("usability_form.html", {"request": request})

@app.post("/submit_survey")
def submit_survey(
    role: str = Form(...),               # teacher / farmer / student
    ease_of_use: int = Form(...),        # 1-5 Likert
    clarity: int = Form(...),            # 1-5
    confidence: int = Form(...),         # 1-5
    recommend: int = Form(...)           # 1-5
):
    import datetime
    row = [datetime.datetime.utcnow().isoformat(), role, ease_of_use, clarity, confidence, recommend]
    with open(CSV_PATH, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(row)
    return JSONResponse({"status":"ok","message":"Thanks for your response"})

@app.get("/survey_report")
def survey_report():
    with open(CSV_PATH, newline='', encoding='utf-8') as f:
        reader = list(csv.DictReader(f))
    if not reader:
        return JSONResponse({"count":0, "message":"No responses yet"})
    # compute aggregates
    ease = [int(r['ease_of_use']) for r in reader]
    clarity = [int(r['clarity']) for r in reader]
    conf = [int(r['confidence']) for r in reader]
    rec = [int(r['recommend']) for r in reader]
    data = {
        "count": len(reader),
        "ease_mean": statistics.mean(ease),
        "clarity_mean": statistics.mean(clarity),
        "confidence_mean": statistics.mean(conf),
        "recommend_mean": statistics.mean(rec),
        "ease_std": statistics.pstdev(ease),
        "clarity_std": statistics.pstdev(clarity)
    }
    return JSONResponse(data)
