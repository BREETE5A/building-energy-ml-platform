import os
import math
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(title="API ASHRAE V5 — RandomForest (ISGA)")

# Autoriser les appels locaux depuis le navigateur
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==============================================================================
# 1. CHARGEMENT DES 5 ARTEFACTS V5
# ==============================================================================
final_model_path = os.path.join(BASE_DIR, "best_model_ashrae_v5_final.pkl")
default_model_path = os.path.join(BASE_DIR, "best_model_ashrae_v5.pkl")

MODEL_PATH = final_model_path if os.path.exists(final_model_path) else default_model_path

try:
    model = joblib.load(MODEL_PATH)
    seuils_par_compteur = joblib.load(os.path.join(BASE_DIR, "seuils_compteurs_v5.pkl"))
    medians = joblib.load(os.path.join(BASE_DIR, "medians_v5.pkl"))
    bounds = joblib.load(os.path.join(BASE_DIR, "bounds_v5.pkl"))
    FEATURES = joblib.load(os.path.join(BASE_DIR, "features_v5.pkl"))
    print(f"✅ Modèle V5 chargé : {os.path.basename(MODEL_PATH)} ({len(FEATURES)} features)")
except Exception as e:
    raise RuntimeError(
        f"❌ Erreur lors du chargement des fichiers .pkl V5 : {e}\n"
        f"Vérifie que les 5 fichiers .pkl sont dans le même dossier que app_2.py ({BASE_DIR})."
    )

# ==============================================================================
# 2. SCHÉMA D'ENTRÉE (UNIQUEMENT LES VARIABLES V5)
# ==============================================================================
class BatimentInput(BaseModel):
    primary_use: str = Field(..., example="Education")
    square_feet: float = Field(..., gt=0, example=50000)
    air_temperature: float = Field(..., example=22.0)
    dew_temperature: float = Field(..., example=10.0)
    precip_depth_1_hr: float = Field(default=0.0, ge=0, example=0.0)
    sea_level_pressure: float = Field(..., example=1013.0)
    wind_speed: float = Field(..., ge=0, example=3.0)
    wind_direction: float = Field(..., ge=0, le=360, example=180.0)
    hour: int = Field(..., ge=0, le=23, example=14)
    dayofweek: int = Field(..., ge=0, le=6, example=2)
    month: int = Field(..., ge=1, le=12, example=6)

# ==============================================================================
# 3. ROUTES
# ==============================================================================
@app.get("/")
def serve_interface():
    """Sert le fichier interface3.html (ou interface.html) à la racine."""
    for filename in ("interface3.html", "interface.html"):
        path = os.path.join(BASE_DIR, filename)
        if os.path.exists(path):
            return FileResponse(path, media_type="text/html")
    raise HTTPException(
        status_code=404,
        detail="Fichier interface3.html introuvable dans le dossier du serveur."
    )

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": os.path.basename(MODEL_PATH),
        "nb_features": len(FEATURES),
        "seuils_q3": seuils_par_compteur,
    }

@app.post("/predict")
def predict(data: BatimentInput):
    """Prédit la consommation et le statut de pic (Méthode 1 : 0% contradiction) pour les 4 compteurs."""
    # Transformations V5
    log_sq = math.log1p(max(0.0, data.square_feet))
    hour_rad = 2.0 * math.pi * data.hour / 24.0
    wind_rad = 2.0 * math.pi * data.wind_direction / 360.0

    # Base de features identique aux 4 compteurs
    base_row = {col: medians.get(col, 0.0) for col in FEATURES}

    base_row["log_square_feet"] = log_sq
    base_row["air_temperature"] = data.air_temperature
    base_row["dew_temperature"] = data.dew_temperature
    base_row["precip_depth_1_hr"] = data.precip_depth_1_hr
    base_row["sea_level_pressure"] = data.sea_level_pressure
    base_row["wind_speed"] = data.wind_speed
    base_row["hour_sin"] = math.sin(hour_rad)
    base_row["hour_cos"] = math.cos(hour_rad)
    base_row["wind_sin"] = math.sin(wind_rad)
    base_row["wind_cos"] = math.cos(wind_rad)
    base_row["dayofweek"] = data.dayofweek
    base_row["month"] = data.month

    # Encodage One-Hot de primary_use
    for col in FEATURES:
        if col.startswith("use_"):
            base_row[col] = 0
    use_col = f"use_{data.primary_use}"
    if use_col in base_row:
        base_row[use_col] = 1

    # Application des bornes [1%, 99%] calculées sur le Train
    for col, lim in bounds.items():
        if col in base_row:
            base_row[col] = float(np.clip(base_row[col], lim["min"], lim["max"]))

    # Construction du batch de 4 lignes (1 ligne par compteur : 0, 1, 2, 3)
    rows = []
    for m in range(4):
        r = base_row.copy()
        for k in range(4):
            r[f"meter_{k}"] = 1 if k == m else 0
        rows.append(r)

    X_pred = pd.DataFrame(rows)[FEATURES]

    # Prédiction en log1p puis retour à l'échelle réelle (expm1)
    preds_log = model.predict(X_pred)
    preds_raw = np.expm1(np.clip(preds_log, 0, None))

    compteurs = []
    seuils = []
    for m in range(4):
        conso = float(preds_raw[m])
        # Gère les clés entières ou chaînes dans seuils_compteurs_v5.pkl
        seuil_val = (
            seuils_par_compteur[m]
            if isinstance(seuils_par_compteur, (list, tuple))
            else seuils_par_compteur.get(m, seuils_par_compteur.get(str(m), 0.0))
        )
        seuil_q3 = float(seuil_val)
        est_pic = bool(conso >= seuil_q3)  # Méthode 1 : 0% contradiction
        seuils.append(round(seuil_q3, 2))
        compteurs.append({
            "meter": m,
            "conso": round(conso, 2),
            "seuil": round(seuil_q3, 2),
            "pic": est_pic,
        })

    return {
        "compteurs": compteurs,
        "seuils": seuils,
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)