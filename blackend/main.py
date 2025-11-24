import os
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import os
import joblib
import gdown
from fastapi import FastAPI



# IMPORTAR MAPEOS

from .codificacion import (
    mapServices, mapArrests, mapFIPS, mapSubstance,
    mapFreqUse, mapIncome, mapSelfHelp, mapDetnlf, mapDetcrim
)


# CARGA DEL MODELO PKL LOCAL
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "modelo_final.pkl")

# Crear carpeta si no existe
os.makedirs(MODEL_DIR, exist_ok=True)

# Si el modelo NO existe, descargarlo desde Google Drive
if not os.path.exists(MODEL_PATH):
    print(" Modelo no encontrado. Descargando desde Google Drive…")
    file_id = "1DPvGTds57i2CGVMPe0ueMXRK0XFszuZi"  # <<--- TU ID EXACTO
    url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(url, MODEL_PATH, quiet=False)
    print(" Modelo descargado correctamente.")

# Cargar el modelo completo
modelos = joblib.load(MODEL_PATH)

# Extraer los dos modelos
model_bin = modelos["modelo_binario"]
model_multi = modelos["modelo_multiclase"]


# INICIAR API
app = FastAPI()

# Permitir TODO en local
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================
# MAPEO DE RAZONES
# ============================

razones_texto = {
    2: ("Abandono del tratamiento", "Reforzar adherencia."),
    3: ("Finalización por parte del centro", "Confirmar cierre."),
    4: ("Traslado", "Coordinar proceso."),
    5: ("Encarcelado", "Activar protocolos."),
    6: ("Fallecido", "Seguir protocolos institucionales."),
    7: ("Otros", "Revisar caso.")
}

# ============================
# ENTRADA DEL FRONT
# ============================

class RegistroPaciente(BaseModel):
    services: str
    arrests: str
    stfips: str
    sub1: str
    freq1: str
    priminc: str
    freqSelfHelp: str
    detnlf: str
    detcrim: str


# ============================
# FUNCION DE CODIFICACIÓN
# ============================

def encode(form: RegistroPaciente):
    return [
        mapServices[form.services],
        mapArrests[form.arrests],
        mapFIPS[form.stfips],
        mapSubstance[form.sub1],
        mapFreqUse[form.freq1],
        mapIncome[form.priminc],
        mapSelfHelp[form.freqSelfHelp],
        mapDetnlf[form.detnlf],
        mapDetcrim[form.detcrim],
    ]

# ============================
# ENDPOINT DE TEST
# ============================

@app.get("/")
def root():
    return {"status": "API funcionando en local ✔"}

# ============================
# ENDPOINT DE PREDICCIÓN
# ============================

@app.post("/predict")
def predict(form: RegistroPaciente):
    X = np.array([encode(form)])

    pred_bin = model_bin.predict(X)[0]

    if pred_bin == 1:
        return {
            "resultado": "Completed",
            "detalle": "El paciente completará el tratamiento",
            "recomendacion": "Continuar proceso habitual"
        }

    pred_reason = int(model_multi.predict(X)[0])
    razon_texto, recomendacion = razones_texto.get(
        pred_reason, ("Motivo desconocido", "Revisar manualmente")
    )

    return {
        "resultado": "Not Completed",
        "razon_no_completado": pred_reason,
        "razon_texto": razon_texto,
        "recomendacion": recomendacion
    }

# ============================
# EJECUCIÓN LOCAL
# ============================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
