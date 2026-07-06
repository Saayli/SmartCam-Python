from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes import router

app = FastAPI(
    title="API de Reconnaissance Faciale",
    description="Microservice pour traiter les images de l'ESP32-CAM"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # En production, on mettrait l'URL exacte de ton front/back
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# On connecte le routeur à l'application principale
app.include_router(router)