from fastapi import APIRouter, File, UploadFile, HTTPException, Form
from app.face_service import FaceRecognitionService

# Création du routeur et instanciation du service métier
router = APIRouter()
face_service = FaceRecognitionService()


@router.post("/recognize")
async def recognize_face(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        # On passe simplement les données brutes à notre service
        results = face_service.recognize(contents)
        return {"faces_detected": results}

    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur interne: {str(e)}")


@router.post("/add-face")
async def add_face(name: str = Form(...), file: UploadFile = File(...)):
    try:
        contents = await file.read()
        # On passe le nom et le fichier au service métier
        result = face_service.add_face(name, contents)
        return result

    except ValueError as ve:
        # Erreur 400 si l'image est mauvaise ou ne contient pas de visage
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        # Erreur 500 pour les autres crashs
        raise HTTPException(status_code=500, detail=f"Erreur interne: {str(e)}")