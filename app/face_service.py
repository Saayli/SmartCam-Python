import os
import cv2
import face_recognition
import numpy as np


class FaceRecognitionService:
    def __init__(self, known_faces_dir="img"):
        self.known_faces_dir = known_faces_dir
        self.encode_list_known = []
        self.class_names = []
        self._load_known_faces()

    def _load_known_faces(self):
        print("Chargement des visages connus...")
        if not os.path.exists(self.known_faces_dir):
            os.makedirs(self.known_faces_dir)

        img_list = os.listdir(self.known_faces_dir)
        for cl in img_list:
            if not cl.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            cur_person = cv2.imread(f"{self.known_faces_dir}/{cl}")
            if cur_person is None:
                continue

            cur_person = cv2.cvtColor(cur_person, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(cur_person)

            if encodings:
                self.encode_list_known.append(encodings[0])
                self.class_names.append(os.path.splitext(cl)[0].upper())

    def recognize(self, image_bytes: bytes):
        # Décodage de l'image
        nparr = np.frombuffer(image_bytes, np.uint8)
        imgS = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if imgS is None:
            raise ValueError("Image invalide")

        imgRGB = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)
        face_current_frame = face_recognition.face_locations(imgRGB)
        encode_current_frame = face_recognition.face_encodings(imgRGB, face_current_frame)

        results = []
        for encodeFace, faceLoc in zip(encode_current_frame, face_current_frame):
            name = "INCONNU"
            confidence_percent = 0.0

            if self.encode_list_known:
                matches = face_recognition.compare_faces(self.encode_list_known, encodeFace)
                face_dis = face_recognition.face_distance(self.encode_list_known, encodeFace)

                if len(face_dis) > 0:
                    match_index = np.argmin(face_dis)
                    distance = float(face_dis[match_index])
                    confidence_percent = round((1 - distance) * 100, 2)

                    if matches[match_index]:
                        name = self.class_names[match_index]

            y1, x2, y2, x1 = faceLoc
            results.append({
                "name": name,
                "confidence": confidence_percent,
                "box": {"top": y1, "right": x2, "bottom": y2, "left": x1}
            })

        return results

    def add_face(self, name: str, image_bytes: bytes):
        # Décodage de l'image
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError("Image invalide ou corrompue")

        # Conversion en RGB et recherche d'un visage
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(imgRGB)

        if not encodings:
            raise ValueError("Aucun visage détecté sur cette image. Essayez une autre photo.")

        # On nettoie et formate le nom (tout en majuscules)
        safe_name = name.strip().upper()

        # 1. Sauvegarde physique de l'image dans le dossier
        file_path = os.path.join(self.known_faces_dir, f"{safe_name}.jpg")
        cv2.imwrite(file_path, img)

        # 2. Mise à jour immédiate de la mémoire vive (RAM)
        self.encode_list_known.append(encodings[0])
        self.class_names.append(safe_name)

        return {"message": f"Visage de {safe_name} ajouté et encodé avec succès."}