import cv2
import torch
import pickle
import numpy as np
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from facenet_pytorch import MTCNN, InceptionResnetV1

# Device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load models
mtcnn = MTCNN(
    image_size=160,
    margin=20,
    min_face_size=20,
    thresholds=[0.5, 0.6, 0.6],
    factor=0.6,
    device=device
)

resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# Load embedding database
with open("embedding_db.pkl", "rb") as f:
    embedding_db = pickle.load(f)

# Recognition threshold
THRESHOLD = 0.65

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)

    boxes, _ = mtcnn.detect(pil_image)

    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)

            face_crop = pil_image.crop((x1, y1, x2, y2))
            face_tensor = mtcnn(face_crop)

            if face_tensor is None:
                continue

            face_tensor = face_tensor.unsqueeze(0).to(device)
            embedding = resnet(face_tensor)
            embedding = embedding.detach().cpu().numpy()

            best_match = "Stranger"
            best_score = 0

            for name, db_embedding in embedding_db.items():
                score = cosine_similarity(
                    embedding,
                    db_embedding.reshape(1, -1)
                )[0][0]

                if score > best_score:
                    best_score = score
                    best_match = name

            if best_score < THRESHOLD:
                label = "Stranger"
            else:
                label = f"{best_match} ({round(best_score,2)})"

            # Draw box and label
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(
                frame,
                label,
                (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,0),
                2
            )

    cv2.imshow("Real-Time Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()