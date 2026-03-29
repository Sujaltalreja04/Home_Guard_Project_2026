import cv2
import torch
import pickle
import numpy as np
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from facenet_pytorch import MTCNN, InceptionResnetV1
from fastapi import FastAPI, File, UploadFile, Header, HTTPException, status
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
import threading
import time
from datetime import datetime
import os
import gc
import asyncio
import smtplib
import json
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import base64
import sqlite3
import requests
from openai import OpenAI
from pydantic import BaseModel
import logging
from typing import Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_env_file():
    env_path = os.path.join(os.path.dirname(__file__), '.env')
    if os.path.exists(env_path):
        try:
            with open(env_path, 'r') as f:
                for line in f:
                    if line.strip() and not line.startswith('#'):
                        if '=' in line:
                            k, v = line.split('=', 1)
                            os.environ[k.strip()] = v.strip().strip('"\'')
            logger.info(".env file loaded")
        except Exception as e:
            logger.warning(f"Could not load .env file: {e}")
    else:
        logger.info("No .env file found - using environment variables")

load_env_file()

# Get API Key for authentication
API_KEY = os.environ.get("API_KEY", "")
if not API_KEY:
    logger.warning("⚠️ WARNING: No API_KEY set in environment - endpoints will be unprotected!")

def verify_api_key(x_api_key: str = Header(...)):
    """Verify API key for protected endpoints"""
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")
    return x_api_key

def init_db():
    try:
        conn = sqlite3.connect("events.db")
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS events 
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      timestamp TEXT,
                      name TEXT,
                      confidence REAL,
                      is_stranger BOOLEAN,
                      description TEXT,
                      threat_level INTEGER)''')
        conn.commit()
        conn.close()
        logger.info("Database initialized")
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")
        raise

init_db()

app = FastAPI(title="Face Recognition Security API", version="1.0.0")

# Configure CORS - restrict in production
ALLOWED_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "*").split(",")
if ALLOWED_ORIGINS == ["*"]:
    logger.warning("⚠️ WARNING: CORS is open to all origins - restrict in production!")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

# Device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
logger.info(f"Using device: {device}")

# Load models
logger.info(f"Loading models on device: {device}")
try:
    mtcnn = MTCNN(
    image_size=160,
    margin=20,
    min_face_size=20,
    thresholds=[0.6, 0.7, 0.7],  # Higher thresholds = faster, fewer false positives
    factor=0.7,  # Larger factor = faster
    device=device
)

    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
    logger.info("Models loaded successfully")
except Exception as e:
    logger.error(f"Failed to load models: {e}")
    raise

# Load embedding database
try:
    # Try multiple paths for cloud compatibility
    embdb_paths = ["embedding_db.pkl", "/app/embedding_db.pkl", "./embedding_db.pkl"]
    embedding_db = None
    for path in embdb_paths:
        if os.path.exists(path):
            with open(path, "rb") as f:
                embedding_db = pickle.load(f)
            logger.info(f"Embedding database loaded from {path}")
            break
    if embedding_db is None:
        logger.error("❌ embedding_db.pkl not found in any expected location")
        raise FileNotFoundError("embedding_db.pkl is required for face recognition")
except Exception as e:
    logger.error(f"Failed to load embedding database: {e}")
    raise

# Recognition threshold
THRESHOLD = 0.65

# Email Alert Configuration
class AlertConfig:
    def __init__(self):
        self.enabled = False
        self.smtp_server = os.environ.get("MAIL_HOST", "smtp.gmail.com")
        self.smtp_port = int(os.environ.get("MAIL_PORT", 587))
        self.email_address = os.environ.get("MAIL_USERNAME", "")
        self.email_password = os.environ.get("MAIL_PASSWORD", "")
        self.sender_address = os.environ.get("MAIL_FROM_ADDRESS", "")
        self.sender_name = os.environ.get("MAIL_FROM_NAME", "Face Recognition System")
        self.recipient_email = ""
        self.alert_cooldown = 60  # seconds between alerts for same person
        self.last_alert_time = {}
    
    def to_dict(self):
        return {
            "enabled": self.enabled,
            "smtp_server": self.smtp_server,
            "smtp_port": self.smtp_port,
            "email_address": self.email_address,
            "has_password": bool(self.email_password),
            "recipient_email": self.recipient_email,
            "alert_cooldown": self.alert_cooldown
        }

alert_config = AlertConfig()
detection_history = []  # Store detection history

# Load alert config from file if exists
def load_alert_config():
    """Load alert configuration from JSON file"""
    try:
        if os.path.exists("alert_config.json"):
            with open("alert_config.json", "r") as f:
                config_data = json.load(f)
                alert_config.enabled = config_data.get("enabled", False)
                alert_config.smtp_server = config_data.get("smtp_server", "smtp.gmail.com")
                alert_config.smtp_port = config_data.get("smtp_port", 587)
                alert_config.email_address = config_data.get("email_address", "")
                alert_config.email_password = config_data.get("email_password", "")
                alert_config.recipient_email = config_data.get("recipient_email", "")
                alert_config.alert_cooldown = config_data.get("alert_cooldown", 60)
                logger.info("Alert config loaded from file")
    except Exception as e:
        logger.error(f"Error loading alert config: {e}")

def save_alert_config():
    """Save alert configuration to JSON file"""
    try:
        with open("alert_config.json", "w") as f:
            json.dump({
                "enabled": alert_config.enabled,
                "smtp_server": alert_config.smtp_server,
                "smtp_port": alert_config.smtp_port,
                "email_address": alert_config.email_address,
                "email_password": alert_config.email_password,
                "recipient_email": alert_config.recipient_email,
                "alert_cooldown": alert_config.alert_cooldown
            }, f, indent=2)
        logger.info("Alert config saved to file")
    except Exception as e:
        logger.error(f"Error saving alert config: {e}")

# Load config at startup
load_alert_config()

# Global variables
frame_lock = threading.Lock()
current_frame = None
detection_results = []
is_running = False
cap = None
processing_thread = None

def analyze_stranger_with_llm(frame_img):
    """Analyze stranger image using meta-llama via OpenRouter."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key or frame_img is None:
        return "<p style='color: #666;'><em>LLM Insights unavailable. Add OPENROUTER_API_KEY to .env to enable.</em></p>"
    
    try:
        client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
        response = client.chat.completions.create(
            extra_headers={"HTTP-Referer": os.environ.get("SITE_URL", "http://localhost:8000"), "X-OpenRouter-Title": "Security Dashboard"},
            extra_body={},
            model="meta-llama/llama-3.2-3b-instruct:free",
            messages=[{"role": "user", "content": "You are a smart home security AI. An unrecognized person was detected at the front door. Briefly describe what the security system should do and give 2 short recommendations for the homeowner."}]
        )
        html_output = response.choices[0].message.content.replace('\n', '<br>')
        return f"<div style='background-color:#1a1d24;padding:15px;border-radius:8px;border-left:5px solid #10b981;font-size:14px;line-height:1.5;color:#d1d5db;'><strong>🤖 AI Analysis:</strong><br><br>{html_output}</div>"
    except Exception as e:
        logger.error(f"LLM Error: {e}")
        return "<p style='color: #666;'><em>LLM analysis failed or timed out.</em></p>"

def send_alert_email(person_name, confidence, frame_img=None):
    """Send alert email with screenshot"""
    if not alert_config.enabled or not alert_config.email_address or not alert_config.recipient_email:
        return False
    
    try:
        # Check cooldown
        last_time = alert_config.last_alert_time.get(person_name, 0)
        if time.time() - last_time < alert_config.alert_cooldown:
            return False
        
        alert_config.last_alert_time[person_name] = time.time()
        
        # Create email
        msg = MIMEMultipart()
        msg['From'] = f"{alert_config.sender_name} <{alert_config.sender_address or alert_config.email_address}>"
        msg['To'] = alert_config.recipient_email
        msg['Subject'] = f"🚨 STRANGER ALERT - {person_name} ({confidence:.2%} confidence)"
        
            # Email body
        body = f"""
<html>
  <head>
    <style>
      body {{ font-family: 'Inter', 'Segoe UI', Tahoma, Verdana, sans-serif; background-color: #f4f6f9; padding: 20px; }}
      .container {{ max-width: 600px; margin: 0 auto; background-color: #ffffff; border-radius: 12px; overflow: hidden; box-shadow: 0 8px 30px rgba(0,0,0,0.12); }}
      .header {{ background: linear-gradient(135deg, #d32f2f 0%, #ff5252 100%); color: #ffffff; padding: 25px; text-align: center; }}
      .header h2 {{ margin: 0; font-size: 26px; text-transform: uppercase; letter-spacing: 2px; text-shadow: 1px 1px 3px rgba(0,0,0,0.3); }}
      .content {{ padding: 35px; }}
      .alert-box {{ background-color: #ffebee; border-left: 5px solid #d32f2f; padding: 18px; margin-bottom: 30px; border-radius: 6px; }}
      .alert-box p {{ margin: 5px 0; font-size: 17px; color: #b71c1c; font-weight: 500; }}
      .detail-row {{ display: flex; justify-content: space-between; border-bottom: 1px solid #eeeeee; padding: 12px 0; }}
      .detail-label {{ font-weight: 600; color: #555555; text-transform: uppercase; font-size: 13px; }}
      .detail-value {{ font-weight: bold; color: #222222; font-size: 15px; }}
      .image-container {{ text-align: center; margin-top: 30px; background: #000000; padding: 15px; border-radius: 10px; box-shadow: inset 0 0 10px rgba(0,0,0,0.5); }}
      .image-container img {{ max-width: 100%; border-radius: 6px; border: 2px solid #444444; }}
      .footer {{ background-color: #f8f9fa; padding: 20px; text-align: center; font-size: 13px; color: #777777; border-top: 1px solid #eeeeee; }}
    </style>
  </head>
  <body>
    <div class="container">
      <div class="header">
        <h2>🚨 Security Bot Alert</h2>
      </div>
      <div class="content">
        <div class="alert-box">
          <p>⚠️ UNRECOGNIZED INDIVIDUAL DETECTED</p>
        </div>
        
        <div class="detail-row">
          <span class="detail-label">Status</span>
          <span class="detail-value" style="color: #d32f2f;">Stranger Detected</span>
        </div>
        <div class="detail-row">
          <span class="detail-label">Match Confidence</span>
          <span class="detail-value">{confidence:.2%}</span>
        </div>
        <div class="detail-row">
          <span class="detail-label">Time of Detection</span>
          <span class="detail-value">{datetime.now().strftime('%B %d, %Y at %I:%M:%S %p')}</span>
        </div>
        
        <div style="margin-top: 25px;">
          {analyze_stranger_with_llm(frame_img)}
        </div>
        
        <p style="margin-top: 30px; color: #555; text-align: center; font-weight: 600; text-transform: uppercase;">Captured Snapshot</p>
        <div class="image-container">
          <img src="cid:stranger.jpg" alt="Stranger Frame">
        </div>
      </div>
      <div class="footer">
        Automated message from your Residential Face Recognition AI System.
      </div>
    </div>
  </body>
</html>
"""
        msg.attach(MIMEText(body, 'html'))
        
        # Attach screenshot if available
        if frame_img is not None:
            _, buffer = cv2.imencode('.jpg', frame_img)
            img_data = buffer.tobytes()
            
            image = MIMEImage(img_data, name='stranger.jpg')
            image.add_header('Content-ID', '<stranger.jpg>')
            image.add_header('Content-Disposition', 'inline', filename='stranger.jpg')
            msg.attach(image)
        
        # Send email
        with smtplib.SMTP(alert_config.smtp_server, alert_config.smtp_port) as server:
            server.starttls()
            server.login(alert_config.email_address, alert_config.email_password)
            server.send_message(msg)
        
        logger.info(f"Alert email sent for {person_name}")
        return True
        
    except Exception as e:
        logger.error(f"Error sending alert email: {e}")
        return False

def background_threat_analysis(event_id, frame_bgr):
    """Store basic description in DB — image analysis disabled (text model only)."""
    try:
        desc = "Stranger detected at entry point. Manual review recommended."
        level = 5  # Default mid threat level
        conn = sqlite3.connect("events.db")
        c = conn.cursor()
        c.execute("UPDATE events SET description = ?, threat_level = ? WHERE id = ?", (desc, level, event_id))
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"Threat DB Update Error: {e}")

def log_detection(person_name, confidence, is_stranger, frame_img=None):
    """Log detection to history, database, and trigger alerts"""
    global detection_history
    
    # Save to SQLite
    event_timestamp = datetime.now().isoformat()
    init_desc = "Awaiting AI Analysis..." if is_stranger and frame_img is not None and os.environ.get("OPENROUTER_API_KEY") else ("Stranger Detected" if is_stranger else "Known Person")
    try:
        conn = sqlite3.connect("events.db")
        c = conn.cursor()
        c.execute("INSERT INTO events (timestamp, name, confidence, is_stranger, description, threat_level) VALUES (?, ?, ?, ?, ?, ?)",
                  (event_timestamp, person_name, float(confidence), is_stranger, init_desc, 0))
        event_id = c.lastrowid
        conn.commit()
        conn.close()
        
        if is_stranger and frame_img is not None and os.environ.get("OPENROUTER_API_KEY"):
            threading.Thread(target=background_threat_analysis, args=(event_id, frame_img.copy()), daemon=True).start()
    except Exception as e:
        logger.error(f"DB Insert Error: {e}")
    
    detection_entry = {
        "timestamp": event_timestamp,
        "name": person_name,
        "confidence": float(confidence),
        "is_stranger": is_stranger,
        "frame_base64": None
    }
    
    # Save screenshot for strangers
    if is_stranger and frame_img is not None:
        _, buffer = cv2.imencode('.jpg', frame_img)
        detection_entry["frame_base64"] = base64.b64encode(buffer.tobytes()).decode('utf-8')
    
    detection_history.append(detection_entry)
    
    # Keep only last 1000 detections
    if len(detection_history) > 1000:
        detection_history.pop(0)
    
    # Send email alert for strangers
    if is_stranger and alert_config.enabled:
        send_alert_email(person_name, confidence, frame_img)

def capture_and_process():
    """Capture frames from local webcam for backend streaming (optional)"""
    global current_frame, detection_results, is_running, cap
    
    try:
        # Try multiple camera indices
        for camera_idx in [0, 1, 2]:
            cap = cv2.VideoCapture(camera_idx)
            if cap.isOpened():
                logger.info(f"Webcam opened at index {camera_idx}")
                break
        else:
            logger.warning("Could not open webcam on any index - backend will only process frontend frames")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffer for real-time
        
    except Exception as e:
        logger.error(f"ERROR opening webcam: {e}")
        return
    
    while is_running:
        try:
            ret, frame = cap.read()
            if not ret:
                logger.debug("Failed to read frame, retrying...")
                time.sleep(0.5)
                continue
            
            frame = cv2.resize(frame, (480, 360))
            
            with frame_lock:
                current_frame = frame.copy()
            
            time.sleep(0.015)  # ~67 FPS
        except Exception as e:
            logger.error(f"Capture loop error: {e}")
            time.sleep(0.1)
            break
    
    if cap:
        cap.release()
    logger.info("Capture thread ended")

def generate_frames():
    """Stream frames from global current_frame"""
    global current_frame
    
    logger.info("Streaming started")
    frame_count = 0
    
    while is_running:
        with frame_lock:
            if current_frame is None:
                time.sleep(0.01)
                continue
            frame = current_frame.copy()
        
        try:
            _, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            frame_count += 1
            if frame_count % 300 == 0:
                logger.debug(f"Streamed {frame_count} frames")
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n'
                   b'Content-Length: ' + f"{len(frame_bytes)}".encode() + b'\r\n\r\n' + frame_bytes + b'\r\n')
        except Exception as e:
            logger.error(f"Error encoding frame: {e}")
        
        time.sleep(0.015)  # ~67 FPS

@app.get("/health")
async def health_check():
    """Health check endpoint for monitoring"""
    return {
        "status": "healthy",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/")
async def root():
    """Serve the main UI"""
    html_file = os.path.join(os.path.dirname(__file__), "index.html")
    if os.path.exists(html_file):
        return FileResponse(html_file)
    return {"message": "Face Recognition API", "status": "running" if is_running else "stopped", "version": "1.0.0"}

@app.post("/start")
async def start_recognition():
    global is_running, processing_thread
    
    if is_running:
        logger.info("Recognition already running")
        return {"status": "already running"}
    
    is_running = True
    
    # Start the capture thread if not already running
    if processing_thread is None or not processing_thread.is_alive():
        processing_thread = threading.Thread(target=capture_and_process, daemon=True)
        processing_thread.start()
        logger.info("Capture thread started")
    
    logger.info("Recognition started")
    return {"status": "started"}

@app.post("/stop")
async def stop_recognition():
    global is_running
    is_running = False
    logger.info("Recognition stopped")
    return {"status": "stopped"}

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/detections")
async def get_detections():
    """Get current detection results"""
    with frame_lock:
        # Convert detection results to ensure JSON serializability
        safe_detections = []
        for d in detection_results:
            safe_detections.append({
                "name": str(d.get("name", "Unknown")),
                "confidence": float(d.get("confidence", 0)),
                "is_stranger": bool(d.get("is_stranger", True)),
                "timestamp": str(d.get("timestamp", datetime.now().isoformat()))
            })
        
        return {
            "detections": safe_detections,
            "timestamp": datetime.now().isoformat(),
            "count": len(safe_detections),
            "strangers": sum(1 for d in safe_detections if d["is_stranger"])
        }

@app.get("/frame")
async def get_frame():
    """Get current frame as JPEG"""
    with frame_lock:
        if current_frame is None:
            # Return a blank frame if not capturing
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(blank, "Waiting for video...", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            _, buffer = cv2.imencode('.jpg', blank)
        else:
            _, buffer = cv2.imencode('.jpg', current_frame)
    
    return Response(content=buffer.tobytes(), media_type="image/jpeg")

@app.get("/status")
async def get_status():
    """Get current system status"""
    return {
        "running": is_running,
        "device": device,
        "threshold": THRESHOLD,
        "known_residents": list(embedding_db.keys()),
        "num_known": len(embedding_db)
    }

@app.post("/process_frame")
async def process_frame(frame: UploadFile = File(...)):
    """Process a frame from the frontend (no semaphore blocking)"""
    
    try:
        # Read and cleanup
        contents = await frame.read()
        nparr = np.frombuffer(contents, np.uint8)
        frame_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        del contents
        del nparr
        gc.collect()
        
        if frame_img is None:
            blank = np.zeros((360, 480, 3), dtype=np.uint8)
            _, buffer = cv2.imencode('.jpg', blank)
            return Response(content=buffer.tobytes(), media_type="image/jpeg")
        
        # Reduce frame size for faster processing and less memory
        frame_img = cv2.resize(frame_img, (480, 360))
        
        # Process frame
        rgb = cv2.cvtColor(frame_img, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        
        results = []
        try:
            # MTCNN detection
            boxes, probs = mtcnn.detect(pil_image, landmarks=False)
        except Exception as e:
            logger.error(f"MTCNN detection error: {e}")
            boxes = None
        
        if boxes is not None and len(boxes) > 0:
            # Batch processing for multiple faces
            face_tensors = []
            face_coords = []
            
            for box in boxes:
                try:
                    x1, y1, x2, y2 = [int(b) for b in box[:4]]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(frame_img.shape[1], x2), min(frame_img.shape[0], y2)
                    
                    # Extract face region from BGR frame
                    face_crop_bgr = frame_img[y1:y2, x1:x2]
                    if face_crop_bgr.size == 0:
                        continue
                    
                    # Convert to RGB
                    face_crop_rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
                    face_crop_pil = Image.fromarray(face_crop_rgb)
                    
                    # Resize to 160x160 (model input size)
                    face_crop_resized = face_crop_pil.resize((160, 160))
                    
                    # Convert to tensor and normalize
                    face_tensor = torch.from_numpy(np.array(face_crop_resized)).permute(2, 0, 1).float()
                    face_tensor = (face_tensor - 127.5) / 128.0  # Normalize
                    
                    face_tensors.append(face_tensor)
                    face_coords.append((x1, y1, x2, y2))
                except Exception as e:
                    continue
            
            # Batch inference on GPU
            if face_tensors:
                try:
                    # Stack all face tensors for batch processing
                    batch_tensors = torch.stack(face_tensors).to(device)
                    
                    with torch.no_grad():
                        embeddings = resnet(batch_tensors)
                    
                    embeddings_np = embeddings.detach().cpu().numpy()
                    del batch_tensors
                    del embeddings
                    torch.cuda.empty_cache() if device == 'cuda' else None
                    
                    # Recognize each face
                    for embedding_np, (x1, y1, x2, y2) in zip(embeddings_np, face_coords):
                        best_match = "Stranger"
                        best_score = 0
                        
                        for name, db_embedding in embedding_db.items():
                            score = cosine_similarity(
                                embedding_np.reshape(1, -1),
                                db_embedding.reshape(1, -1)
                            )[0][0]
                            
                            if score > best_score:
                                best_score = score
                                best_match = name
                        
                        if best_score < THRESHOLD:
                            person_name = "Unknown"
                            label = "Stranger"
                            color = (0, 0, 255)  # Red
                            is_stranger = True
                        else:
                            person_name = best_match
                            label = f"{best_match} ({best_score:.2f})"
                            color = (0, 255, 0)  # Green
                            is_stranger = False
                        
                        # Extract face crop for logging
                        face_crop_img = frame_img[y1:y2, x1:x2] if y1 < y2 and x1 < x2 else None
                        
                        results.append({
                            "name": person_name,
                            "confidence": float(best_score),
                            "is_stranger": is_stranger,
                            "timestamp": datetime.now().isoformat()
                        })
                        
                        # Log detection and trigger alerts
                        log_detection(person_name, best_score, is_stranger, face_crop_img)
                        
                        cv2.rectangle(frame_img, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(
                            frame_img,
                            label,
                            (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2
                        )
                    
                    del embeddings_np
                    
                except Exception as e:
                    logger.error(f"Batch processing error: {e}")
        
        # Update global results
        with frame_lock:
            detection_results.clear()
            detection_results.extend(results)
        
        # Encode frame to JPEG with reduced quality
        _, buffer = cv2.imencode('.jpg', frame_img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        response_data = buffer.tobytes()
        
        # Cleanup
        del frame_img
        del pil_image
        del rgb
        
        return Response(content=response_data, media_type="image/jpeg")
        
    except Exception as e:
        logger.error(f"Error processing frame: {e}", exc_info=True)
        blank = np.zeros((360, 480, 3), dtype=np.uint8)
        _, buffer = cv2.imencode('.jpg', blank)
        return Response(content=buffer.tobytes(), media_type="image/jpeg")

# Alert endpoints
@app.get("/alert/config")
async def get_alert_config():
    """Get current alert configuration"""
    return alert_config.to_dict()

@app.post("/alert/config")
async def set_alert_config(config: dict, api_key: str = Header(None)):
    """Update alert configuration"""
    if API_KEY and api_key != API_KEY:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")
    try:
        if "enabled" in config:
            alert_config.enabled = bool(config["enabled"])
        if "smtp_server" in config:
            alert_config.smtp_server = str(config["smtp_server"])
        if "smtp_port" in config:
            alert_config.smtp_port = int(config["smtp_port"])
        if "email_address" in config:
            alert_config.email_address = str(config["email_address"])
        if "email_password" in config:
            alert_config.email_password = str(config["email_password"])
        if "recipient_email" in config:
            alert_config.recipient_email = str(config["recipient_email"])
        if "alert_cooldown" in config:
            alert_config.alert_cooldown = int(config["alert_cooldown"])
        
        save_alert_config()
        
        logger.info("Alert config updated")
        return {"status": "success", "config": alert_config.to_dict()}
    except Exception as e:
        logger.error(f"Error updating alert config: {e}")
        return {"status": "error", "message": str(e)}

@app.post("/alert/test-email")
async def test_email(api_key: str = Header(None)):
    """Send a test email to verify SMTP settings"""
    if API_KEY and api_key != API_KEY:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")
    try:
        if not alert_config.email_address or not alert_config.recipient_email:
            return {"status": "error", "message": "Email address not configured"}
        
        msg = MIMEMultipart()
        msg['From'] = f"{alert_config.sender_name} <{alert_config.sender_address or alert_config.email_address}>"
        msg['To'] = alert_config.recipient_email
        msg['Subject'] = "Test Email - Face Recognition System"
        
        body = f"""
<html>
  <body style="font-family: Arial; background-color: #f5f5f5; padding: 20px;">
    <div style="background-color: #fff; border-radius: 10px; padding: 20px; box-shadow: 0 2px 5px rgba(0,0,0,0.1);">
      <h2 style="color: #4CAF50;">✓ Test Email Successful</h2>
      <p>Your SMTP configuration is working correctly!</p>
      <p><strong>Time:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    </div>
  </body>
</html>
"""
        msg.attach(MIMEText(body, 'html'))
        
        with smtplib.SMTP(alert_config.smtp_server, alert_config.smtp_port) as server:
            server.starttls()
            server.login(alert_config.email_address, alert_config.email_password)
            server.send_message(msg)
        
        return {"status": "success", "message": "Test email sent successfully"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/alert/history")
async def get_detection_history(limit: int = 100):
    """Get detection history"""
    return {
        "history": detection_history[-limit:],
        "total": len(detection_history)
    }

class ChatQuery(BaseModel):
    query: str

# Rate limiting for LLM calls
last_llm_call_time = 0
LLM_RATE_LIMIT_SECONDS = 8  # 8 seconds between calls = max 7.5 req/min (safe for 8 req/min limit)

@app.get("/api/database")
async def get_database_events(limit: int = 50):
    """Fetch structured SQLite database logs"""
    try:
        conn = sqlite3.connect("events.db")
        c = conn.cursor()
        c.execute("SELECT id, timestamp, name, confidence, is_stranger, description, threat_level FROM events ORDER BY id DESC LIMIT ?", (limit,))
        rows = c.fetchall()
        conn.close()
        
        events = []
        for r in rows:
            events.append({
                "id": r[0],
                "timestamp": r[1],
                "name": r[2],
                "confidence": r[3],
                "is_stranger": bool(r[4]),
                "description": r[5],
                "threat_level": r[6]
            })
        return {"status": "success", "events": events}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/api/chat")
async def chat_with_events(payload: ChatQuery):
    """Chat with the AI about recent database events"""
    global last_llm_call_time
    
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        return {"response": "Please add OPENROUTER_API_KEY to your .env file.", "status": "error"}
    
    # Rate limiting check
    current_time = time.time()
    time_since_last_call = current_time - last_llm_call_time
    if time_since_last_call < LLM_RATE_LIMIT_SECONDS:
        wait_time = LLM_RATE_LIMIT_SECONDS - time_since_last_call
        logger.warning(f"LLM rate limit: {wait_time:.1f}s wait required")
        return {
            "response": f"⏳ Rate limited. Please wait {wait_time:.0f}s before your next question (8 req/min free tier limit).",
            "status": "rate_limited",
            "retry_after": wait_time
        }
    
    try:
        conn = sqlite3.connect("events.db")
        c = conn.cursor()
        c.execute("SELECT timestamp, name, is_stranger, description, threat_level FROM events ORDER BY id DESC LIMIT 200")
        rows = c.fetchall()
        conn.close()
        
        context_lines = []
        for r in rows:
            status = "Stranger" if r[2] else "Recognized"
            context_lines.append(f"[{r[0]}] {r[1]} ({status}) - Threat: {r[4]}/10 - Notes: {r[3]}")
        
        context_text = "\n".join(context_lines) or "No events logged yet."
            
        prompt = (
            "You are a Smart Security AI Assistant. Using the following recent event logs from the security camera, "
            "answer the user's question concisely and accurately. Keep responses under 150 words.\n\n"
            "Event Logs:\n"
            f"{context_text}\n\n"
            f"User Question: {payload.query}"
        )
        
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
        
        # Update rate limit timestamp BEFORE making the call
        last_llm_call_time = current_time
        logger.info(f"LLM call made at {current_time}")
        
        try:
            response = client.chat.completions.create(
                extra_headers={
                    "HTTP-Referer": os.environ.get("SITE_URL", "http://localhost:8000"),
                    "X-OpenRouter-Title": "Residential Security Dashboard",
                },
                extra_body={},
                model="meta-llama/llama-3.2-3b-instruct:free",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=200
            )
            msg = response.choices[0].message
            answer = msg.content or "No response"
            logger.info("LLM response received successfully")
            return {"response": answer, "status": "success"}
        except Exception as e:
            err = str(e)
            if "429" in err:
                logger.warning("LLM API returned 429 rate limit error")
                return {
                    "response": "⏳ OpenRouter API is busy (8 req/min free tier limit). Please wait 10-15 seconds before trying again.",
                    "status": "rate_limited",
                    "retry_after": 15
                }
            logger.error(f"LLM API error: {err}")
            return {"response": f"AI service error. Please try again later.", "status": "error"}
        
    except Exception as e:
        logger.error(f"Error querying AI memory: {e}")
        return {"response": f"Error: Could not fetch event logs", "status": "error"}

@app.get("/alert/strangers")
async def get_stranger_history(limit: int = 50):
    """Get only stranger detections"""
    strangers = [d for d in detection_history if d["is_stranger"]]
    return {
        "strangers": strangers[-limit:],
        "total": len(strangers)
    }

@app.delete("/alert/history")
async def clear_detection_history(api_key: str = Header(None)):
    """Clear detection history"""
    if API_KEY and api_key != API_KEY:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")
    global detection_history
    detection_history.clear()
    logger.info("Detection history cleared")
    return {"status": "success", "message": "Detection history cleared"}

@app.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):
    """Upload and analyze an image for face recognition"""
    print(f"[UPLOAD] Starting upload processing for file: {file.filename}")
    
    try:
        # Read image
        print(f"[UPLOAD] Reading file contents...")
        contents = await file.read()
        if not contents:
            print(f"[UPLOAD] ERROR: File is empty")
            return {
                "status": "error",
                "message": "File is empty"
            }
        
        try:
            nparr = np.frombuffer(contents, np.uint8)
            frame_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame_img is None:
                print(f"[UPLOAD] ERROR: cv2.imdecode returned None - invalid image format")
                return {
                    "status": "error",
                    "message": "Invalid image file format"
                }
            
            print(f"[UPLOAD] Image decoded: {frame_img.shape}")
        except Exception as decode_err:
            print(f"[UPLOAD] ERROR decoding image: {decode_err}")
            import traceback
            traceback.print_exc()
            return {
                "status": "error",
                "message": f"Failed to decode image: {str(decode_err)}"
            }
        
        # Resize for processing
        print(f"[UPLOAD] Resizing image...")
        frame_img = cv2.resize(frame_img, (480, 360))
        
        # Convert to RGB and PIL
        print(f"[UPLOAD] Converting to RGB...")
        rgb = cv2.cvtColor(frame_img, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        
        results = []
        annotated_frame = frame_img.copy()
        
        try:
            # Detect faces
            print(f"[UPLOAD] Running MTCNN face detection...")
            boxes, _ = mtcnn.detect(pil_image, landmarks=False)
            print(f"[UPLOAD] MTCNN detection result: {boxes is not None}, boxes count: {len(boxes) if boxes is not None else 0}")
            
            if boxes is not None and len(boxes) > 0:
                face_tensors = []
                face_coords = []
                
                print(f"[UPLOAD] Processing {len(boxes)} detected faces...")
                for idx, box in enumerate(boxes):
                    try:
                        x1, y1, x2, y2 = [int(b) for b in box[:4]]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(frame_img.shape[1], x2), min(frame_img.shape[0], y2)
                        
                        # Extract face region from BGR frame
                        face_crop_bgr = frame_img[y1:y2, x1:x2]
                        if face_crop_bgr.size == 0:
                            print(f"[UPLOAD]   Face {idx}: invalid crop size")
                            continue
                        
                        # Convert to RGB
                        face_crop_rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
                        face_crop_pil = Image.fromarray(face_crop_rgb)
                        
                        # Resize to 160x160 (MTCNN requirement)
                        face_crop_resized = face_crop_pil.resize((160, 160))
                        
                        # Convert to tensor and normalize
                        face_tensor = torch.from_numpy(np.array(face_crop_resized)).permute(2, 0, 1).float()
                        face_tensor = (face_tensor - 127.5) / 128.0  # Normalize
                        
                        face_tensors.append(face_tensor)
                        face_coords.append((x1, y1, x2, y2))
                        print(f"[UPLOAD]   Face {idx}: tensor prepared, shape {face_tensor.shape}")
                    except Exception as face_err:
                        print(f"[UPLOAD]   Face {idx} error: {face_err}")
                        import traceback
                        traceback.print_exc()
                        continue
                
                # Process faces in batch
                if face_tensors:
                    print(f"[UPLOAD] Batch processing {len(face_tensors)} face tensors...")
                    try:
                        batch_tensors = torch.stack(face_tensors).to(device)
                        print(f"[UPLOAD] Batch tensor created: shape {batch_tensors.shape} on device {device}")
                        
                        with torch.no_grad():
                            embeddings = resnet(batch_tensors)
                        
                        print(f"[UPLOAD] Embeddings computed: shape {embeddings.shape}")
                        embeddings_np = embeddings.detach().cpu().numpy()
                        del batch_tensors
                        del embeddings
                        torch.cuda.empty_cache() if device == 'cuda' else None
                        
                        # Recognize each face
                        for idx, (embedding_np, (x1, y1, x2, y2)) in enumerate(zip(embeddings_np, face_coords)):
                            best_match = "Stranger"
                            best_score = 0
                            
                            for name, db_embedding in embedding_db.items():
                                score = cosine_similarity(
                                    embedding_np.reshape(1, -1),
                                    db_embedding.reshape(1, -1)
                                )[0][0]
                                
                                if score > best_score:
                                    best_score = score
                                    best_match = name
                            
                            is_stranger = bool(best_score < THRESHOLD)
                            
                            if is_stranger:
                                label = "Stranger"
                                color = (0, 0, 255)  # Red
                            else:
                                label = f"{best_match} ({best_score:.2f})"
                                color = (0, 255, 0)  # Green
                            
                            print(f"[UPLOAD] Face {idx}: {label} (score: {best_score:.4f})")
                            
                            results.append({
                                "name": best_match if not is_stranger else "Unknown",
                                "confidence": float(best_score),
                                "is_stranger": is_stranger,
                                "timestamp": datetime.now().isoformat()
                            })
                            
                            # Draw box
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                            cv2.putText(
                                annotated_frame,
                                label,
                                (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                color,
                                2
                            )
                            
                            # Log detection (handles DB, history, alerts, and XAI)
                            face_crop_img = annotated_frame[y1:y2, x1:x2] if y1 < y2 and x1 < x2 else None
                            log_detection(best_match if not is_stranger else "Unknown", best_score, is_stranger, face_crop_img)
                        
                        del embeddings_np
                    except Exception as batch_err:
                        print(f"[UPLOAD] ERROR in batch processing: {batch_err}")
                        import traceback
                        traceback.print_exc()
                        results.append({
                            "name": "Error",
                            "confidence": 0,
                            "is_stranger": False,
                            "timestamp": datetime.now().isoformat()
                        })
            else:
                print(f"[UPLOAD] No faces detected")
                results.append({
                    "name": "No faces detected",
                    "confidence": 0,
                    "is_stranger": False,
                    "timestamp": datetime.now().isoformat()
                })
        
        except Exception as detect_err:
            print(f"[UPLOAD] ERROR in detection loop: {detect_err}")
            import traceback
            traceback.print_exc()
            results.append({
                "name": "Error",
                "confidence": 0,
                "is_stranger": False,
                "timestamp": datetime.now().isoformat()
            })
        
        # Encode annotated frame
        print(f"[UPLOAD] Encoding annotated frame...")
        try:
            _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            frame_b64 = base64.b64encode(buffer.tobytes()).decode('utf-8')
            print(f"[UPLOAD] Frame encoded, base64 length: {len(frame_b64)}")
        except Exception as encode_err:
            print(f"[UPLOAD] ERROR encoding frame: {encode_err}")
            import traceback
            traceback.print_exc()
            frame_b64 = ""
        
        response = {
            "status": "success",
            "results": results,
            "annotated_frame": frame_b64,
            "face_count": len(results)
        }
        
        print(f"[UPLOAD] Upload processing complete. Results: {len(results)} faces")
        return response
        
    except Exception as e:
        print(f"[UPLOAD] CRITICAL ERROR in upload_image: {e}")
        import traceback
        traceback.print_exc()
        return {
            "status": "error",
            "message": f"Server error: {str(e)}"
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
