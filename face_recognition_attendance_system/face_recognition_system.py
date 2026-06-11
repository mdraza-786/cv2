# Face Recognition Attendance System
# A complete multi-person face recognition system using PyTorch

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v3_large
import cv2
import numpy as np
import os
import json
import sqlite3
from datetime import datetime, date
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from PIL import Image
import argparse
import logging
from typing import List, Tuple, Dict, Optional
import threading
import time

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FaceEmbeddingNet(nn.Module):
    """
    Face embedding network based on MobileNetV3 for efficient inference
    """
    def __init__(self, embedding_dim=512):
        super(FaceEmbeddingNet, self).__init__()
        self.backbone = mobilenet_v3_large(pretrained=True)
        self.backbone.classifier = nn.Sequential(
            nn.Linear(960, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, embedding_dim)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        # L2 normalize embeddings
        features = F.normalize(features, p=2, dim=1)
        return features

class FaceDetector:
    """
    Face detection using OpenCV's DNN face detector or Haar cascades as fallback
    """
    def __init__(self, confidence_threshold=0.7, use_dnn=True):
        self.confidence_threshold = confidence_threshold
        self.use_dnn = use_dnn
        self.net = None
        self.haar_cascade = None
        
        # Try to load DNN face detector first
        if use_dnn and self._load_dnn_detector():
            logger.info("Using DNN face detector")
        else:
            # Fallback to Haar cascade (built into OpenCV)
            self._load_haar_detector()
            logger.info("Using Haar cascade face detector (fallback)")
    
    def _load_dnn_detector(self):
        """Load DNN face detector"""
        try:
            if os.path.exists('opencv_face_detector_uint8.pb') and os.path.exists('opencv_face_detector.pbtxt'):
                self.net = cv2.dnn.readNetFromTensorflow(
                    'opencv_face_detector_uint8.pb',
                    'opencv_face_detector.pbtxt'
                )
                return True
        except Exception as e:
            logger.warning(f"Failed to load DNN detector: {e}")
        return False
    
    def _load_haar_detector(self):
        """Load Haar cascade detector (fallback)"""
        try:
            # Use built-in Haar cascade
            self.haar_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            if self.haar_cascade.empty():
                raise Exception("Failed to load Haar cascade")
        except Exception as e:
            logger.error(f"Failed to load Haar cascade: {e}")
            raise
        
    def detect_faces(self, frame):
        """
        Detect faces in frame and return bounding boxes
        """
        if self.net is not None:
            return self._detect_faces_dnn(frame)
        else:
            return self._detect_faces_haar(frame)
    
    def _detect_faces_dnn(self, frame):
        """DNN-based face detection"""
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123])
        self.net.setInput(blob)
        detections = self.net.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > self.confidence_threshold:
                x1 = int(detections[0, 0, i, 3] * w)
                y1 = int(detections[0, 0, i, 4] * h)
                x2 = int(detections[0, 0, i, 5] * w)
                y2 = int(detections[0, 0, i, 6] * h)
                
                # Ensure coordinates are within frame bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                if x2 > x1 and y2 > y1:  # Valid bounding box
                    faces.append((x1, y1, x2, y2, confidence))
                    
        return faces
    
    def _detect_faces_haar(self, frame):
        """Haar cascade-based face detection"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces_haar = self.haar_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        faces = []
        for (x, y, w, h) in faces_haar:
            # Convert to (x1, y1, x2, y2, confidence) format
            x1, y1, x2, y2 = x, y, x + w, y + h
            confidence = 0.8  # Haar cascade doesn't provide confidence, use default
            faces.append((x1, y1, x2, y2, confidence))
        
        return faces

class DatabaseManager:
    """
    Manages SQLite database for attendance records
    """
    def __init__(self, db_path='attendance.db'):
        self.db_path = db_path
        self.init_database()
        
    def init_database(self):
        """Initialize database tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id TEXT NOT NULL,
                name TEXT NOT NULL,
                date DATE NOT NULL,
                time TIME NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(person_id, date)
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS persons (
                person_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                registration_date DATE DEFAULT CURRENT_DATE
            )
        ''')
        
        conn.commit()
        conn.close()
        
    def mark_attendance(self, person_id: str, name: str) -> bool:
        """
        Mark attendance for a person (only once per day)
        Returns True if attendance was marked, False if already marked today
        """
        today = date.today()
        current_time = datetime.now().time()
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute(
                'INSERT INTO attendance (person_id, name, date, time) VALUES (?, ?, ?, ?)',
                (person_id, name, today, current_time)
            )
            conn.commit()
            logger.info(f"Attendance marked for {name} at {current_time}")
            return True
        except sqlite3.IntegrityError:
            # Attendance already marked today
            return False
        finally:
            conn.close()
            
    def register_person(self, person_id: str, name: str):
        """Register a new person"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            'INSERT OR REPLACE INTO persons (person_id, name) VALUES (?, ?)',
            (person_id, name)
        )
        conn.commit()
        conn.close()
        
    def get_today_attendance(self) -> List[Dict]:
        """Get today's attendance records"""
        today = date.today()
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            'SELECT person_id, name, time FROM attendance WHERE date = ?',
            (today,)
        )
        
        records = []
        for row in cursor.fetchall():
            records.append({
                'person_id': row[0],
                'name': row[1],
                'time': row[2]
            })
            
        conn.close()
        return records

class FaceRecognitionSystem:
    """
    Main face recognition and attendance system
    """
    def __init__(self, model_path='face_model.pth', embeddings_path='face_embeddings.pkl'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize components
        try:
            self.face_detector = FaceDetector()
        except Exception as e:
            logger.error(f"Failed to initialize face detector: {e}")
            logger.info("Trying with Haar cascade fallback...")
            try:
                self.face_detector = FaceDetector(use_dnn=False)
            except Exception as e2:
                logger.error(f"Failed to initialize any face detector: {e2}")
                raise Exception("Could not initialize face detection. Please check OpenCV installation.")
        
        self.db_manager = DatabaseManager()
        
        # Load or initialize model
        self.model = FaceEmbeddingNet().to(self.device)
        self.model_path = model_path
        self.embeddings_path = embeddings_path
        
        if os.path.exists(model_path):
            self.load_model()
        else:
            logger.warning("No pre-trained model found. Please train the model first.")
            
        # Load face embeddings database
        self.face_embeddings = {}
        if os.path.exists(embeddings_path):
            self.load_embeddings()
            
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Attendance tracking (to avoid duplicate marking in same session)
        self.session_attendance = set()
        
    def load_model(self):
        """Load pre-trained model"""
        try:
            checkpoint = torch.load(self.model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            
    def save_model(self):
        """Save trained model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
        }, self.model_path)
        logger.info("Model saved successfully")
        
    def load_embeddings(self):
        """Load face embeddings from file"""
        try:
            with open(self.embeddings_path, 'rb') as f:
                self.face_embeddings = pickle.load(f)
            logger.info(f"Loaded {len(self.face_embeddings)} person embeddings")
        except Exception as e:
            logger.error(f"Error loading embeddings: {e}")
            
    def save_embeddings(self):
        """Save face embeddings to file"""
        try:
            with open(self.embeddings_path, 'wb') as f:
                pickle.dump(self.face_embeddings, f)
            logger.info("Embeddings saved successfully")
        except Exception as e:
            logger.error(f"Error saving embeddings: {e}")
            
    def extract_embedding(self, face_image):
        """Extract embedding from face image"""
        if isinstance(face_image, np.ndarray):
            face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            face_image = Image.fromarray(face_image)
            
        face_tensor = self.transform(face_image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            embedding = self.model(face_tensor)
            
        return embedding.cpu().numpy().flatten()
        
    def register_person(self, person_id: str, name: str, image_folder: str):
        """
        Register a person with multiple face images
        """
        if not os.path.exists(image_folder):
            logger.error(f"Image folder not found: {image_folder}")
            return False
            
        embeddings = []
        image_files = [f for f in os.listdir(image_folder) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if not image_files:
            logger.error(f"No valid image files found in {image_folder}")
            return False
            
        logger.info(f"Processing {len(image_files)} images for {name}")
        
        for img_file in image_files:
            img_path = os.path.join(image_folder, img_file)
            try:
                # Load and detect face in image
                frame = cv2.imread(img_path)
                if frame is None:
                    continue
                    
                faces = self.face_detector.detect_faces(frame)
                
                if faces:
                    # Use the largest face
                    face = max(faces, key=lambda x: (x[2]-x[0]) * (x[3]-x[1]))
                    x1, y1, x2, y2 = face[:4]
                    
                    face_img = frame[y1:y2, x1:x2]
                    if face_img.size > 0:
                        embedding = self.extract_embedding(face_img)
                        embeddings.append(embedding)
                        
            except Exception as e:
                logger.error(f"Error processing {img_file}: {e}")
                continue
                
        if embeddings:
            # Average embeddings for better representation
            avg_embedding = np.mean(embeddings, axis=0)
            self.face_embeddings[person_id] = {
                'name': name,
                'embedding': avg_embedding,
                'num_samples': len(embeddings)
            }
            
            # Save to database
            self.db_manager.register_person(person_id, name)
            self.save_embeddings()
            
            logger.info(f"Successfully registered {name} with {len(embeddings)} face samples")
            return True
        else:
            logger.error(f"No valid faces found for {name}")
            return False
            
    def recognize_face(self, face_image, threshold=0.6):
        """
        Recognize a face by comparing with stored embeddings
        """
        if not self.face_embeddings:
            return None, 0.0
            
        query_embedding = self.extract_embedding(face_image)
        
        best_match = None
        best_similarity = 0.0
        
        for person_id, data in self.face_embeddings.items():
            stored_embedding = data['embedding'].reshape(1, -1)
            query_emb_reshaped = query_embedding.reshape(1, -1)
            
            similarity = cosine_similarity(stored_embedding, query_emb_reshaped)[0][0]
            
            if similarity > best_similarity and similarity > threshold:
                best_similarity = similarity
                best_match = person_id
                
        return best_match, best_similarity
        
    def process_frame(self, frame):
        """
        Process a frame for face recognition and attendance marking
        """
        faces = self.face_detector.detect_faces(frame)
        results = []
        
        for face in faces:
            x1, y1, x2, y2, conf = face
            
            # Extract face region
            face_img = frame[y1:y2, x1:x2]
            
            if face_img.size > 0:
                person_id, similarity = self.recognize_face(face_img)
                
                if person_id:
                    person_data = self.face_embeddings[person_id]
                    name = person_data['name']
                    
                    # Mark attendance (only once per session)
                    attendance_marked = False
                    if person_id not in self.session_attendance:
                        if self.db_manager.mark_attendance(person_id, name):
                            self.session_attendance.add(person_id)
                            attendance_marked = True
                            
                    results.append({
                        'bbox': (x1, y1, x2, y2),
                        'person_id': person_id,
                        'name': name,
                        'similarity': similarity,
                        'attendance_marked': attendance_marked
                    })
                else:
                    results.append({
                        'bbox': (x1, y1, x2, y2),
                        'person_id': None,
                        'name': 'Unknown',
                        'similarity': 0.0,
                        'attendance_marked': False
                    })
                    
        return results
        
    def draw_results(self, frame, results):
        """Draw recognition results on frame"""
        for result in results:
            x1, y1, x2, y2 = result['bbox']
            name = result['name']
            similarity = result['similarity']
            attendance_marked = result['attendance_marked']
            
            # Choose color based on recognition status
            if name != 'Unknown':
                color = (0, 255, 0) if attendance_marked else (0, 200, 200)
                status = "✓ Present" if attendance_marked else "Recognized"
                label = f"{name} ({similarity:.2f}) - {status}"
            else:
                color = (0, 0, 255)
                label = "Unknown"
                
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label background
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (x1, y1-30), (x1+label_size[0], y1), color, -1)
            
            # Draw label text
            cv2.putText(frame, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                       
        return frame
        
    def run_realtime_recognition(self, camera_id=0):
        """
        Run real-time face recognition from camera
        """
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            logger.error("Could not open camera")
            return
            
        logger.info("Starting real-time face recognition. Press 'q' to quit.")
        
        # Reset session attendance for new session
        self.session_attendance.clear()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Process frame
            results = self.process_frame(frame)
            
            # Draw results
            frame_with_results = self.draw_results(frame, results)
            
            # Display frame
            cv2.imshow('Face Recognition Attendance System', frame_with_results)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        cv2.destroyAllWindows()
        
        # Show today's attendance summary
        self.show_attendance_summary()
        
    def show_attendance_summary(self):
        """Show today's attendance summary"""
        records = self.db_manager.get_today_attendance()
        
        if records:
            print(f"\n{'='*50}")
            print(f"Today's Attendance Summary ({date.today()})")
            print(f"{'='*50}")
            print(f"{'Name':<20} {'Time':<10} {'ID'}")
            print(f"{'-'*50}")
            
            for record in records:
                print(f"{record['name']:<20} {record['time']:<10} {record['person_id']}")
                
            print(f"\nTotal Present: {len(records)}")
        else:
            print("No attendance records for today.")

def download_opencv_models():
    """
    Download OpenCV face detection models if not present
    """
    import urllib.request
    import urllib.error
    
    # Updated URLs that work
    model_files = [
        ('opencv_face_detector_uint8.pb', 
         'https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20180205_fp16/opencv_face_detector_uint8.pb'),
        ('opencv_face_detector.pbtxt',
         'https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20180205_fp16/opencv_face_detector.pbtxt')
    ]
    
    # Alternative URLs if the above fail
    alternative_urls = [
        ('opencv_face_detector_uint8.pb',
         'https://raw.githubusercontent.com/spmallick/learnopencv/master/FaceDetectionComparison/models/opencv_face_detector_uint8.pb'),
        ('opencv_face_detector.pbtxt',
         'https://raw.githubusercontent.com/spmallick/learnopencv/master/FaceDetectionComparison/models/opencv_face_detector.pbtxt')
    ]
    
    for filename, url in model_files:
        if not os.path.exists(filename):
            print(f"Downloading {filename}...")
            try:
                urllib.request.urlretrieve(url, filename)
                print(f"Downloaded {filename}")
            except urllib.error.HTTPError as e:
                print(f"Failed to download from primary URL: {e}")
                # Try alternative URL
                alt_url = next((alt_url for name, alt_url in alternative_urls if name == filename), None)
                if alt_url:
                    try:
                        print(f"Trying alternative URL for {filename}...")
                        urllib.request.urlretrieve(alt_url, filename)
                        print(f"Downloaded {filename} from alternative source")
                    except Exception as e2:
                        print(f"Failed to download {filename}: {e2}")
                        print(f"Please manually download {filename} and place it in the project directory")
                        return False
            except Exception as e:
                print(f"Error downloading {filename}: {e}")
                return False
    
    return True

def main():
    parser = argparse.ArgumentParser(description='Face Recognition Attendance System')
    parser.add_argument('--mode', choices=['register', 'recognize', 'train'], 
                       required=True, help='Operation mode')
    parser.add_argument('--person_id', help='Person ID for registration')
    parser.add_argument('--name', help='Person name for registration')
    parser.add_argument('--image_folder', help='Folder containing person images')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID')
    parser.add_argument('--skip_download', action='store_true', 
                       help='Skip automatic model download')
    
    args = parser.parse_args()
    
    # Download OpenCV models if needed (unless skipped)
    if not args.skip_download:
        if not download_opencv_models():
            print("\nWARNING: Failed to download OpenCV models automatically.")
            print("You can either:")
            print("1. Try running with --skip_download and manually download the models")
            print("2. Use an alternative face detection method")
            print("3. Check your internet connection and try again")
            
            # Ask user if they want to continue
            response = input("\nDo you want to continue anyway? (y/n): ").lower().strip()
            if response != 'y':
                print("Exiting...")
                return
    
    # Initialize system
    try:
        system = FaceRecognitionSystem()
    except Exception as e:
        print(f"Error initializing system: {e}")
        print("This might be due to missing OpenCV model files.")
        print("Please ensure opencv_face_detector_uint8.pb and opencv_face_detector.pbtxt are in the current directory.")
        return
    
    if args.mode == 'register':
        if not all([args.person_id, args.name, args.image_folder]):
            print("Error: --person_id, --name, and --image_folder are required for registration")
            return
            
        success = system.register_person(args.person_id, args.name, args.image_folder)
        if success:
            print(f"Successfully registered {args.name}")
        else:
            print(f"Failed to register {args.name}")
            
    elif args.mode == 'recognize':
        system.run_realtime_recognition(args.camera)
        
    elif args.mode == 'train':
        print("Training mode - implement custom training logic here")
        # Add your training logic here

if __name__ == '__main__':
    main()