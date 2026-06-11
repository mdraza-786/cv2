# demo.py - Demonstration and testing script
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import argparse
import time
import json
from datetime import datetime, date
from face_recognition_system import FaceRecognitionSystem, DatabaseManager

class SystemDemo:
    """
    Demonstration class for the Face Recognition Attendance System
    """
    
    def __init__(self):
        self.system = FaceRecognitionSystem()
        self.db_manager = DatabaseManager()
        
    def create_test_data(self):
        """Create synthetic test data for demonstration"""
        print("Creating test dataset...")
        
        # Create base directory
        base_dir = "dataset/demo_faces"
        os.makedirs(base_dir, exist_ok=True)
        
        # Demo persons
        demo_persons = [
            {"id": "demo_001", "name": "Alex Johnson"},
            {"id": "demo_002", "name": "Sarah Wilson"},
            {"id": "demo_003", "name": "Mike Chen"},
            {"id": "demo_004", "name": "Emma Davis"}
        ]
        
        colors = [
            (255, 100, 100),  # Red
            (100, 255, 100),  # Green
            (100, 100, 255),  # Blue
            (255, 255, 100),  # Yellow
        ]
        
        for i, person in enumerate(demo_persons):
            person_dir = os.path.join(base_dir, f"{person['id']}_{person['name'].replace(' ', '_')}")
            os.makedirs(person_dir, exist_ok=True)
            
            # Create 5 demo images per person
            for j in range(5):
                # Create a colored face-like image
                img = Image.new('RGB', (224, 224), color=colors[i])
                draw = ImageDraw.Draw(img)
                
                # Add some variation
                variation_color = tuple(max(0, c - j*20) for c in colors[i])
                
                # Draw a simple face pattern
                # Head outline
                draw.ellipse([20, 20, 204, 204], fill=variation_color, outline=(0, 0, 0), width=2)
                
                # Eyes
                draw.ellipse([60, 80, 90, 110], fill=(255, 255, 255), outline=(0, 0, 0))
                draw.ellipse([134, 80, 164, 110], fill=(255, 255, 255), outline=(0, 0, 0))
                draw.ellipse([70, 90, 80, 100], fill=(0, 0, 0))
                draw.ellipse([144, 90, 154, 100], fill=(0, 0, 0))
                
                # Nose
                draw.polygon([(112, 120), (108, 140), (116, 140)], fill=(200, 150, 150))
                
                # Mouth
                draw.ellipse([95, 155, 129, 175], fill=(200, 100, 100), outline=(0, 0, 0))
                
                # Add text identifier
                try:
                    font = ImageFont.load_default()
                    draw.text((10, 10), f"{person['name'][:10]}\nImage {j+1}", 
                             fill=(255, 255, 255), font=font)
                except:
                    pass
                
                # Save image
                img.save(os.path.join(person_dir, f"demo_{j+1}.jpg"))
            
            print(f"Created demo images for {person['name']}")
            
        print(f"Demo dataset created with {len(demo_persons)} persons")
        return demo_persons
        
    def register_demo_persons(self, demo_persons):
        """Register demo persons in the system"""
        print("\nRegistering demo persons...")
        
        for person in demo_persons:
            person_dir = f"dataset/demo_faces/{person['id']}_{person['name'].replace(' ', '_')}"
            
            success = self.system.register_person(
                person['id'], 
                person['name'], 
                person_dir
            )
            
            if success:
                print(f"✓ Registered: {person['name']}")
            else:
                print(f"✗ Failed to register: {person['name']}")
                
    def simulate_attendance(self):
        """Simulate attendance marking for demo purposes"""
        print("\nSimulating attendance...")
        
        # Get registered persons
        demo_persons = [
            {"id": "demo_001", "name": "Alex Johnson"},
            {"id": "demo_002", "name": "Sarah Wilson"},
            {"id": "demo_003", "name": "Mike Chen"},
        ]
        
        # Mark attendance for some persons
        for person in demo_persons:
            success = self.db_manager.mark_attendance(person['id'], person['name'])
            if success:
                print(f"✓ Attendance marked for {person['name']}")
            else:
                print(f"• {person['name']} already marked present today")
                
    def test_face_detection(self, image_path=None):
        """Test face detection functionality"""
        print("\nTesting face detection...")
        
        if image_path and os.path.exists(image_path):
            frame = cv2.imread(image_path)
        else:
            # Create a test image with multiple "faces"
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            
            # Draw some rectangles to simulate faces
            cv2.rectangle(frame, (100, 100), (200, 200), (100, 150, 200), -1)
            cv2.rectangle(frame, (300, 150), (400, 250), (150, 200, 100), -1)
            cv2.rectangle(frame, (450, 200), (550, 300), (200, 100, 150), -1)
            
            cv2.putText(frame, "Test Image", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
        # Detect faces
        faces = self.system.face_detector.detect_faces(frame)
        print(f"Detected {len(faces)} faces")
        
        # Draw detection results
        for i, face in enumerate(faces):
            x1, y1, x2, y2, conf = face
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Face {i+1}: {conf:.2f}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Save result
        cv2.imwrite("face_detection_result.jpg", frame)
        print("Face detection result saved as 'face_detection_result.jpg'")
        
    def test_recognition_accuracy(self):
        """Test recognition accuracy with registered faces"""
        print("\nTesting recognition accuracy...")
        
        if not self.system.face_embeddings:
            print("No registered persons found. Please register some persons first.")
            return
            
        correct_recognitions = 0
        total_tests = 0
        
        # Test each registered person
        for person_id, data in self.system.face_embeddings.items():
            person_name = data['name']
            print(f"\nTesting recognition for {person_name}...")
            
            # Try to find the person's image folder
            person_folder = f"dataset/demo_faces/{person_id}_{person_name.replace(' ', '_')}"
            
            if os.path.exists(person_folder):
                image_files = [f for f in os.listdir(person_folder) 
                              if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                
                for img_file in image_files[:3]:  # Test with first 3 images
                    img_path = os.path.join(person_folder, img_file)
                    frame = cv2.imread(img_path)
                    
                    if frame is not None:
                        faces = self.system.face_detector.detect_faces(frame)
                        
                        if faces:
                            # Use the largest face
                            face = max(faces, key=lambda x: (x[2]-x[0]) * (x[3]-x[1]))
                            x1, y1, x2, y2 = face[:4]
                            face_img = frame[y1:y2, x1:x2]
                            
                            if face_img.size > 0:
                                recognized_id, similarity = self.system.recognize_face(face_img)
                                
                                total_tests += 1
                                if recognized_id == person_id:
                                    correct_recognitions += 1
                                    print(f"  ✓ {img_file}: Correctly recognized (similarity: {similarity:.3f})")
                                else:
                                    recognized_name = "Unknown"
                                    if recognized_id and recognized_id in self.system.face_embeddings:
                                        recognized_name = self.system.face_embeddings[recognized_id]['name']
                                    print(f"  ✗ {img_file}: Incorrectly recognized as {recognized_name} (similarity: {similarity:.3f})")
        
        if total_tests > 0:
            accuracy = (correct_recognitions / total_tests) * 100
            print(f"\nRecognition Accuracy: {accuracy:.1f}% ({correct_recognitions}/{total_tests})")
        else:
            print("No test images found.")
            
    def performance_benchmark(self):
        """Benchmark system performance"""
        print("\nRunning performance benchmark...")
        
        # Create test frame
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Time face detection
        detection_times = []
        for _ in range(10):
            start_time = time.time()
            faces = self.system.face_detector.detect_faces(frame)
            detection_times.append(time.time() - start_time)
        
        avg_detection_time = np.mean(detection_times) * 1000  # Convert to ms
        print(f"Average face detection time: {avg_detection_time:.1f} ms")
        
        # Time face recognition (if faces registered)
        if self.system.face_embeddings:
            # Create a dummy face image
            dummy_face = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            
            recognition_times = []
            for _ in range(10):
                start_time = time.time()
                self.system.recognize_face(dummy_face)
                recognition_times.append(time.time() - start_time)
                
            avg_recognition_time = np.mean(recognition_times) * 1000  # Convert to ms
            print(f"Average face recognition time: {avg_recognition_time:.1f} ms")
            
        # Estimate FPS
        total_processing_time = avg_detection_time
        if self.system.face_embeddings:
            total_processing_time += avg_recognition_time
            
        estimated_fps = 1000 / total_processing_time if total_processing_time > 0 else 0
        print(f"Estimated processing FPS: {estimated_fps:.1f}")
        
    def generate_demo_report(self):
        """Generate a comprehensive demo report"""
        print("\nGenerating demo report...")
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "system_info": {
                "registered_persons": len(self.system.face_embeddings),
                "model_loaded": os.path.exists(self.system.model_path),
                "embeddings_loaded": len(self.system.face_embeddings) > 0
            },
            "attendance_summary": self.db_manager.get_today_attendance(),
            "performance_metrics": {}
        }
        
        # Save report
        with open("demo_report.json", "w") as f:
            json.dump(report, f, indent=2)
            
        print("Demo report saved as 'demo_report.json'")
        
        # Print summary
        print(f"\n{'='*50}")
        print("DEMO SYSTEM SUMMARY")
        print(f"{'='*50}")
        print(f"Registered Persons: {report['system_info']['registered_persons']}")
        print(f"Today's Attendance: {len(report['attendance_summary'])}")
        print(f"Model Status: {'Loaded' if report['system_info']['model_loaded'] else 'Not Found'}")
        
        if report['attendance_summary']:
            print("\nToday's Attendees:")
            for record in report['attendance_summary']:
                print(f"  • {record['name']} at {record['time']}")

def main():
    parser = argparse.ArgumentParser(description='Face Recognition System Demo')
    parser.add_argument('--action', choices=[
        'full_demo', 'create_data', 'register', 'test_detection', 
        'test_accuracy', 'benchmark', 'simulate_attendance', 'report'
    ], required=True, help='Demo action to perform')
    parser.add_argument('--image', help='Image file for testing face detection')
    
    args = parser.parse_args()
    
    demo = SystemDemo()
    
    if args.action == 'full_demo':
        print("Running complete system demonstration...")
        demo_persons = demo.create_test_data()
        demo.register_demo_persons(demo_persons)
        demo.simulate_attendance()
        demo.test_face_detection()
        demo.test_recognition_accuracy()
        demo.performance_benchmark()
        demo.generate_demo_report()
        
    elif args.action == 'create_data':
        demo.create_test_data()
        
    elif args.action == 'register':
        demo_persons = [
            {"id": "demo_001", "name": "Alex Johnson"},
            {"id": "demo_002", "name": "Sarah Wilson"},
            {"id": "demo_003", "name": "Mike Chen"},
            {"id": "demo_004", "name": "Emma Davis"}
        ]
        demo.register_demo_persons(demo_persons)
        
    elif args.action == 'test_detection':
        demo.test_face_detection(args.image)
        
    elif args.action == 'test_accuracy':
        demo.test_recognition_accuracy()
        
    elif args.action == 'benchmark':
        demo.performance_benchmark()
        
    elif args.action == 'simulate_attendance':
        demo.simulate_attendance()
        
    elif args.action == 'report':
        demo.generate_demo_report()

if __name__ == '__main__':
    main()