# setup.py - Setup and utility functions
import os
import json
import sqlite3
import pandas as pd
from datetime import datetime, date
import argparse

def create_directory_structure():
    """Create necessary directory structure"""
    directories = [
        'dataset',
        'dataset/registered_faces',
        'models',
        'logs',
        'exports'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")

def create_sample_dataset_structure():
    """Create sample dataset structure for demonstration"""
    sample_persons = [
        {'id': 'emp_001', 'name': 'John Doe'},
        {'id': 'emp_002', 'name': 'Jane Smith'},
        {'id': 'emp_003', 'name': 'Mike Johnson'},
        {'id': 'std_001', 'name': 'Alice Brown'},
        {'id': 'std_002', 'name': 'Bob Wilson'}
    ]
    
    base_path = 'dataset/registered_faces'
    
    for person in sample_persons:
        person_dir = os.path.join(base_path, f"{person['id']}_{person['name'].replace(' ', '_')}")
        os.makedirs(person_dir, exist_ok=True)
        
        # Create a README file with instructions
        readme_content = f"""
# {person['name']} - Face Images

Person ID: {person['id']}
Name: {person['name']}

## Instructions:
1. Add 5-10 clear face images of {person['name']} in this folder
2. Images should be in JPG or PNG format
3. Ensure good lighting and different angles
4. File names can be: img1.jpg, img2.jpg, etc.

## Image Requirements:
- Clear, well-lit face images
- Different angles (front, slight left/right)
- Different expressions (neutral, smiling)
- Good quality (at least 224x224 pixels)
- Person should be the main subject in the image
"""
        
        with open(os.path.join(person_dir, 'README.md'), 'w') as f:
            f.write(readme_content)
    
    print(f"Created sample dataset structure with {len(sample_persons)} persons")
    print("Please add actual face images to the respective folders before registration")

class AttendanceAnalyzer:
    """Utility class for attendance analysis and reporting"""
    
    def __init__(self, db_path='attendance.db'):
        self.db_path = db_path
    
    def export_to_csv(self, output_file='attendance_report.csv', date_range=None):
        """Export attendance data to CSV"""
        conn = sqlite3.connect(self.db_path)
        
        query = '''
            SELECT person_id, name, date, time, timestamp 
            FROM attendance 
        '''
        
        if date_range:
            start_date, end_date = date_range
            query += f" WHERE date BETWEEN '{start_date}' AND '{end_date}'"
            
        query += " ORDER BY date DESC, time DESC"
        
        df = pd.read_sql_query(query, conn)
        df.to_csv(output_file, index=False)
        conn.close()
        
        print(f"Attendance data exported to {output_file}")
        return df
    
    def generate_monthly_report(self, year, month):
        """Generate monthly attendance report"""
        conn = sqlite3.connect(self.db_path)
        
        query = '''
            SELECT person_id, name, COUNT(*) as days_present
            FROM attendance 
            WHERE strftime('%Y', date) = ? AND strftime('%m', date) = ?
            GROUP BY person_id, name
            ORDER BY days_present DESC
        '''
        
        df = pd.read_sql_query(query, conn, params=[str(year), f"{month:02d}"])
        conn.close()
        
        report_file = f'attendance_report_{year}_{month:02d}.csv'
        df.to_csv(report_file, index=False)
        
        print(f"Monthly report for {year}-{month:02d} generated: {report_file}")
        return df
    
    def get_attendance_statistics(self):
        """Get attendance statistics"""
        conn = sqlite3.connect(self.db_path)
        
        # Total registered persons
        total_persons_query = "SELECT COUNT(DISTINCT person_id) FROM persons"
        total_persons = conn.execute(total_persons_query).fetchone()[0]
        
        # Today's attendance
        today = date.today()
        today_query = "SELECT COUNT(*) FROM attendance WHERE date = ?"
        today_present = conn.execute(today_query, (today,)).fetchone()[0]
        
        # This week's unique attendees
        week_query = '''
            SELECT COUNT(DISTINCT person_id) FROM attendance 
            WHERE date >= date('now', '-7 days')
        '''
        week_unique = conn.execute(week_query).fetchone()[0]
        
        # Most frequent attendees (this month)
        frequent_query = '''
            SELECT name, COUNT(*) as days
            FROM attendance 
            WHERE date >= date('now', 'start of month')
            GROUP BY person_id, name 
            ORDER BY days DESC 
            LIMIT 5
        '''
        frequent_attendees = conn.execute(frequent_query).fetchall()
        
        conn.close()
        
        stats = {
            'total_registered': total_persons,
            'today_present': today_present,
            'week_unique_attendees': week_unique,
            'most_frequent_attendees': frequent_attendees
        }
        
        return stats

def batch_register_from_config(config_file='registration_config.json'):
    """Batch register persons from configuration file"""
    
    if not os.path.exists(config_file):
        # Create sample configuration file
        sample_config = {
            "persons": [
                {
                    "person_id": "emp_001",
                    "name": "John Doe",
                    "image_folder": "dataset/registered_faces/emp_001_John_Doe"
                },
                {
                    "person_id": "emp_002", 
                    "name": "Jane Smith",
                    "image_folder": "dataset/registered_faces/emp_002_Jane_Smith"
                }
            ]
        }
        
        with open(config_file, 'w') as f:
            json.dump(sample_config, f, indent=2)
        
        print(f"Created sample configuration file: {config_file}")
        print("Please edit the configuration file and add actual image folders")
        return
    
    # Load configuration and register persons
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    from face_recognition_system import FaceRecognitionSystem
    system = FaceRecognitionSystem()
    
    success_count = 0
    for person in config['persons']:
        success = system.register_person(
            person['person_id'], 
            person['name'], 
            person['image_folder']
        )
        if success:
            success_count += 1
            print(f"✓ Registered: {person['name']}")
        else:
            print(f"✗ Failed to register: {person['name']}")
    
    print(f"\nRegistration complete: {success_count}/{len(config['persons'])} successful")

def create_demo_images():
    """Create placeholder demo images (for testing without real faces)"""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    
    demo_persons = [
        {'id': 'demo_001', 'name': 'Demo Person 1'},
        {'id': 'demo_002', 'name': 'Demo Person 2'}
    ]
    
    for person in demo_persons:
        person_dir = f"dataset/registered_faces/{person['id']}_{person['name'].replace(' ', '_')}"
        os.makedirs(person_dir, exist_ok=True)
        
        for i in range(5):
            # Create a simple colored rectangle as demo image
            img = Image.new('RGB', (224, 224), 
                           color=(50 + i*40, 100 + i*20, 150 + i*10))
            draw = ImageDraw.Draw(img)
            
            # Add text
            try:
                # Try to use default font
                font = ImageFont.load_default()
            except:
                font = None
                
            text = f"{person['name']}\nDemo Image {i+1}"
            draw.text((10, 100), text, fill=(255, 255, 255), font=font)
            
            # Save image
            img.save(os.path.join(person_dir, f'demo_{i+1}.jpg'))
    
    print("Created demo images for testing (replace with real face images)")

def main():
    parser = argparse.ArgumentParser(description='Setup and Utility Functions')
    parser.add_argument('--action', choices=[
        'setup', 'create_dataset', 'demo_images', 'batch_register', 
        'export_csv', 'monthly_report', 'stats'
    ], required=True)
    parser.add_argument('--year', type=int, help='Year for monthly report')
    parser.add_argument('--month', type=int, help='Month for monthly report')
    parser.add_argument('--config', default='registration_config.json', 
                       help='Config file for batch registration')
    
    args = parser.parse_args()
    
    if args.action == 'setup':
        create_directory_structure()
        print("Setup complete!")
        
    elif args.action == 'create_dataset':
        create_sample_dataset_structure()
        
    elif args.action == 'demo_images':
        create_demo_images()
        
    elif args.action == 'batch_register':
        batch_register_from_config(args.config)
        
    elif args.action == 'export_csv':
        analyzer = AttendanceAnalyzer()
        analyzer.export_to_csv()
        
    elif args.action == 'monthly_report':
        if not args.year or not args.month:
            print("Error: --year and --month required for monthly report")
            return
        analyzer = AttendanceAnalyzer()
        analyzer.generate_monthly_report(args.year, args.month)
        
    elif args.action == 'stats':
        analyzer = AttendanceAnalyzer()
        stats = analyzer.get_attendance_statistics()
        
        print("\n" + "="*50)
        print("ATTENDANCE STATISTICS")
        print("="*50)
        print(f"Total Registered Persons: {stats['total_registered']}")
        print(f"Present Today: {stats['today_present']}")
        print(f"Unique Attendees This Week: {stats['week_unique_attendees']}")
        
        print(f"\nMost Frequent Attendees (This Month):")
        print("-" * 30)
        for name, days in stats['most_frequent_attendees']:
            print(f"{name}: {days} days")

if __name__ == '__main__':
    main()