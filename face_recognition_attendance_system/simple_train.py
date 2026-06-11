# simple_train.py - Simplified training for small datasets

import torch
import torch.nn as nn
import torch.optim as optim
import os
import argparse
import logging
from face_recognition_system import FaceRecognitionSystem
from train_model import ModelTrainer
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_minimal_training_data():
    """Create minimal training data for testing"""
    print("Creating minimal training dataset...")
    
    # Use demo script to create test data
    from demo import SystemDemo
    demo = SystemDemo()
    demo_persons = demo.create_test_data()
    
    # Also create some additional synthetic persons
    additional_persons = [
        {"id": "test_001", "name": "Test Person 1"},
        {"id": "test_002", "name": "Test Person 2"},
        {"id": "test_003", "name": "Test Person 3"}
    ]
    
    import numpy as np
    from PIL import Image, ImageDraw
    
    colors = [(255, 100, 100), (100, 255, 100), (100, 100, 255)]
    
    for i, person in enumerate(additional_persons):
        person_dir = f"dataset/demo_faces/{person['id']}_{person['name'].replace(' ', '_')}"
        os.makedirs(person_dir, exist_ok=True)
        
        for j in range(3):  # 3 images per person
            # Create unique colored face
            base_color = colors[i % len(colors)]
            variation_color = tuple(max(0, min(255, c + (j-1)*30)) for c in base_color)
            
            img = Image.new('RGB', (224, 224), color=variation_color)
            draw = ImageDraw.Draw(img)
            
            # Draw face features
            # Face circle
            draw.ellipse([30, 30, 194, 194], fill=variation_color, outline=(0, 0, 0), width=2)
            
            # Eyes
            draw.ellipse([70, 80, 90, 100], fill=(255, 255, 255), outline=(0, 0, 0))
            draw.ellipse([134, 80, 154, 100], fill=(255, 255, 255), outline=(0, 0, 0))
            draw.ellipse([75, 85, 85, 95], fill=(0, 0, 0))
            draw.ellipse([139, 85, 149, 95], fill=(0, 0, 0))
            
            # Nose and mouth
            draw.polygon([(112, 110), (108, 130), (116, 130)], fill=(200, 150, 150))
            draw.ellipse([95, 145, 129, 165], fill=(200, 100, 100))
            
            # Save
            img.save(os.path.join(person_dir, f"img_{j+1}.jpg"))
    
    print(f"Created training data with {len(demo_persons) + len(additional_persons)} persons")
    return "dataset/demo_faces"

def simple_train(data_dir, epochs=10, learning_rate=0.001):
    """Simple training function with minimal requirements"""
    
    class SimpleTrainer(ModelTrainer):
        def __init__(self, data_dir):
            super().__init__(data_dir)
            self.num_epochs = epochs
            self.learning_rate = learning_rate
            self.batch_size = 8  # Smaller batch size
            
            # Recreate optimizer with new learning rate
            self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
            
        def train_simple(self):
            """Simplified training process"""
            logger.info("Starting simplified training...")
            
            try:
                self.prepare_data()
            except Exception as e:
                logger.error(f"Data preparation failed: {e}")
                logger.info("Trying with minimal requirements...")
                
                # Force create synthetic data if needed
                if len(self.face_dataset.person_to_idx) < 2:
                    self._create_synthetic_persons()
                    
                # Recreate triplet dataset with minimal triplets
                from train_model import TripletDataset
                self.triplet_dataset = TripletDataset(self.face_dataset, num_triplets=100)
                self.data_loader = torch.utils.data.DataLoader(
                    self.triplet_dataset, 
                    batch_size=4, 
                    shuffle=True, 
                    num_workers=0,  # Important for Windows
                    pin_memory=False
                )
            
            logger.info(f"Training with {len(self.face_dataset.person_to_idx)} persons")
            logger.info(f"Total samples: {len(self.face_dataset.samples)}")
            
            # Training loop
            for epoch in range(self.num_epochs):
                try:
                    epoch_loss = self.train_epoch(epoch)
                    
                    if (epoch + 1) % 5 == 0:
                        logger.info(f"Epoch {epoch+1}/{self.num_epochs} completed - Loss: {epoch_loss:.4f}")
                        self.save_model(epoch, epoch_loss)
                        
                except Exception as e:
                    logger.error(f"Training epoch {epoch} failed: {e}")
                    continue
            
            # Final save
            self.save_model(self.num_epochs - 1, self.train_losses[-1] if self.train_losses else 0.0)
            logger.info("Simple training completed!")
    
    # Initialize and run training
    trainer = SimpleTrainer(data_dir)
    trainer.train_simple()

def register_trained_persons(data_dir):
    """Register all persons from training data into the main system"""
    logger.info("Registering trained persons into main system...")
    
    system = FaceRecognitionSystem()
    success_count = 0
    
    for person_folder in os.listdir(data_dir):
        person_path = os.path.join(data_dir, person_folder)
        
        if os.path.isdir(person_path):
            # Extract person info
            if '_' in person_folder:
                person_id = person_folder.split('_')[0]
                person_name = '_'.join(person_folder.split('_')[1:])
            else:
                person_id = person_folder
                person_name = person_folder
            
            # Register person
            success = system.register_person(person_id, person_name, person_path)
            if success:
                success_count += 1
                logger.info(f"✓ Registered: {person_name}")
            else:
                logger.warning(f"✗ Failed to register: {person_name}")
    
    logger.info(f"Registration complete: {success_count} persons registered")

def main():
    parser = argparse.ArgumentParser(description='Simple Face Recognition Training')
    parser.add_argument('--data_dir', help='Training data directory')
    parser.add_argument('--create_data', action='store_true', help='Create test training data')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--register_after', action='store_true', help='Register persons after training')
    
    args = parser.parse_args()
    
    # Create data if requested
    if args.create_data or not args.data_dir:
        data_dir = create_minimal_training_data()
        if not args.data_dir:
            args.data_dir = data_dir
    
    if not os.path.exists(args.data_dir):
        logger.error(f"Data directory not found: {args.data_dir}")
        logger.info("Use --create_data to create test data")
        return
    
    try:
        # Run training
        simple_train(args.data_dir, args.epochs, args.lr)
        
        # Register persons if requested
        if args.register_after:
            register_trained_persons(args.data_dir)
            
        print("\n" + "="*60)
        print("TRAINING COMPLETE!")
        print("="*60)
        print("Your model has been trained and saved as 'face_model.pth'")
        print("\nNext steps:")
        print("1. Test the system: python face_recognition_system.py --mode recognize")
        print("2. Register real persons: python face_recognition_system.py --mode register")
        print("3. View training results in 'training_history.png'")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        print("\nTROUBLESHOOTING:")
        print("1. Make sure you have training data in the specified directory")
        print("2. Try creating test data: python simple_train.py --create_data")
        print("3. Use smaller epochs: python simple_train.py --epochs 5")

if __name__ == '__main__':
    main()