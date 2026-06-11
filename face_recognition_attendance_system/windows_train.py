# windows_train.py - Windows compatible training script

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import os
import numpy as np
from PIL import Image
import logging
from datetime import datetime

# Import from face recognition system
from face_recognition_system import FaceEmbeddingNet

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WindowsFriendlyTrainer:
    """Windows-compatible trainer without multiprocessing issues"""
    
    def __init__(self, data_dir='dataset/demo_faces'):
        self.data_dir = data_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Model
        self.model = FaceEmbeddingNet(embedding_dim=512).to(self.device)
        
        # Training parameters
        self.learning_rate = 0.001
        self.num_epochs = 20
        
        # Loss and optimizer
        self.criterion = nn.TripletMarginLoss(margin=0.5)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        # Data transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Load data
        self.load_training_data()
        
    def load_training_data(self):
        """Load training data without face detection"""
        logger.info("Loading training data...")
        
        self.person_data = {}
        person_idx = 0
        
        if not os.path.exists(self.data_dir):
            logger.error(f"Data directory not found: {self.data_dir}")
            return
        
        for person_folder in os.listdir(self.data_dir):
            person_path = os.path.join(self.data_dir, person_folder)
            
            if not os.path.isdir(person_path):
                continue
            
            # Extract person info
            if '_' in person_folder:
                person_id = person_folder.split('_')[0]
                person_name = '_'.join(person_folder.split('_')[1:])
            else:
                person_id = person_folder
                person_name = person_folder
            
            # Load images
            images = []
            image_files = [f for f in os.listdir(person_path) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            for img_file in image_files:
                img_path = os.path.join(person_path, img_file)
                try:
                    img = Image.open(img_path).convert('RGB')
                    images.append(img)
                except Exception as e:
                    logger.warning(f"Could not load {img_path}: {e}")
            
            if images:
                self.person_data[person_idx] = {
                    'id': person_id,
                    'name': person_name,
                    'images': images
                }
                logger.info(f"Loaded {len(images)} images for {person_name}")
                person_idx += 1
        
        logger.info(f"Total: {len(self.person_data)} persons")
        
    def generate_triplet_batch(self, batch_size=8):
        """Generate a batch of triplets manually"""
        if len(self.person_data) < 2:
            raise ValueError("Need at least 2 persons for training")
        
        person_ids = list(self.person_data.keys())
        anchors, positives, negatives = [], [], []
        
        for _ in range(batch_size):
            # Select anchor person
            anchor_person_id = np.random.choice(person_ids)
            anchor_data = self.person_data[anchor_person_id]
            
            # Select anchor image
            anchor_img = np.random.choice(anchor_data['images'])
            anchors.append(self.transform(anchor_img))
            
            # Select positive image (same person)
            if len(anchor_data['images']) > 1:
                positive_candidates = [img for img in anchor_data['images'] if img != anchor_img]
                positive_img = np.random.choice(positive_candidates)
            else:
                # If only one image, create augmented version
                positive_img = self.augment_image(anchor_img)
            positives.append(self.transform(positive_img))
            
            # Select negative image (different person)
            negative_person_ids = [pid for pid in person_ids if pid != anchor_person_id]
            negative_person_id = np.random.choice(negative_person_ids)
            negative_img = np.random.choice(self.person_data[negative_person_id]['images'])
            negatives.append(self.transform(negative_img))
        
        # Stack tensors
        anchor_batch = torch.stack(anchors).to(self.device)
        positive_batch = torch.stack(positives).to(self.device)
        negative_batch = torch.stack(negatives).to(self.device)
        
        return anchor_batch, positive_batch, negative_batch
    
    def augment_image(self, img):
        """Simple image augmentation"""
        img_array = np.array(img)
        
        # Random brightness
        brightness = np.random.uniform(0.8, 1.2)
        img_array = np.clip(img_array * brightness, 0, 255).astype(np.uint8)
        
        return Image.fromarray(img_array)
    
    def train(self):
        """Training loop without DataLoader"""
        logger.info(f"Starting training on {self.device}")
        logger.info(f"Training {len(self.person_data)} persons for {self.num_epochs} epochs")
        
        self.model.train()
        losses = []
        
        batches_per_epoch = 50  # Number of batches per epoch
        
        for epoch in range(self.num_epochs):
            epoch_losses = []
            
            for batch_idx in range(batches_per_epoch):
                try:
                    # Generate triplet batch
                    anchor_batch, positive_batch, negative_batch = self.generate_triplet_batch()
                    
                    # Forward pass
                    anchor_embeddings = self.model(anchor_batch)
                    positive_embeddings = self.model(positive_batch)
                    negative_embeddings = self.model(negative_batch)
                    
                    # Calculate loss
                    loss = self.criterion(anchor_embeddings, positive_embeddings, negative_embeddings)
                    
                    # Backward pass
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                    
                    epoch_losses.append(loss.item())
                    
                except Exception as e:
                    logger.warning(f"Batch {batch_idx} failed: {e}")
                    continue
            
            avg_loss = np.mean(epoch_losses) if epoch_losses else 0.0
            losses.append(avg_loss)
            
            logger.info(f"Epoch {epoch+1}/{self.num_epochs} - Loss: {avg_loss:.4f}")
            
            # Save checkpoint every 5 epochs
            if (epoch + 1) % 5 == 0:
                self.save_model(f'checkpoint_epoch_{epoch+1}.pth')
        
        # Final save
        self.save_model('face_model.pth')
        logger.info("Training completed!")
        
        return losses
    
    def save_model(self, filename='face_model.pth'):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'person_data_info': {pid: {'id': data['id'], 'name': data['name'], 'num_images': len(data['images'])} 
                               for pid, data in self.person_data.items()}
        }
        
        torch.save(checkpoint, filename)
        logger.info(f"Model saved as {filename}")

def create_windows_test_data():
    """Create simple test data for Windows"""
    logger.info("Creating Windows-compatible test data...")
    
    test_dir = "dataset/windows_test"
    os.makedirs(test_dir, exist_ok=True)
    
    persons = [
        {"id": "win_001", "name": "Person_A"},
        {"id": "win_002", "name": "Person_B"},
        {"id": "win_003", "name": "Person_C"}
    ]
    
    colors = [(255, 100, 100), (100, 255, 100), (100, 100, 255)]
    
    for i, person in enumerate(persons):
        person_dir = os.path.join(test_dir, f"{person['id']}_{person['name']}")
        os.makedirs(person_dir, exist_ok=True)
        
        for j in range(4):  # 4 images per person
            # Create simple colored image
            color = tuple(max(0, min(255, c + j*20)) for c in colors[i])
            img = Image.new('RGB', (224, 224), color=color)
            
            # Add simple pattern
            from PIL import ImageDraw
            draw = ImageDraw.Draw(img)
            
            # Draw rectangle pattern
            for k in range(3):
                x = 50 + k*40
                y = 50 + k*40
                draw.rectangle([x, y, x+30, y+30], fill=(255, 255, 255), outline=(0, 0, 0))
            
            # Add person identifier
            draw.text((10, 10), f"{person['name']} {j+1}", fill=(255, 255, 255))
            
            img.save(os.path.join(person_dir, f"img_{j+1}.jpg"))
    
    logger.info(f"Created test data in {test_dir}")
    return test_dir

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Windows-Compatible Face Recognition Training')
    parser.add_argument('--data_dir', help='Training data directory')
    parser.add_argument('--create_data', action='store_true', help='Create test data')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    
    args = parser.parse_args()
    
    try:
        # Create test data if requested
        if args.create_data:
            data_dir = create_windows_test_data()
            if not args.data_dir:
                args.data_dir = data_dir
        
        # Use default data directory if not specified
        if not args.data_dir:
            if os.path.exists('dataset/demo_faces'):
                args.data_dir = 'dataset/demo_faces'
            elif os.path.exists('dataset/registered_faces'):
                args.data_dir = 'dataset/registered_faces'
            else:
                logger.error("No data directory found. Use --create_data to create test data.")
                return
        
        # Initialize trainer
        trainer = WindowsFriendlyTrainer(args.data_dir)
        trainer.num_epochs = args.epochs
        
        # Start training
        losses = trainer.train()
        
        print("\n" + "="*60)
        print("WINDOWS TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Model saved as 'face_model.pth'")
        print(f"Final loss: {losses[-1] if losses else 'N/A'}")
        print("\nNext steps:")
        print("1. Test recognition: python face_recognition_system.py --mode recognize --skip_download")
        print("2. Register persons: python face_recognition_system.py --mode register --skip_download")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        print(f"\nError: {e}")
        print("\nTry these solutions:")
        print("1. Create test data: python windows_train.py --create_data")
        print("2. Use fewer epochs: python windows_train.py --epochs 10")
        print("3. Check if data directory exists and has person folders with images")

if __name__ == '__main__':
    main()