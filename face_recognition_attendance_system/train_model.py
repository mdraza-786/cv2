# train_model.py - Training script for face recognition model
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import os
import cv2
import numpy as np
from PIL import Image
import json
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import logging
from face_recognition_system import FaceEmbeddingNet, FaceDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TripletLoss(nn.Module):
    """
    Triplet loss for face recognition training
    """
    def __init__(self, margin=0.5):
        super(TripletLoss, self).__init__()
        self.margin = margin
        
    def forward(self, anchor, positive, negative):
        distance_positive = torch.pow(anchor - positive, 2).sum(1)
        distance_negative = torch.pow(anchor - negative, 2).sum(1)
        losses = torch.relu(distance_positive - distance_negative + self.margin)
        return losses.mean()

class FaceDataset(Dataset):
    """
    Dataset class for face recognition training
    """
    def __init__(self, data_dir, transform=None, max_samples_per_person=50):
        self.data_dir = data_dir
        self.transform = transform
        self.max_samples_per_person = max_samples_per_person
        
        self.face_detector = FaceDetector()
        self.samples = []
        self.person_to_idx = {}
        self.idx_to_person = {}
        
        self._load_dataset()
        
    def _load_dataset(self):
        """Load dataset from directory structure"""
        person_idx = 0
        
        for person_folder in os.listdir(self.data_dir):
            person_path = os.path.join(self.data_dir, person_folder)
            
            if not os.path.isdir(person_path):
                continue
                
            # Extract person info from folder name (format: id_name)
            if '_' in person_folder:
                person_id = person_folder.split('_')[0]
                person_name = '_'.join(person_folder.split('_')[1:])
            else:
                person_id = person_folder
                person_name = person_folder
                
            self.person_to_idx[person_id] = person_idx
            self.idx_to_person[person_idx] = {'id': person_id, 'name': person_name}
            
            # Load images for this person
            image_files = [f for f in os.listdir(person_path) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            face_images = []
            for img_file in image_files[:self.max_samples_per_person]:
                img_path = os.path.join(person_path, img_file)
                face_img = self._extract_face_from_image(img_path)
                if face_img is not None:
                    face_images.append(face_img)
                    
            # Accept persons with at least 1 image (reduced from 2)
            if len(face_images) >= 1:
                for face_img in face_images:
                    self.samples.append({
                        'image': face_img,
                        'person_idx': person_idx,
                        'person_id': person_id,
                        'person_name': person_name
                    })
                    
                logger.info(f"Loaded {len(face_images)} images for {person_name}")
                person_idx += 1
            else:
                logger.warning(f"Skipping {person_name} - no valid face images found")
                
        logger.info(f"Total dataset: {len(self.samples)} samples from {person_idx} persons")
        
    def _extract_face_from_image(self, image_path):
        """Extract face from image using face detector"""
        try:
            frame = cv2.imread(image_path)
            if frame is None:
                return None
                
            faces = self.face_detector.detect_faces(frame)
            
            if faces:
                # Use the largest face
                face = max(faces, key=lambda x: (x[2]-x[0]) * (x[3]-x[1]))
                x1, y1, x2, y2 = face[:4]
                
                face_img = frame[y1:y2, x1:x2]
                if face_img.size > 0:
                    # Convert to RGB
                    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                    return Image.fromarray(face_img)
                    
        except Exception as e:
            logger.error(f"Error processing {image_path}: {e}")
            
        return None
        
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = sample['image']
        person_idx = sample['person_idx']
        
        if self.transform:
            image = self.transform(image)
            
        return image, person_idx

class TripletDataset(Dataset):
    """
    Dataset for triplet loss training
    """
    def __init__(self, face_dataset, num_triplets=10000):
        self.face_dataset = face_dataset
        self.num_triplets = num_triplets
        self.person_to_samples = {}
        
        # Group samples by person
        for i, sample in enumerate(face_dataset.samples):
            person_idx = sample['person_idx']
            if person_idx not in self.person_to_samples:
                self.person_to_samples[person_idx] = []
            self.person_to_samples[person_idx].append(i)
            
    def __len__(self):
        return self.num_triplets
        
    def __getitem__(self, idx):
        # Get available persons
        available_persons = list(self.person_to_samples.keys())
        
        if len(available_persons) < 2:
            raise ValueError("Need at least 2 persons for triplet generation")
        
        # Select anchor person randomly
        anchor_person = np.random.choice(available_persons)
        anchor_samples = self.person_to_samples[anchor_person]
        
        # Select anchor sample
        anchor_idx = np.random.choice(anchor_samples)
        
        # Select positive sample (same person)
        if len(anchor_samples) > 1:
            # Multiple samples available, choose different one
            positive_candidates = [s for s in anchor_samples if s != anchor_idx]
            positive_idx = np.random.choice(positive_candidates)
        else:
            # Only one sample, use the same (will be augmented differently)
            positive_idx = anchor_idx
        
        # Select negative from different person
        negative_persons = [p for p in available_persons if p != anchor_person]
        negative_person = np.random.choice(negative_persons)
        negative_idx = np.random.choice(self.person_to_samples[negative_person])
        
        # Get images
        anchor_img, _ = self.face_dataset[anchor_idx]
        positive_img, _ = self.face_dataset[positive_idx]
        negative_img, _ = self.face_dataset[negative_idx]
        
        return anchor_img, positive_img, negative_img

class ModelTrainer:
    """
    Main training class for face recognition model
    """
    def __init__(self, data_dir, model_save_path='face_model.pth'):
        self.data_dir = data_dir
        self.model_save_path = model_save_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Data transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Initialize model
        self.model = FaceEmbeddingNet(embedding_dim=512).to(self.device)
        
        # Training parameters
        self.learning_rate = 0.001
        self.batch_size = 32
        self.num_epochs = 50
        self.triplet_margin = 0.5
        
        # Loss and optimizer
        self.criterion = TripletLoss(margin=self.triplet_margin)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=15, gamma=0.1)
        
        # Training history
        self.train_losses = []
        
    def prepare_data(self):
        """Prepare training data"""
        logger.info("Preparing training data...")
        
        # Load face dataset
        self.face_dataset = FaceDataset(
            self.data_dir, 
            transform=self.transform,
            max_samples_per_person=20
        )
        
        num_persons = len(self.face_dataset.person_to_idx)
        logger.info(f"Found {num_persons} persons in dataset")
        
        # Check if we have enough persons and samples for training
        if num_persons < 2:
            logger.error(f"Need at least 2 persons for triplet loss training, found {num_persons}")
            logger.info("Creating additional synthetic persons for training...")
            
            # Create synthetic variations if we don't have enough persons
            self._create_synthetic_persons()
            num_persons = len(self.face_dataset.person_to_idx)
        
        # Check samples per person for triplet generation
        samples_per_person = {}
        for sample in self.face_dataset.samples:
            person_idx = sample['person_idx']
            if person_idx not in samples_per_person:
                samples_per_person[person_idx] = 0
            samples_per_person[person_idx] += 1
        
        # Ensure we have enough samples for triplet generation
        min_samples = min(samples_per_person.values()) if samples_per_person else 0
        if min_samples < 2:
            logger.warning("Some persons have only 1 image. Creating augmented copies...")
            self._augment_single_image_persons()
            
        # Create triplet dataset
        self.triplet_dataset = TripletDataset(
            self.face_dataset, 
            num_triplets=max(1000, len(self.face_dataset) * 5)  # Reduced from 10
        )
        
        # Create data loader
        self.data_loader = DataLoader(
            self.triplet_dataset, 
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=2  # Reduced from 4 for better stability
        )
        
        logger.info(f"Training data prepared: {len(self.triplet_dataset)} triplets")
    
    def _create_synthetic_persons(self):
        """Create synthetic persons by augmenting existing ones"""
        original_samples = self.face_dataset.samples.copy()
        original_person_count = len(self.face_dataset.person_to_idx)
        
        for sample in original_samples:
            # Create a synthetic variant
            synthetic_person_idx = len(self.face_dataset.person_to_idx)
            synthetic_id = f"synthetic_{sample['person_id']}"
            synthetic_name = f"Synthetic_{sample['person_name']}"
            
            # Add to mappings
            self.face_dataset.person_to_idx[synthetic_id] = synthetic_person_idx
            self.face_dataset.idx_to_person[synthetic_person_idx] = {
                'id': synthetic_id, 
                'name': synthetic_name
            }
            
            # Create augmented version of the image
            augmented_img = self._augment_image(sample['image'])
            
            self.face_dataset.samples.append({
                'image': augmented_img,
                'person_idx': synthetic_person_idx,
                'person_id': synthetic_id,
                'person_name': synthetic_name
            })
        
        logger.info(f"Created {len(self.face_dataset.person_to_idx) - original_person_count} synthetic persons")
    
    def _augment_single_image_persons(self):
        """Create additional samples for persons with only one image"""
        samples_to_add = []
        
        # Count samples per person
        samples_per_person = {}
        for sample in self.face_dataset.samples:
            person_idx = sample['person_idx']
            if person_idx not in samples_per_person:
                samples_per_person[person_idx] = []
            samples_per_person[person_idx].append(sample)
        
        # Add augmented samples for persons with only 1 image
        for person_idx, person_samples in samples_per_person.items():
            if len(person_samples) == 1:
                original_sample = person_samples[0]
                # Create 2 augmented versions
                for i in range(2):
                    augmented_img = self._augment_image(original_sample['image'])
                    samples_to_add.append({
                        'image': augmented_img,
                        'person_idx': original_sample['person_idx'],
                        'person_id': original_sample['person_id'],
                        'person_name': original_sample['person_name']
                    })
        
        self.face_dataset.samples.extend(samples_to_add)
        logger.info(f"Added {len(samples_to_add)} augmented samples")
    
    def _augment_image(self, image):
        """Apply augmentations to create variations"""
        # Convert PIL to numpy for OpenCV operations
        img_np = np.array(image)
        
        # Random brightness adjustment
        brightness = np.random.uniform(0.7, 1.3)
        img_np = np.clip(img_np * brightness, 0, 255).astype(np.uint8)
        
        # Random horizontal flip (50% chance)
        if np.random.random() > 0.5:
            img_np = cv2.flip(img_np, 1)
        
        # Random rotation (-10 to +10 degrees)
        angle = np.random.uniform(-10, 10)
        h, w = img_np.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        img_np = cv2.warpAffine(img_np, M, (w, h))
        
        # Convert back to PIL
        return Image.fromarray(img_np)
        
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        
        progress_bar = tqdm(self.data_loader, desc=f'Epoch {epoch+1}/{self.num_epochs}')
        
        for batch_idx, (anchor, positive, negative) in enumerate(progress_bar):
            anchor = anchor.to(self.device)
            positive = positive.to(self.device) 
            negative = negative.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            anchor_emb = self.model(anchor)
            positive_emb = self.model(positive)
            negative_emb = self.model(negative)
            
            # Calculate loss
            loss = self.criterion(anchor_emb, positive_emb, negative_emb)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Update running loss
            running_loss += loss.item()
            
            # Update progress bar
            avg_loss = running_loss / (batch_idx + 1)
            progress_bar.set_postfix({'Loss': f'{avg_loss:.4f}'})
            
        epoch_loss = running_loss / len(self.data_loader)
        self.train_losses.append(epoch_loss)
        
        return epoch_loss
        
    def validate_model(self):
        """Simple validation using same-person vs different-person similarities"""
        self.model.eval()
        
        same_person_sims = []
        diff_person_sims = []
        
        with torch.no_grad():
            # Sample validation pairs
            for _ in range(100):
                # Same person pair
                person_idx = np.random.choice(list(self.face_dataset.person_to_samples.keys()))
                person_samples = self.face_dataset.person_to_samples[person_idx]
                
                if len(person_samples) >= 2:
                    idx1, idx2 = np.random.choice(person_samples, 2, replace=False)
                    
                    img1, _ = self.face_dataset[idx1]
                    img2, _ = self.face_dataset[idx2]
                    
                    emb1 = self.model(img1.unsqueeze(0).to(self.device))
                    emb2 = self.model(img2.unsqueeze(0).to(self.device))
                    
                    similarity = torch.cosine_similarity(emb1, emb2).item()
                    same_person_sims.append(similarity)
                
                # Different person pair
                person1_idx = np.random.choice(list(self.face_dataset.person_to_samples.keys()))
                person2_idx = np.random.choice(
                    [p for p in self.face_dataset.person_to_samples.keys() if p != person1_idx]
                )
                
                idx1 = np.random.choice(self.face_dataset.person_to_samples[person1_idx])
                idx2 = np.random.choice(self.face_dataset.person_to_samples[person2_idx])
                
                img1, _ = self.face_dataset[idx1]
                img2, _ = self.face_dataset[idx2]
                
                emb1 = self.model(img1.unsqueeze(0).to(self.device))
                emb2 = self.model(img2.unsqueeze(0).to(self.device))
                
                similarity = torch.cosine_similarity(emb1, emb2).item()
                diff_person_sims.append(similarity)
        
        same_person_avg = np.mean(same_person_sims)
        diff_person_avg = np.mean(diff_person_sims)
        
        logger.info(f"Validation - Same person avg similarity: {same_person_avg:.4f}")
        logger.info(f"Validation - Different person avg similarity: {diff_person_avg:.4f}")
        logger.info(f"Validation - Separation: {same_person_avg - diff_person_avg:.4f}")
        
        return same_person_avg, diff_person_avg
        
    def save_model(self, epoch, loss):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss,
            'person_to_idx': self.face_dataset.person_to_idx,
            'idx_to_person': self.face_dataset.idx_to_person
        }
        
        torch.save(checkpoint, self.model_save_path)
        logger.info(f"Model saved to {self.model_save_path}")
        
    def plot_training_history(self):
        """Plot training loss history"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='Training Loss')
        plt.title('Training Loss History')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig('training_history.png')
        plt.show()
        
    def train(self):
        """Main training loop"""
        logger.info("Starting training...")
        
        # Prepare data
        self.prepare_data()
        
        best_separation = 0
        
        for epoch in range(self.num_epochs):
            # Train epoch
            epoch_loss = self.train_epoch(epoch)
            
            # Update learning rate
            self.scheduler.step()
            
            # Validate every 5 epochs
            if (epoch + 1) % 5 == 0:
                same_sim, diff_sim = self.validate_model()
                separation = same_sim - diff_sim
                
                # Save best model
                if separation > best_separation:
                    best_separation = separation
                    self.save_model(epoch, epoch_loss)
                    logger.info(f"New best model saved (separation: {separation:.4f})")
            
            logger.info(f"Epoch {epoch+1}/{self.num_epochs} - Loss: {epoch_loss:.4f}")
        
        # Final model save
        self.save_model(self.num_epochs - 1, self.train_losses[-1])
        
        # Plot training history
        self.plot_training_history()
        
        logger.info("Training completed!")

def main():
    parser = argparse.ArgumentParser(description='Train Face Recognition Model')
    parser.add_argument('--data_dir', required=True, 
                       help='Directory containing person folders with face images')
    parser.add_argument('--model_path', default='face_model.pth',
                       help='Path to save trained model')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = ModelTrainer(args.data_dir, args.model_path)
    
    # Set training parameters
    trainer.num_epochs = args.epochs
    trainer.batch_size = args.batch_size
    trainer.learning_rate = args.learning_rate
    
    # Update optimizer with new learning rate
    trainer.optimizer = optim.Adam(trainer.model.parameters(), lr=trainer.learning_rate)
    
    try:
        # Start training
        trainer.train()
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        # Save current model
        trainer.save_model(len(trainer.train_losses), trainer.train_losses[-1])
    except Exception as e:
        logger.error(f"Training error: {e}")
        raise

if __name__ == '__main__':
    main()