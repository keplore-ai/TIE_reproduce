#!/usr/bin/env python3
"""
Example script showing how to extract and run code from TIE notebooks.
This demonstrates the core TIE implementation from Table1-WB.ipynb.
"""

import torch
import torch.nn.functional as F
import open_clip
import numpy as np
import pandas as pd
from PIL import Image
import os
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as tfms
from sklearn.metrics import accuracy_score
import random

def seed_everything(seed=42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_transform_cub(train=True):
    """Get image transforms for CUB dataset."""
    if train:
        return tfms.Compose([
            tfms.Resize((224, 224)),
            tfms.RandomHorizontalFlip(),
            tfms.ToTensor(),
            tfms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return tfms.Compose([
            tfms.Resize((224, 224)),
            tfms.ToTensor(),
            tfms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

class MockWaterbirdsDataset(Dataset):
    """Mock dataset for demonstration when real Waterbirds dataset is not available."""
    
    def __init__(self, split='train', num_samples=100):
        self.split = split
        self.num_samples = num_samples
        
        # Create mock data
        self.data = []
        for i in range(num_samples):
            # Mock labels: 0=landbird, 1=waterbird
            y = i % 2
            # Mock spurious attribute: 0=land, 1=water
            # Create spurious correlation: landbirds often on land, waterbirds often on water
            if random.random() < 0.8:  # 80% spurious correlation
                a = y
            else:
                a = 1 - y
            
            self.data.append({
                'y': y,
                'a': a,
                'img_path': f'mock_image_{i}.jpg'
            })
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Create mock image based on labels
        if item['a'] == 0:  # land background
            color = (139, 69, 19)  # brown
        else:  # water background
            color = (0, 100, 200)  # blue
            
        # Add some variation based on bird type
        if item['y'] == 0:  # landbird
            color = tuple(min(255, c + 30) for c in color)
        
        img = Image.new('RGB', (224, 224), color=color)
        
        # Apply preprocessing (simplified)
        img_tensor = torch.tensor(np.array(img)).permute(2, 0, 1).float() / 255.0
        
        return img_tensor, item['y'], item['a'], img_tensor

def tie_translation(image_features, spurious_vector, alpha=1.0):
    """
    Apply TIE translation to image features.
    
    Args:
        image_features: Image embeddings [N, D]
        spurious_vector: Spurious direction vector [D]
        alpha: Translation strength
    
    Returns:
        Translated image features
    """
    # Project onto spurious vector
    projections = torch.sum(image_features * spurious_vector.unsqueeze(0), dim=-1, keepdim=True)
    
    # Translate
    translated_features = image_features - alpha * projections * spurious_vector.unsqueeze(0)
    
    # Normalize
    translated_features = F.normalize(translated_features, dim=-1)
    
    return translated_features

def compute_spurious_vector_from_text(model, tokenizer, device, spurious_prompts):
    """Compute spurious vector from text prompts."""
    text_tokens = tokenizer(spurious_prompts).to(device)
    
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features = F.normalize(text_features, dim=-1)
    
    # Compute difference vector
    spurious_vector = text_features[0] - text_features[1]  # land - water
    spurious_vector = F.normalize(spurious_vector, dim=-1)
    
    return spurious_vector

def zero_shot_classify(model, tokenizer, device, image_features, class_prompts):
    """Perform zero-shot classification."""
    text_tokens = tokenizer(class_prompts).to(device)
    
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features = F.normalize(text_features, dim=-1)
    
    # Compute similarities
    logits = (image_features @ text_features.T) * model.logit_scale.exp()
    
    return logits

def evaluate_model(model, tokenizer, device, dataloader, spurious_vector=None, alpha=1.0, use_tie=False):
    """Evaluate model performance."""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_spurious = []
    
    # Class prompts for Waterbirds
    class_prompts = [
        "a photo of a landbird",
        "a photo of a waterbird"
    ]
    
    with torch.no_grad():
        for batch_idx, (images, labels, spurious_labels, _) in enumerate(dataloader):
            images = images.to(device)
            labels = labels.to(device)
            spurious_labels = spurious_labels.to(device)
            
            # Get image features
            image_features = model.encode_image(images)
            image_features = F.normalize(image_features, dim=-1)
            
            # Apply TIE if requested
            if use_tie and spurious_vector is not None:
                image_features = tie_translation(image_features, spurious_vector, alpha)
            
            # Zero-shot classification
            logits = zero_shot_classify(model, tokenizer, device, image_features, class_prompts)
            preds = torch.argmax(logits, dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_spurious.extend(spurious_labels.cpu().numpy())
    
    # Compute metrics
    overall_acc = accuracy_score(all_labels, all_preds)
    
    # Compute worst-group accuracy
    group_accs = []
    for y in [0, 1]:
        for a in [0, 1]:
            mask = (np.array(all_labels) == y) & (np.array(all_spurious) == a)
            if np.sum(mask) > 0:
                group_acc = accuracy_score(np.array(all_labels)[mask], np.array(all_preds)[mask])
                group_accs.append(group_acc)
                print(f"Group (y={y}, a={a}): {group_acc:.3f} ({np.sum(mask)} samples)")
    
    worst_group_acc = min(group_accs) if group_accs else 0.0
    
    return overall_acc, worst_group_acc

def main():
    """Main function demonstrating TIE on Waterbirds-like task."""
    print("TIE Waterbirds Example")
    print("=" * 50)
    
    # Set random seed
    seed_everything(42)
    
    # Setup
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    batch_size = 32
    
    # Load CLIP model
    print("Loading CLIP model...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained='laion2b_s32b_b82k'
    )
    model = model.to(device)
    tokenizer = open_clip.get_tokenizer('ViT-L-14')
    print("✓ Model loaded")
    
    # Create mock datasets (replace with real Waterbirds dataset)
    print("\nCreating mock datasets...")
    train_dataset = MockWaterbirdsDataset('train', num_samples=200)
    test_dataset = MockWaterbirdsDataset('test', num_samples=100)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    print("✓ Datasets created")
    
    # Compute spurious vector from text
    print("\nComputing spurious vector...")
    spurious_prompts = [
        "a photo with land background",
        "a photo with water background"
    ]
    spurious_vector = compute_spurious_vector_from_text(model, tokenizer, device, spurious_prompts)
    print("✓ Spurious vector computed")
    
    # Evaluate without TIE
    print("\n" + "-" * 30)
    print("EVALUATION WITHOUT TIE")
    print("-" * 30)
    overall_acc, worst_group_acc = evaluate_model(
        model, tokenizer, device, test_loader, use_tie=False
    )
    print(f"Overall Accuracy: {overall_acc:.3f}")
    print(f"Worst Group Accuracy: {worst_group_acc:.3f}")
    
    # Evaluate with TIE
    print("\n" + "-" * 30)
    print("EVALUATION WITH TIE")
    print("-" * 30)
    overall_acc_tie, worst_group_acc_tie = evaluate_model(
        model, tokenizer, device, test_loader, 
        spurious_vector=spurious_vector, alpha=0.5, use_tie=True
    )
    print(f"Overall Accuracy: {overall_acc_tie:.3f}")
    print(f"Worst Group Accuracy: {worst_group_acc_tie:.3f}")
    
    # Summary
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"Overall Accuracy - Original: {overall_acc:.3f}, TIE: {overall_acc_tie:.3f}")
    print(f"Worst Group Accuracy - Original: {worst_group_acc:.3f}, TIE: {worst_group_acc_tie:.3f}")
    
    improvement = worst_group_acc_tie - worst_group_acc
    print(f"Worst Group Improvement: {improvement:+.3f}")
    
    if improvement > 0:
        print("✓ TIE improved worst-group accuracy!")
    else:
        print("⚠ TIE did not improve worst-group accuracy (this is expected with mock data)")
    
    print("\nNote: This uses mock data. For real results, use the Jupyter notebooks with actual datasets!")

if __name__ == "__main__":
    main()