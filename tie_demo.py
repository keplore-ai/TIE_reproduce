#!/usr/bin/env python3
"""
TIE (Translation for Invariant Embeddings) Demo Script

This script demonstrates the core TIE methodology using synthetic examples.
It shows how to:
1. Compute spurious vectors from text prompts
2. Apply translation operations to image embeddings
3. Perform zero-shot classification with translated embeddings

This is a simplified demonstration that doesn't require downloading large datasets.
"""

import torch
import torch.nn.functional as F
import open_clip
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from typing import List, Tuple
import random

# Set random seeds for reproducibility
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class TIEDemo:
    """Demonstration of TIE methodology."""
    
    def __init__(self, model_name="ViT-L-14", pretrained='laion2b_s32b_b82k'):
        """Initialize TIE demo with CLIP model."""
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Load CLIP model
        print(f"Loading {model_name} model...")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = self.model.to(self.device)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        print("✓ Model loaded successfully")
    
    def compute_spurious_vector(self, spurious_prompts: List[str]) -> torch.Tensor:
        """
        Compute spurious vector from text prompts.
        
        Args:
            spurious_prompts: List of text prompts representing spurious attributes
            
        Returns:
            Spurious vector in the embedding space
        """
        print(f"Computing spurious vector from {len(spurious_prompts)} prompts...")
        
        # Tokenize prompts
        text_tokens = self.tokenizer(spurious_prompts).to(self.device)
        
        # Get text embeddings
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features = F.normalize(text_features, dim=-1)
        
        # Compute spurious vector as the mean difference
        if len(spurious_prompts) == 2:
            spurious_vector = text_features[0] - text_features[1]
        else:
            # For multiple prompts, use PCA or mean
            spurious_vector = torch.mean(text_features, dim=0)
        
        spurious_vector = F.normalize(spurious_vector, dim=-1)
        print(f"✓ Spurious vector computed (shape: {spurious_vector.shape})")
        
        return spurious_vector
    
    def translate_embeddings(self, image_embeddings: torch.Tensor, 
                           spurious_vector: torch.Tensor, 
                           alpha: float = 1.0) -> torch.Tensor:
        """
        Apply TIE translation to image embeddings.
        
        Args:
            image_embeddings: Image embeddings to translate
            spurious_vector: Spurious direction vector
            alpha: Translation strength
            
        Returns:
            Translated image embeddings
        """
        print(f"Applying TIE translation (alpha={alpha})...")
        
        # Project image embeddings onto spurious vector
        projections = torch.sum(image_embeddings * spurious_vector.unsqueeze(0), dim=-1, keepdim=True)
        
        # Translate embeddings
        translated_embeddings = image_embeddings - alpha * projections * spurious_vector.unsqueeze(0)
        
        # Normalize translated embeddings
        translated_embeddings = F.normalize(translated_embeddings, dim=-1)
        
        print(f"✓ Translation applied to {image_embeddings.shape[0]} embeddings")
        return translated_embeddings
    
    def zero_shot_classify(self, image_embeddings: torch.Tensor, 
                          class_prompts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform zero-shot classification.
        
        Args:
            image_embeddings: Image embeddings (possibly translated)
            class_prompts: List of class description prompts
            
        Returns:
            Logits and probabilities
        """
        print(f"Performing zero-shot classification with {len(class_prompts)} classes...")
        
        # Get text embeddings for classes
        text_tokens = self.tokenizer(class_prompts).to(self.device)
        
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features = F.normalize(text_features, dim=-1)
        
        # Compute similarities
        logits = (image_embeddings @ text_features.T) * self.model.logit_scale.exp()
        probabilities = F.softmax(logits, dim=-1)
        
        print(f"✓ Classification completed")
        return logits, probabilities
    
    def create_synthetic_images(self, colors: List[str], objects: List[str], 
                              num_per_combination: int = 2) -> List[Image.Image]:
        """Create synthetic colored images for demonstration."""
        images = []
        color_map = {
            'red': (255, 0, 0),
            'blue': (0, 0, 255), 
            'green': (0, 255, 0),
            'yellow': (255, 255, 0),
            'purple': (128, 0, 128),
            'orange': (255, 165, 0)
        }
        
        for color in colors:
            for obj in objects:
                for i in range(num_per_combination):
                    # Create colored image
                    rgb_color = color_map.get(color, (128, 128, 128))
                    img = Image.new('RGB', (224, 224), color=rgb_color)
                    images.append(img)
        
        return images
    
    def demonstrate_waterbirds_scenario(self):
        """Demonstrate TIE on a Waterbirds-like scenario."""
        print("\n" + "="*60)
        print("WATERBIRDS-LIKE SCENARIO DEMONSTRATION")
        print("="*60)
        
        # Define spurious correlation: background type
        spurious_prompts = [
            "a photo with water background",
            "a photo with land background"
        ]
        
        # Define target classes
        class_prompts = [
            "a photo of a waterbird",
            "a photo of a landbird"
        ]
        
        # Create synthetic images (colored squares representing different scenarios)
        print("\nCreating synthetic images...")
        colors = ['blue', 'green']  # blue=water-like, green=land-like
        objects = ['bird1', 'bird2']  # representing waterbird vs landbird
        images = self.create_synthetic_images(colors, objects, num_per_combination=3)
        
        # Process images
        image_tensors = torch.stack([self.preprocess(img) for img in images]).to(self.device)
        
        # Get image embeddings
        with torch.no_grad():
            original_embeddings = self.model.encode_image(image_tensors)
            original_embeddings = F.normalize(original_embeddings, dim=-1)
        
        print(f"✓ Processed {len(images)} synthetic images")
        
        # Compute spurious vector
        spurious_vector = self.compute_spurious_vector(spurious_prompts)
        
        # Apply TIE translation
        translated_embeddings = self.translate_embeddings(
            original_embeddings, spurious_vector, alpha=0.5
        )
        
        # Classify with original embeddings
        print("\n--- Original Classification ---")
        orig_logits, orig_probs = self.zero_shot_classify(original_embeddings, class_prompts)
        
        # Classify with translated embeddings  
        print("\n--- TIE Classification ---")
        tie_logits, tie_probs = self.zero_shot_classify(translated_embeddings, class_prompts)
        
        # Display results
        self.display_results(orig_probs, tie_probs, class_prompts, colors, objects)
    
    def demonstrate_celeba_scenario(self):
        """Demonstrate TIE on a CelebA-like scenario."""
        print("\n" + "="*60)
        print("CELEBA-LIKE SCENARIO DEMONSTRATION")
        print("="*60)
        
        # Define spurious correlation: gender
        spurious_prompts = [
            "a photo of a male person",
            "a photo of a female person"
        ]
        
        # Define target classes (e.g., hair color)
        class_prompts = [
            "a person with blonde hair",
            "a person with dark hair"
        ]
        
        # Create synthetic images
        print("\nCreating synthetic images...")
        colors = ['yellow', 'purple']  # yellow=blonde-like, purple=dark-like
        objects = ['person1', 'person2']  # representing male vs female
        images = self.create_synthetic_images(colors, objects, num_per_combination=3)
        
        # Process images
        image_tensors = torch.stack([self.preprocess(img) for img in images]).to(self.device)
        
        # Get image embeddings
        with torch.no_grad():
            original_embeddings = self.model.encode_image(image_tensors)
            original_embeddings = F.normalize(original_embeddings, dim=-1)
        
        print(f"✓ Processed {len(images)} synthetic images")
        
        # Compute spurious vector
        spurious_vector = self.compute_spurious_vector(spurious_prompts)
        
        # Apply TIE translation
        translated_embeddings = self.translate_embeddings(
            original_embeddings, spurious_vector, alpha=0.3
        )
        
        # Classify with original embeddings
        print("\n--- Original Classification ---")
        orig_logits, orig_probs = self.zero_shot_classify(original_embeddings, class_prompts)
        
        # Classify with translated embeddings
        print("\n--- TIE Classification ---")
        tie_logits, tie_probs = self.zero_shot_classify(translated_embeddings, class_prompts)
        
        # Display results
        self.display_results(orig_probs, tie_probs, class_prompts, colors, objects)
    
    def display_results(self, orig_probs: torch.Tensor, tie_probs: torch.Tensor,
                       class_prompts: List[str], colors: List[str], objects: List[str]):
        """Display classification results comparison."""
        print("\n" + "-"*60)
        print("RESULTS COMPARISON")
        print("-"*60)
        
        orig_probs_np = orig_probs.detach().cpu().numpy()
        tie_probs_np = tie_probs.detach().cpu().numpy()
        
        # Create labels for images
        labels = []
        for color in colors:
            for obj in objects:
                for i in range(3):  # num_per_combination
                    labels.append(f"{color}_{obj}_{i}")
        
        print(f"{'Image':<15} {'Original':<25} {'TIE':<25} {'Change':<15}")
        print("-" * 80)
        
        for i, label in enumerate(labels):
            orig_pred = np.argmax(orig_probs_np[i])
            tie_pred = np.argmax(tie_probs_np[i])
            
            orig_conf = orig_probs_np[i, orig_pred]
            tie_conf = tie_probs_np[i, tie_pred]
            
            change = "✓" if orig_pred != tie_pred else "-"
            
            print(f"{label:<15} {class_prompts[orig_pred][:20]:<25} "
                  f"{class_prompts[tie_pred][:20]:<25} {change:<15}")
        
        # Summary statistics
        print("\n" + "-"*60)
        print("SUMMARY")
        print("-"*60)
        
        orig_preds = np.argmax(orig_probs_np, axis=1)
        tie_preds = np.argmax(tie_probs_np, axis=1)
        
        changes = np.sum(orig_preds != tie_preds)
        print(f"Predictions changed: {changes}/{len(labels)} ({changes/len(labels)*100:.1f}%)")
        
        # Average confidence
        orig_avg_conf = np.mean(np.max(orig_probs_np, axis=1))
        tie_avg_conf = np.mean(np.max(tie_probs_np, axis=1))
        
        print(f"Average confidence - Original: {orig_avg_conf:.3f}, TIE: {tie_avg_conf:.3f}")

def main():
    """Run TIE demonstrations."""
    print("TIE (Translation for Invariant Embeddings) Demonstration")
    print("=" * 60)
    
    # Set random seed
    seed_everything(42)
    
    # Initialize TIE demo
    demo = TIEDemo()
    
    # Run demonstrations
    demo.demonstrate_waterbirds_scenario()
    demo.demonstrate_celeba_scenario()
    
    print("\n" + "="*60)
    print("DEMONSTRATION COMPLETE")
    print("="*60)
    print("\nKey Takeaways:")
    print("1. TIE computes spurious vectors from text prompts")
    print("2. Image embeddings are translated along spurious directions")
    print("3. Translation helps reduce spurious correlations")
    print("4. Zero-shot classification is performed with translated embeddings")
    print("\nTo run real experiments, use the Jupyter notebooks with actual datasets!")

if __name__ == "__main__":
    main()