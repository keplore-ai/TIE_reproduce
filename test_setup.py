#!/usr/bin/env python3
"""
Test script to verify TIE setup is working correctly.
This script tests the basic imports and model loading functionality.
"""

import sys
import torch
import open_clip
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def test_basic_imports():
    """Test if all required packages can be imported."""
    print("Testing basic imports...")
    
    try:
        import torch
        import torchvision
        import open_clip
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import sklearn
        import transformers
        print("✓ All basic imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_cuda_availability():
    """Test CUDA availability."""
    print("\nTesting CUDA availability...")
    
    if torch.cuda.is_available():
        print(f"✓ CUDA is available")
        print(f"  - CUDA version: {torch.version.cuda}")
        print(f"  - Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  - GPU {i}: {torch.cuda.get_device_name(i)}")
        return True
    else:
        print("⚠ CUDA is not available, will use CPU")
        return False

def test_clip_model_loading():
    """Test loading CLIP models as used in TIE."""
    print("\nTesting CLIP model loading...")
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    try:
        # Test ViT-L/14 model (default in TIE)
        print("Loading ViT-L/14 model...")
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", 
            pretrained='laion2b_s32b_b82k'
        )
        model = model.to(device)
        tokenizer = open_clip.get_tokenizer('ViT-L-14')
        print("✓ ViT-L/14 model loaded successfully")
        
        # Test ViT-B/32 model (alternative in TIE)
        print("Loading ViT-B/32 model...")
        model_b32, _, preprocess_b32 = open_clip.create_model_and_transforms(
            "ViT-B/32", 
            pretrained='openai'
        )
        model_b32 = model_b32.to(device)
        tokenizer_b32 = open_clip.get_tokenizer('ViT-B-32')
        print("✓ ViT-B/32 model loaded successfully")
        
        return True, model, preprocess, tokenizer
        
    except Exception as e:
        print(f"✗ Error loading CLIP models: {e}")
        return False, None, None, None

def test_basic_inference():
    """Test basic CLIP inference."""
    print("\nTesting basic CLIP inference...")
    
    success, model, preprocess, tokenizer = test_clip_model_loading()
    if not success:
        return False
    
    try:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        # Create a dummy image
        dummy_image = Image.new('RGB', (224, 224), color='red')
        image_tensor = preprocess(dummy_image).unsqueeze(0).to(device)
        
        # Create dummy text
        text_tokens = tokenizer(["a red image", "a blue image"]).to(device)
        
        # Run inference
        with torch.no_grad():
            image_features = model.encode_image(image_tensor)
            text_features = model.encode_text(text_tokens)
            
            # Compute similarities
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            similarities = (image_features @ text_features.T)
            
        print(f"✓ Basic inference successful")
        print(f"  - Image features shape: {image_features.shape}")
        print(f"  - Text features shape: {text_features.shape}")
        print(f"  - Similarities: {similarities.cpu().numpy()}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error in basic inference: {e}")
        return False

def main():
    """Run all tests."""
    print("=" * 60)
    print("TIE Setup Verification")
    print("=" * 60)
    
    # Run tests
    tests_passed = 0
    total_tests = 4
    
    if test_basic_imports():
        tests_passed += 1
    
    if test_cuda_availability():
        tests_passed += 1
    
    if test_clip_model_loading()[0]:
        tests_passed += 1
    
    if test_basic_inference():
        tests_passed += 1
    
    print("\n" + "=" * 60)
    print(f"Test Results: {tests_passed}/{total_tests} tests passed")
    
    if tests_passed == total_tests:
        print("✓ Setup verification successful! You're ready to run TIE experiments.")
    else:
        print("⚠ Some tests failed. Please check the error messages above.")
    
    print("=" * 60)

if __name__ == "__main__":
    main()