# TIE Paper Reproduction Guide

This guide will help you reproduce the experiments from the paper "Mitigating Spurious Correlations in Zero-Shot Multimodal Models" (ICLR 2025).

## ✅ Setup Complete

Your environment is now fully set up with:
- PyTorch 2.9.0 with CUDA 12.8 support
- OpenCLIP for multimodal models
- All required dependencies
- Tesla T4 GPU available

## 📁 Repository Structure

```
TIE/
├── Table1-WB.ipynb      # Waterbirds dataset experiments
├── Table2-CelebA.ipynb  # CelebA dataset experiments  
├── Table3-ISIC.ipynb    # ISIC dataset experiments
├── Table3-Covid.ipynb   # COVID-19 dataset experiments
├── Table4-FMOW.ipynb    # FMOW dataset experiments
├── requirements.txt     # Dependencies
├── README.md           # Original README
└── test_setup.py       # Setup verification script
```

## 🎯 Key Concepts

**TIE (Translation for Invariant Embeddings)**: The main method that translates image embeddings to mitigate spurious correlations using text-derived spurious vectors.

**TIE***: A variant that automatically infers spurious labels using zero-shot capabilities instead of using ground-truth spurious labels.

## 🚀 Quick Start

### 1. Verify Setup
```bash
cd /workspace/TIE
python test_setup.py
```

### 2. Choose Your Experiment

The paper provides 5 main experiments corresponding to different datasets:

| Notebook | Dataset | Description |
|----------|---------|-------------|
| `Table1-WB.ipynb` | Waterbirds | Birds vs background spurious correlation |
| `Table2-CelebA.ipynb` | CelebA | Gender vs attributes spurious correlation |
| `Table3-ISIC.ipynb` | ISIC | Skin lesion classification |
| `Table3-Covid.ipynb` | COVID-19 | Chest X-ray classification |
| `Table4-FMOW.ipynb` | FMOW | Satellite image classification |

### 3. Dataset Requirements

**Important**: You need to download the datasets separately. The notebooks expect datasets to be in the parent directory (`../`):

```
workspace/
├── TIE/                 # This repository
├── waterbird/           # Waterbirds dataset
├── celeba/              # CelebA dataset  
├── isic/                # ISIC dataset
├── covid-chestxray/     # COVID-19 dataset
└── fmow/                # FMOW dataset
```

## 📊 Running Experiments

### Option 1: Using Jupyter Notebooks (Recommended)

1. Start Jupyter:
```bash
cd /workspace/TIE
jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

2. Open the desired notebook and run cells sequentially

### Option 2: Convert to Python Scripts

You can convert notebooks to Python scripts:
```bash
jupyter nbconvert --to python Table1-WB.ipynb
python Table1-WB.py
```

## ⚙️ Configuration Options

### Switching Between TIE and TIE*

In the notebooks, look for this line:
```python
a = True  # Use ground-truth spurious labels (TIE)
```

Change to:
```python
a = False  # Use zero-shot inferred spurious labels (TIE*)
```

### Switching CLIP Models

**Default (ViT-L/14):**
```python
model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained='laion2b_s32b_b82k')
model = model.to(device)
tokenizer = open_clip.get_tokenizer('ViT-L-14')
```

**Alternative (ViT-B/32):**
```python
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B/32", pretrained='openai')
model = model.to(device)
tokenizer = open_clip.get_tokenizer('ViT-B-32')
```

## 📈 Expected Results

The paper reports improvements in worst-group accuracy across all datasets:

- **Waterbirds**: Significant improvement in landbird-on-water and waterbird-on-land accuracy
- **CelebA**: Better performance on minority gender-attribute combinations
- **ISIC**: Improved skin lesion classification across different skin tones
- **COVID-19**: Better chest X-ray classification across different patient groups
- **FMOW**: Enhanced satellite image classification across different regions

## 🔧 Troubleshooting

### Common Issues:

1. **Dataset not found**: Ensure datasets are in the correct parent directory structure
2. **CUDA out of memory**: Reduce batch size in the notebooks
3. **Model download fails**: Check internet connection and retry

### Memory Optimization:

If you encounter memory issues:
```python
batch_size = 128  # Reduce from 256
torch.cuda.empty_cache()  # Clear GPU memory
```

## 📝 Key Implementation Details

### TIE Algorithm Steps:

1. **Spurious Vector Computation**: Extract spurious directions from text embeddings
2. **Translation Operation**: Apply translation to image embeddings along spurious directions
3. **Zero-shot Classification**: Use translated embeddings for final predictions

### Core Functions:

- `compute_spurious_vector()`: Computes spurious directions from text prompts
- `translate_embeddings()`: Applies translation operation
- `zero_shot_classify()`: Performs classification with translated embeddings

## 🎯 Next Steps

1. **Start with Waterbirds**: `Table1-WB.ipynb` is a good starting point
2. **Download datasets**: Follow the dataset preparation instructions in README.md
3. **Run experiments**: Execute notebooks cell by cell
4. **Compare results**: Check if your results match the paper's reported metrics

## 📚 Additional Resources

- **Paper**: [OpenReview Link](https://openreview.net/pdf?id=UsRKFYR4lM)
- **Original Repository**: https://github.com/lu876/TIE
- **OpenCLIP Documentation**: https://github.com/mlfoundations/open_clip

## 🤝 Support

If you encounter issues:
1. Check the troubleshooting section above
2. Verify your setup with `python test_setup.py`
3. Ensure datasets are properly downloaded and placed
4. Check GPU memory usage and reduce batch sizes if needed

Happy experimenting! 🚀