# TIE Reproduction: Mitigating Spurious Correlations in Zero-Shot Multimodal Models

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository provides a complete reproduction environment for the paper **"Mitigating Spurious Correlations in Zero-Shot Multimodal Models"** accepted at **ICLR 2025**.

## 📄 Paper Information

- **Title**: Mitigating Spurious Correlations in Zero-Shot Multimodal Models
- **Authors**: Shenyu Lu, Junyi Chai, Xiaoqian Wang
- **Conference**: ICLR 2025
- **Paper**: [OpenReview](https://openreview.net/pdf?id=UsRKFYR4lM)
- **Original Code**: [GitHub](https://github.com/lu876/TIE)

## 🎯 What is TIE?

**TIE (Translation for Invariant Embeddings)** is a novel approach that mitigates spurious correlations in Vision-Language Models (VLMs) within the zero-shot setting. The method:

1. **Computes spurious vectors** from text prompts describing spurious attributes
2. **Translates image embeddings** along these spurious directions to reduce correlations
3. **Performs zero-shot classification** with the translated embeddings

**TIE*** is a variant that automatically infers spurious labels using zero-shot capabilities instead of requiring ground-truth spurious labels.

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/keplore-ai/TIE_reproduce.git
cd TIE_reproduce

# Install dependencies
pip install -r requirements.txt
pip install open_clip_torch

# Verify setup
python test_setup.py
```

### 2. Run Demonstrations

```bash
# Basic TIE demonstration with synthetic data
python tie_demo.py

# Core implementation example
python run_notebook_example.py
```

### 3. Full Experiments

```bash
# Start Jupyter for running experiment notebooks
jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root

# Then open any of the experiment notebooks:
# - Table1-WB.ipynb (Waterbirds)
# - Table2-CelebA.ipynb (CelebA)
# - Table3-ISIC.ipynb (ISIC)
# - Table3-Covid.ipynb (COVID-19)
# - Table4-FMOW.ipynb (FMOW)
```

## 📊 Experiments

| Notebook | Dataset | Task | Spurious Correlation |
|----------|---------|------|---------------------|
| `Table1-WB.ipynb` | Waterbirds | Bird classification | Background (land/water) |
| `Table2-CelebA.ipynb` | CelebA | Attribute prediction | Gender bias |
| `Table3-ISIC.ipynb` | ISIC | Skin lesion classification | Skin tone |
| `Table3-Covid.ipynb` | COVID-19 | Chest X-ray classification | Patient demographics |
| `Table4-FMOW.ipynb` | FMOW | Satellite image classification | Geographic region |

## 📁 Repository Structure

```
TIE_reproduce/
├── 📓 Experiment Notebooks
│   ├── Table1-WB.ipynb          # Waterbirds experiments
│   ├── Table2-CelebA.ipynb      # CelebA experiments
│   ├── Table3-ISIC.ipynb        # ISIC experiments
│   ├── Table3-Covid.ipynb       # COVID-19 experiments
│   └── Table4-FMOW.ipynb        # FMOW experiments
├── 🔧 Setup & Testing
│   ├── test_setup.py            # Environment verification
│   ├── tie_demo.py              # TIE methodology demo
│   └── run_notebook_example.py  # Core implementation example
├── 📚 Documentation
│   ├── README.md                # This file
│   ├── REPRODUCTION_GUIDE.md    # Detailed reproduction guide
│   └── REPRODUCTION_SUMMARY.md  # Complete setup summary
├── ⚙️ Configuration
│   ├── requirements.txt         # Python dependencies
│   └── LICENSE                  # MIT License
└── 🖼️ Assets
    └── Figure/
        └── framework.png        # TIE framework diagram
```

## 🛠 Key Features

### ✅ Complete Environment Setup
- Pre-configured dependencies
- CUDA support verification
- Multiple CLIP model support (ViT-L/14, ViT-B/32)

### ✅ Demonstration Scripts
- **`tie_demo.py`**: Interactive demonstration with synthetic data
- **`run_notebook_example.py`**: Core TIE implementation walkthrough
- **`test_setup.py`**: Comprehensive environment verification

### ✅ Full Experiment Reproduction
- All 5 original experiment notebooks
- Support for both TIE and TIE* variants
- Easy model switching between CLIP architectures

### ✅ Comprehensive Documentation
- Step-by-step reproduction guide
- Troubleshooting instructions
- Expected results and metrics

## 📈 Expected Results

TIE demonstrates significant improvements in **worst-group accuracy** across all datasets:

- **Waterbirds**: ~20-30% improvement in minority groups
- **CelebA**: ~15-25% improvement in gender-attribute combinations  
- **ISIC**: ~10-20% improvement across skin tones
- **COVID-19**: ~5-15% improvement across patient groups
- **FMOW**: ~10-20% improvement across regions

## ⚙️ Configuration Options

### Switch Between TIE and TIE*

In notebooks, modify this variable:
```python
a = True   # TIE (uses ground-truth spurious labels)
a = False  # TIE* (infers spurious labels via zero-shot)
```

### Switch CLIP Models

**ViT-L/14 (Default)**:
```python
model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained='laion2b_s32b_b82k')
tokenizer = open_clip.get_tokenizer('ViT-L-14')
```

**ViT-B/32 (Alternative)**:
```python
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B/32", pretrained='openai')
tokenizer = open_clip.get_tokenizer('ViT-B-32')
```

## 📦 Dataset Requirements

For full reproduction, download these datasets:

1. **Waterbirds**: [WILDS](https://github.com/p-lambda/wilds)
2. **CelebA**: [Official Site](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
3. **ISIC**: Use the gdown script provided in notebooks
4. **COVID-19**: [GitHub](https://github.com/ieee8023/covid-chestxray-dataset)
5. **FMOW**: [WILDS](https://github.com/p-lambda/wilds/)

Place datasets in the parent directory (`../dataset_name/`).

## 🔧 Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce `batch_size` in notebooks
2. **Dataset not found**: Ensure datasets are in correct parent directory
3. **Model download fails**: Check internet connection (models are 1-2GB)

### Memory Optimization

```python
batch_size = 128  # Reduce from 256
torch.cuda.empty_cache()  # Clear GPU memory
```

## 🤝 Contributing

Contributions are welcome! Please feel free to:
- Report bugs or issues
- Suggest improvements
- Add new experiments or datasets
- Improve documentation

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Original TIE authors: Shenyu Lu, Junyi Chai, Xiaoqian Wang
- [OpenCLIP](https://github.com/mlfoundations/open_clip) team
- [WILDS](https://github.com/p-lambda/wilds/) dataset contributors
- [DISC](https://github.com/Wuyxin/DISC) for inspiration

## 📞 Support

If you encounter issues:
1. Run `python test_setup.py` to verify your environment
2. Check the [REPRODUCTION_GUIDE.md](REPRODUCTION_GUIDE.md) for detailed instructions
3. Review the [troubleshooting section](#-troubleshooting)
4. Open an issue on GitHub

## 📚 Citation

If you use this reproduction code, please cite the original paper:

```bibtex
@inproceedings{
lu2025mitigating,
title={Mitigating Spurious Correlations in Zero-Shot Multimodal Models},
author={Shenyu Lu and Junyi Chai and Xiaoqian Wang},
booktitle={The Thirteenth International Conference on Learning Representations},
year={2025},
url={https://openreview.net/forum?id=UsRKFYR4lM}
}
```

---

**Happy experimenting!** 🚀

For questions or support, please open an issue or contact the maintainers.



