# APG-MOS: Auditory Perception Guided-MOS Predictor for Synthetic Speech

Official PyTorch Implementation of "APG-MOS: Auditory Perception Guided-MOS Predictor for Synthetic Speech". This work has been accepted by ACM Multimedia 2025.


## ✨ Highlights
---
![APG-MOS Overview](images/overview.png)
- **Auditory Perception Modeling**: We simulate the mechanoelectric transduction functions of the cochlea system and introduce biologically aligned auditory representations into deep learning frameworks.
- **Semantic Distortion Modeling**: We utilize RVQ to formalize a latent space for semantic distortion by capturing residual deviations in SSL representations.
- **Multimodal Fusion**: We develop a progressive residual cross-attention module for enabling auditory representation to guide semantic representation weighting.


## 📋 Prerequisites
---
- Python >= 3.9 Pytorch >= 2.5.1
- Requirements: brian2hears, speechbrain, torchaudio
- Platforms: Ubuntu 22.04, cuda 12.4
- Our method can run on the CPU, but we recommend you run it on the GPU
- Our model checkpoint is available at <https://drive.google.com/drive/folders/1zTLz_DYsnc3rK7KNzekdjetRoH-zeV-X?usp=sharing>

## 🎬 Quick Start
---
1. Download the model checkpoint file `checkpoint.pkl` to the `checkpoints` directory.
2. Place your speech audio files in the .wav format with a sampling rate of 16kHz into the `input` folder.
3. Run the following commands under the project directory: ```python ./run.py```
4. See your MOS prediction results of the files in `output/result.txt`.

## 🤝 Acknowledgments
---
- [ECAPA-TDNN](https://arxiv.org/abs/2005.07143)
- [Brian2hears](https://brian2hears.readthedocs.io/en/stable/introduction.html)
- [Wav2vec 2.0](https://proceedings.neurips.cc/paper/2020/hash/92d1e1eb1cd6f9fba3227870bb6d7f07-Abstract.html)
- [HuBERT](https://ieeexplore.ieee.org/abstract/document/9585401/)
- [s3prl](https://github.com/s3prl/s3prl)
- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)
- [MOS-Bench](https://github.com/unilight/sheet)

## 📖 Citation
---
```
@inproceedings{10.1145/3746027.3755371,
author = {Lian, Zhicheng and Wang, Lizhi and Huang, Hua},
title = {APG-MOS: Auditory Perception Guided-MOS Predictor for Synthetic Speech},
year = {2025},
url = {https://doi.org/10.1145/3746027.3755371},
booktitle = {Proceedings of the 33rd ACM International Conference on Multimedia},
pages = {450–459},
numpages = {10},
}
```
