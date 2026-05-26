# MAE-fViT: Fine-tuned Masked Autoencoder Vision Transformer for Potato Leaf Disease Classification

This repository contains the implementation of **MAE-fViT**, a self-supervised learning-based Vision Transformer framework for potato leaf disease classification.

The method first uses a **Masked Autoencoder Vision Transformer (MAE-ViT)** to learn robust visual representations from unlabeled potato leaf images. During pretraining, 75% of image patches are randomly masked, and the model learns to reconstruct the missing content. The pretrained encoder is then fine-tuned for potato leaf disease classification using a Vision Transformer-based classifier.

## Paper Information

**Title:** MAE-fViT: Fine-tuned Masked Autoencoder Vision Transformer for Potato Leaf Disease Classification  
**Authors:** MD Ilias Bappi, David J Richter, Kyungbaek Kim  
**Conference:** The 13th International Conference on Smart Media and Applications  
**Pages:** 56–60  
**Publication Date:** 2024-12-18  

## Overview

Potato crops are vulnerable to several diseases that reduce yield and quality. Labeled agricultural image datasets are often limited, which makes supervised deep learning challenging. To address this issue, this work combines self-supervised representation learning with Vision Transformer fine-tuning.

The proposed MAE-fViT framework includes:

1. **Self-supervised MAE pretraining**
   - Randomly masks 75% of image patches.
   - Learns strong feature representations from unlabeled data.
   - Reconstructs missing image regions using a lightweight decoder.

2. **Fine-tuning with Vision Transformer**
   - Uses the pretrained encoder.
   - Adds a classification head for potato leaf disease recognition.
   - Classifies four potato leaf conditions:
     - Early blight
     - Late blight
     - Healthy
     - Pest-eaten leaves

3. **Evaluation**
   - The model achieved **97.61% accuracy**.
   - It outperformed several state-of-the-art baseline models.

## Citation
If you use our work, then don't forget ot cite it:
```text
@inproceedings{bappi2024mae,
  title={MAE-fViT: Fine-tuned Masked Autoencoder Vision Trans for Potato Leaf Disease Classification},
  author={Bappi, MD Ilias and Richter, David J and Kim, Kyungbaek},
  booktitle={The 13th International Conference on Smart Media and Applications},
  year={2024}
}
