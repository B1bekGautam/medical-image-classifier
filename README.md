# Medical Image Classification System

A complete deep learning pipeline for chest X-ray classification (Normal vs Pneumonia),
built with PyTorch from scratch as a learning project covering the full ML engineering workflow.

## Results

| Model | Accuracy | ROC-AUC | NORMAL Recall | PNEUMONIA Recall |
|---|---|---|---|---|
| Custom CNN (scratch) | 79.01% | 0.9308 | 0.46 | 0.99 |
| ResNet18 (frozen) | 88.94% | 0.9522 | 0.76 | 0.97 |
| ResNet18 (finetuned) | 88.62% | 0.9683 | 0.71 | 0.99 |

Best model: ResNet18 finetuned — AUC 0.9683, PNEUMONIA recall 0.99

## Dataset

Chest X-Ray Images (Pneumonia) from Kaggle:
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Classes: NORMAL (1,341 train) vs PNEUMONIA (3,875 train)
Note: Severe class imbalance handled via class weights in loss function.
Original validation set (16 images) replaced with 20% stratified split from training data.

## Project Structure
