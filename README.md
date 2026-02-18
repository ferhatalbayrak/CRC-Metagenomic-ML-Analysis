# Machine Learning Integration of Tissue-Specific Metagenomic Signatures for Colorectal Cancer Diagnosis
This repository contains the complete dataset, analysis scripts, and detailed performance metrics for the study on enhancing Colorectal Cancer (CRC) diagnosis using metagenomic data and machine learning.

# Project Overview
This study introduces a Consensus-Based Feature Elimination strategy to identify the most robust microbial biomarkers for CRC. By iteratively optimizing a feature set consisting of demographic and metagenomic data, we achieved high diagnostic precision with minimal features.

# Key Results

Maximum Accuracy: 87.88% achieved by the MLP model using gender and 5 microbial features.
Maximum F1-Score: 83.33% with the SVM-Linear model.
Clinical Viability: High performance (84.85% Accuracy, 81.48% F1-score) even with 6 microbial features and no demographic input.
Critical Biomarkers: Enterococcus and Firmicutes were identified as the most impactful predictors for classification.

# Repository Content
/Dataset: Normalized metagenomic abundance data (anonymized).

/Scripts: Python scripts used for LOOCV, Grid Search, and Feature Elimination.

/Supplementary Materials: Detailed Full performance metrics including AUC, Confidence Intervals (95% for F1-Score), Sensitivity, Specificity, Confusion Matrices and Parameters for MLP for all steps (Step 1 to Step 5).

# Methodology
The analysis follows an iterative process where features like Faecalibacterium, Age, and Enterobacteriaceae were excluded to reduce noise and prevent overfitting, leading to a refined set of 5-6 core biomarkers.

Citation
If you use the data or code from this repository, please cite our paper:

Delik, A., et al. (2026). Machine Learning Integration of Tissue-Specific Metagenomic Signatures for Colorectal Cancer Diagnosis.
