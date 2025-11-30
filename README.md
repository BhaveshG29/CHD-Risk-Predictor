# Heart Disease Prediction using Mini-Batch Gradient Descent

A machine learning implementation of **Logistic Regression** from scratch to predict the 10-year risk of Coronary Heart Disease (TenYearCHD) using Mini-Batch Gradient Descent optimization and L2 regularization.

## 📊 Dataset

- **Source:** [Framingham Heart Study Dataset on Kaggle](https://www.kaggle.com/datasets/aasheesh200/framingham-heart-study-dataset)
- **Target Variable:** `TenYearCHD` (Binary: 0 = No CHD risk, 1 = CHD risk)
- **Features:** Age, Sex, Education, CigsPerDay, TotChol, SysBP, DBP, BMI, HeartRate, Glucose, and other clinical indicators
- **Preprocessing:** Z-score normalization applied to all features for consistent scaling
- **Data Split:** Training and testing split with hold-out validation set

## 🛠️ Implementation Details

### Algorithm Specifications

| Parameter | Value |
|-----------|-------|
| **Algorithm** | Logistic Regression with Sigmoid Activation |
| **Optimization** | Mini-Batch Gradient Descent |
| **Batch Size** | 400 samples |
| **Learning Rate (α)** | 0.01 |
| **Regularization** | L2 (Ridge) with λ = 0.01 |
| **Iterations** | 3,601 |
| **Languages & Libraries** | Python with NumPy, Pandas, Matplotlib |

### Core Components

1. **Data Preprocessing:** Z-score normalization for feature scaling with variance-based normalization
2. **Model Architecture:** Sigmoid hypothesis function with regularized cross-entropy loss
3. **Gradient Computation:** Batch-wise gradient calculation for efficient updates
4. **Convergence:** Smooth cost decay from 0.693 to 0.389 over 3,601 iterations

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.6+ installed along with the required libraries:

```bash
pip install numpy pandas matplotlib
```

### Installation

1. Clone or download this repository
2. Place the cleaned dataset file `Cleased_Data.csv` in the `data/` directory:
   ```
   project_root/
   ├── data/
   │   └── Cleased_Data.csv
   ├── main.py
   └── README.md
   ```

### Running the Code

Execute the main script to train the model:

```bash
python main.py
```

The script will:
- Load and preprocess the dataset
- Apply Z-score normalization
- Train the Logistic Regression model using mini-batch gradient descent
- Display training progress at regular intervals (every 400 iterations)
- Output final performance metrics

## 📈 Results & Performance

The model achieves excellent balance between accuracy and computational efficiency:

| Metric | Performance |
|--------|-------------|
| **Training Accuracy** | 85.15% |
| **Testing Accuracy** | 84.45% |
| **F1 Score** | 0.860 |
| **Training Time** | ~4.726 seconds |
| **Initial Cost** | 0.69315 |
| **Final Cost** | 0.38877 |

### Key Observations

- **Convergence:** Significant cost reduction within 400-800 iterations
- **Generalization:** Minimal gap between training (85.15%) and testing (84.45%) accuracy indicates good model generalization
- **Computational Efficiency:** Mini-batch processing achieved results in ~4.7 seconds without GPU acceleration
- **F1 Score:** High F1 score (0.860) demonstrates balanced precision and recall, critical for medical applications
- **Regularization Effectiveness:** L2 regularization with λ=0.01 prevented overfitting while maintaining predictive power

## 📝 Mathematical Formulation

### Hypothesis Function (Sigmoid)
```
h_θ(x) = 1 / (1 + e^(-z))   where z = x·θ
```

### Cost Function (Regularized Log-Loss)
```
J(θ) = -(1/m) Σ[y·log(h) + (1-y)·log(1-h)] + (λ/2m) Σθ²
```

### Gradient Update Rule
```
θ := θ - α · ∇J(θ)
where ∇J(θ) = (1/m_b) Σ(h(x) - y)x + (λ/m_b)θ
```

## 🔍 Code Structure

The `main.py` implementation includes:

1. **Data Loading & Preprocessing:** Handles missing values and feature normalization
2. **Sigmoid Function:** Implements the hypothesis function for probability prediction
3. **Cost Function:** Computes regularized cross-entropy loss
4. **Mini-Batch Gradient Descent:** Main optimization loop with batch-wise parameter updates
5. **Evaluation Metrics:** Calculates accuracy, F1 score, and loss trajectory
6. **Visualization:** Optional plotting of cost function convergence

## 💡 Mini-Batch Gradient Descent Advantages

Compared to alternatives:

| Method | Speed | Accuracy | Memory | Convergence |
|--------|-------|----------|--------|-------------|
| **Batch GD** | Slow | High | High | Smooth |
| **Stochastic GD** | Fast | Variable | Low | Noisy |
| **Mini-Batch GD** | Fast | High | Medium | Balanced |

Our implementation leverages mini-batch processing to achieve optimal balance between computational efficiency and model performance.

## 🎯 Use Cases

This model is suitable for:
- Early screening and risk stratification for coronary heart disease
- Identifying high-risk individuals for preventive interventions
- Healthcare decision support systems
- Population health management and epidemiological studies
- Benchmarking logistic regression implementations in healthcare ML

## 📚 References

1. Kaggle Framingham Heart Study Dataset: https://www.kaggle.com/datasets/aasheesh200/framingham-heart-study-dataset
2. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2nd ed.). Springer.
3. Ruder, S. (2016). An overview of gradient descent optimization algorithms. *arXiv preprint arXiv:1609.04747*.
4. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.

## ⚠️ Important Notes

- **Medical Disclaimer:** This model is for research and educational purposes. It should not be used for actual medical diagnosis without validation by medical professionals.
- **Data Privacy:** The Framingham Heart Study data used is publicly available on Kaggle and has been anonymized.
- **Feature Engineering:** The current implementation uses raw features; advanced preprocessing or feature engineering may improve performance.
- **Hyperparameter Tuning:** The parameters (learning rate, batch size, λ) were chosen as baseline values; further tuning may yield improved results.

## 🔧 Troubleshooting

**Issue:** Dataset not found  
**Solution:** Ensure `Cleased_Data.csv` is in the `data/` directory

**Issue:** Slow training on CPU  
**Solution:** This is normal for CPU-based training; the ~4.7 seconds is expected for the given dataset size

**Issue:** Poor convergence  
**Solution:** Check that your dataset is properly normalized; verify learning rate is appropriate (0.01 is a good starting point)

## 📧 Contact & Support

For questions or improvements, feel free to open an issue or contribute to the repository.

---

**Last Updated:** November 2025  
**Dataset Source:** Framingham Heart Study (Kaggle)  
**Implementation:** Python with NumPy, Pandas, Matplotlib