import joblib
import os
import gzip
import numpy as np
from itertools import product
from Bio import SeqIO
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc


#-----------------------------------File 1-----------------------------------------------------
# 1. Path Configuration

HEALTHY_DIR = r"D:\d.download\healthy_group"
INFECTED_DIR = r"D:\d.download\infected_group"


# 2. Read fastq sequences (with exception handling)

def read_fastq_sequences(fastq_path):
    sequences = []
    try:
        if fastq_path.endswith(".gz"):
            open_func = gzip.open
        else:
            open_func = open
        with open_func(fastq_path, "rt") as handle:
            for record in SeqIO.parse(handle, "fastq"):
                sequences.append(str(record.seq))
    except EOFError:
        print(f"Warning: File {fastq_path} is corrupted or incomplete, skipped")
    except Exception as e:
        print(f"Error reading file {fastq_path}: {e}, skipped")
    return sequences


# 3. Feature engineering, extract main features

def extract_features(sequences, k=3):
    bases = ["A", "T", "C", "G"]
    kmers = ["".join(p) for p in product(bases, repeat=k)]
    feature_matrix = []
    for seq in sequences:
        seq_len = len(seq)
        if seq_len == 0:
            feature_matrix.append([0] * (len(kmers) + 5))
            continue
        
        # Basic features (base composition)
        gc = (seq.count("G") + seq.count("C")) / seq_len
        a = seq.count("A") / seq_len
        t = seq.count("T") / seq_len
        c = seq.count("C") / seq_len
        g = seq.count("G") / seq_len
        
        # k-mer frequency
        kmer_counts = {kmer: 0 for kmer in kmers}
        valid_len = seq_len - k + 1
        if valid_len <= 0:
            kmer_freq = [0] * len(kmers)
        else:
            for i in range(valid_len):
                kmer = seq[i:i+k]
                if kmer in kmer_counts:
                    kmer_counts[kmer] += 1
            kmer_freq = [kmer_counts[k] / valid_len for k in kmers]
        
        features = [gc, a, t, c, g] + kmer_freq
        feature_matrix.append(features)
    return np.array(feature_matrix)


# 4. Batch load data (skip failed files)

def load_data_from_folder(folder_path, label, sample_limit=1000):
    all_features = []
    all_labels = []
    for fname in os.listdir(folder_path):
        if not (fname.endswith(".fastq") or fname.endswith(".fastq.gz")):
            continue
        if "_2.fastq" in fname:
            continue
        fpath = os.path.join(folder_path, fname)
        print(f"Processing: {fname}")
        seqs = read_fastq_sequences(fpath)
        if not seqs:
            print(f"File {fname} failed to read, skipped")
            continue
        seqs = seqs[:sample_limit]
        feats = extract_features(seqs)
        all_features.append(feats)
        all_labels.extend([label] * len(feats))
    return np.vstack(all_features), np.array(all_labels)


# 5. Load all data

print("=== Loading healthy group data ===")
X0, y0 = load_data_from_folder(HEALTHY_DIR, label=0, sample_limit=1000)

print("\n=== Loading infected group data ===")
X1, y1 = load_data_from_folder(INFECTED_DIR, label=1, sample_limit=1000)

X = np.vstack([X0, X1])
y = np.hstack([y0, y1])

print(f"\nTotal samples: {len(y)}")
print(f"Feature dimension: {X.shape[1]}")
print(f"Class distribution: Healthy={sum(y==0)}, Infected={sum(y==1)}")


# 6. Preprocessing: Standardization + Train-test split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# Save training and test sets
np.save("./model/x_test.npy", X_test)
np.save("./model/y_test.npy", y_test)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# Save scaler
joblib.dump(scaler, "./model/scaler.pkl")


# 7. Train and evaluate models

def evaluate_model(model, X_train, X_test, y_train, y_test, name):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    print(f"\n===== {name} Evaluation Results =====")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
    print(f"AUC: {roc_auc_score(y_test, y_proba):.4f}")
    print(classification_report(y_test, y_pred))

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
evaluate_model(lr, X_train_scaled, X_test_scaled, y_train, y_test, "Logistic Regression")
# Save model
joblib.dump(lr, "./model/logistic_model.pkl")

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
evaluate_model(rf, X_train, X_test, y_train, y_test, "Random Forest")
# Save model
joblib.dump(rf, "./model/rf_model.pkl")


#------------------------------------File 2----------------------------------------------
# 1. Load the saved models
rf = joblib.load("./model/rf_model.pkl")
lr = joblib.load("./model/logistic_model.pkl")
scaler = joblib.load("./model/scaler.pkl")

# 2. Load the previously saved test set
X_test = np.load("./model/X_test.npy")
y_test = np.load("./model/y_test.npy")
X_test_scaled = scaler.transform(X_test)

# 3. Plot the ROC curve
plt.figure(figsize=(8, 6))

# ROC for Random Forest
y_pred_proba_rf = rf.predict_proba(X_test)[:, 1]
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_pred_proba_rf)
auc_rf = auc(fpr_rf, tpr_rf)
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest AUC = {auc_rf:.4f}", linewidth=2)

# ROC for Logistic Regression
y_pred_proba_lr = lr.predict_proba(X_test_scaled)[:, 1]
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_pred_proba_lr)
auc_lr = auc(fpr_lr, tpr_lr)
plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression AUC = {auc_lr:.4f}", linewidth=2)

# Baseline
plt.plot([0, 1], [0, 1], "k--", label="Random Guess")

plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.title("ROC Curve of Microbial Infection Prediction Model")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)

# Evaluation
y_pred1 = lr.predict(X_test_scaled)
y_proba1 = lr.predict_proba(X_test_scaled)[:, 1]
print(f"\n===== Logistic Regression Evaluation Results =====")
print(f"Accuracy: {accuracy_score(y_test, y_pred1):.4f}")
print(f"F1 Score: {f1_score(y_test, y_pred1):.4f}")
print(f"AUC: {roc_auc_score(y_test, y_proba1):.4f}")
print(classification_report(y_test, y_pred1))

y_pred2 = rf.predict(X_test)
y_proba2 = rf.predict_proba(X_test)[:, 1]
print(f"\n===== Random Forest Evaluation Results =====")
print(f"Accuracy: {accuracy_score(y_test, y_pred2):.4f}")
print(f"F1 Score: {f1_score(y_test, y_pred2):.4f}")
print(f"AUC: {roc_auc_score(y_test, y_proba2):.4f}")
print(classification_report(y_test, y_pred2))

plt.show()

#--------------------------------------File 3------------------------------------------------------
# 8. Predict new data (single-cell gene expression matrix, n × d)

import joblib
import numpy as np
def predict_cells_expression(X_new, model, scaler=None):
    """
    Predict infection status for each cell in a single-cell gene expression matrix
    
    Parameters:
    X_new: numpy array, shape = (n_cells, n_features)
           Single-cell gene expression matrix
    model: Trained model (Random Forest / Logistic Regression)
    scaler: StandardScaler (required for Logistic Regression, optional for Random Forest)
    
    Returns:
    predictions: numpy array, shape = (n_cells,)
                Predicted class for each cell (0=Healthy, 1=Infected)
    probabilities: numpy array, shape = (n_cells,)
                   Infection probability for each cell
    """
    
    # Standardization (required for Logistic Regression, optional for Random Forest)
    if scaler is not None:
        X_processed = scaler.transform(X_new)
    else:
        X_processed = X_new

    # Predict classes
    predictions = model.predict(X_processed)

    # Predict probabilities (if supported by model)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_processed)[:, 1]
    else:
        probabilities = None

    return predictions, probabilities


# ==========================
# Example: Predict new cells
# ==========================

# 1. Load the saved models
rf = joblib.load("./model/rf_model.pkl")
lr = joblib.load("./model/logistic_model.pkl")
scaler = joblib.load("./model/scaler.pkl")

# 2. Load the previously saved test set
X_test = np.load("./model/X_test.npy")
y_test = np.load("./model/y_test.npy")
X_test_scaled = scaler.transform(X_test)

# Create example data (10 cells, 69 gene expression features)
n_cells = 10
n_features = 69  # Should match the feature dimension during training (69)

X_new_cells = np.random.rand(n_cells, n_features)

print("\n===== Single-Cell Infection Status Prediction =====")
print(f"Input matrix shape: {X_new_cells.shape} (cells × features)")

# Random Forest prediction (no standardization needed)
rf_preds, rf_probs = predict_cells_expression(X_new_cells, rf)

# Logistic Regression prediction (requires scaler)
lr_preds, lr_probs = predict_cells_expression(X_new_cells, lr, scaler)

# Output results
for i in range(n_cells):
    rf_status = "Infected" if rf_preds[i] == 1 else "Healthy"
    lr_status = "Infected" if lr_preds[i] == 1 else "Healthy"

    print(
        f"Cell {i+1:2d} | "
        f"Random Forest: {rf_status} (Infection Probability={rf_probs[i]:.4f}) | "
        f"Logistic Regression: {lr_status} (Infection Probability={lr_probs[i]:.4f})"
    )

# Summary statistics
print("\n===== Prediction Summary =====")
print(f"Random Forest predicted infections: {np.sum(rf_preds)} / {n_cells}")
print(f"Logistic Regression predicted infections: {np.sum(lr_preds)} / {n_cells}")