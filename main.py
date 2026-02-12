import pandas as pd
import numpy as np
import warnings
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn import svm
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import (f1_score, accuracy_score, roc_auc_score,
                             recall_score, confusion_matrix)

warnings.filterwarnings('ignore')

# 1. DATA LOADING
df = pd.read_csv('dataset.csv', sep=";")

all_features = df.columns[0:10].tolist()
target_col = df.columns[10]

base_models = {
    'LR': LogisticRegression(max_iter=1000, random_state=42),
    'NB': GaussianNB(),
    'DT': DecisionTreeClassifier(random_state=42),
    'SVM_Lin': svm.SVC(kernel='linear', probability=True, random_state=42),
    'SVM_Poly': svm.SVC(kernel='poly', degree=3, probability=True, random_state=42)
}


def get_optimized_mlp(X, y):
    configs = [
        {'hidden': (5,), 'solver': 'lbfgs'},
        {'hidden': (10,), 'solver': 'lbfgs'},
        {'hidden': (5, 5), 'solver': 'adam'},
        {'hidden': (10, 5), 'solver': 'adam'}
    ]
    best_f1 = -1
    best_mlp = None
    loo = LeaveOneOut()

    for config in configs:
        mlp = MLPClassifier(hidden_layer_sizes=config['hidden'],
                            solver=config['solver'],
                            max_iter=2000,
                            random_state=42)
        y_true, y_pred = [], []
        for train_idx, test_idx in loo.split(X):
            mlp.fit(X.iloc[train_idx], y.iloc[train_idx])
            y_true.append(y.iloc[test_idx].values[0])
            y_pred.append(mlp.predict(X.iloc[test_idx])[0])

        score = f1_score(y_true, y_pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_mlp = mlp
    return best_mlp


def evaluate_all_models(features):
    X, y = df[features], df[target_col]
    loo = LeaveOneOut()
    n_samples = len(y)

    optimized_mlp = get_optimized_mlp(X, y)
    current_models = base_models.copy()
    current_models['MLP_Opt'] = optimized_mlp

    results = {}
    for name, model in current_models.items():
        y_true, y_pred, y_probs = [], [], []
        for train_idx, test_idx in loo.split(X):
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            y_true.append(y.iloc[test_idx].values[0])
            y_pred.append(model.predict(X.iloc[test_idx])[0])
            y_probs.append(model.predict_proba(X.iloc[test_idx])[:, 1][0])

        f1 = f1_score(y_true, y_pred, zero_division=0)
        acc = accuracy_score(y_true, y_pred)
        auc = roc_auc_score(y_true, y_probs)
        sens = recall_score(y_true, y_pred, zero_division=0)

        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0

        se_f1 = np.sqrt((f1 * (1 - f1)) / n_samples)
        ci = f"[{round((f1 - 1.96 * se_f1) * 100, 1)}-{round((f1 + 1.96 * se_f1) * 100, 1)}]"

        model_data = {
            'F1_Score': round(f1 * 100, 2),
            'CI_95_F1': ci,
            'Accuracy': round(acc * 100, 2),
            'AUC': round(auc, 3),
            'Sensitivity': round(sens, 3),
            'Specificity': round(spec, 3),
            'ConfMatrix': f"TN:{tn},FP:{fp},FN:{fn},TP:{tp}"
        }
        if name == 'MLP_Opt':
            model_data['Best_Params'] = f"Layers:{model.hidden_layer_sizes}_Solver:{model.solver}"
        else:
            model_data['Best_Params'] = "Default"
        results[name] = model_data
    return results


# 2. EXECUTION: MEAN F1 IMPACT ELIMINATION
output_file = 'F1_Elimination.xlsx'
writer = pd.ExcelWriter(output_file, engine='openpyxl')

current_features = [f for f in all_features]
summary_report = []
step_counter = 1

while len(current_features) > 5:
    print(f"Step {step_counter}: Analyzing {len(current_features)} features...")
    baseline_metrics = evaluate_all_models(current_features)
    step_details = []

    # Baseline satırı hazırlama
    baseline_row = {'Scenario': 'BASELINE', 'Mean_F1_Impact': 0}
    for m_name, m_metrics in baseline_metrics.items():
        for k, v in m_metrics.items():
            baseline_row[f"{m_name}_{k}"] = v
    step_details.append(baseline_row)

    candidates_info = []
    for feat in current_features:
        subset = [f for f in current_features if f != feat]
        new_scores = evaluate_all_models(subset)

        f1_changes = []
        for m in baseline_metrics:
            diff = new_scores[m]['F1_Score'] - baseline_metrics[m]['F1_Score']
            f1_changes.append(diff)

        mean_impact = np.mean(f1_changes)

        row = {'Scenario': f"Removed: {feat}", 'Mean_F1_Impact': round(mean_impact, 4)}
        for m, metrics in new_scores.items():
            for k, v in metrics.items():
                row[f"{m}_{k}"] = v
        step_details.append(row)

        candidates_info.append({
            'name': feat,
            'mean_impact': mean_impact
        })

    pd.DataFrame(step_details).to_excel(writer, sheet_name=f'Step_{step_counter}', index=False)

    winner = sorted(candidates_info, key=lambda x: x['mean_impact'], reverse=True)[0]

    summary_report.append({
        'Step': step_counter,
        'Eliminated_Feature': winner['name'],
        'Mean_F1_Improvement': round(winner['mean_impact'], 4),
        'Remaining_Features_Count': len(current_features) - 1
    })

    if winner['name'] in current_features:
        current_features.remove(winner['name'])

    step_counter += 1

# 3. ÖZET SAYFASI
pd.DataFrame(summary_report).to_excel(writer, sheet_name='Summary', index=False)
writer.close()

print(f"\nComplete")
print(f"Final Features: {current_features}")