import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score


def per_class_metrics(cm):
    n = cm.shape[0]
    total = cm.sum()
    results = []
    for i in range(n):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * precision * sensitivity / (precision + sensitivity)
              if (precision + sensitivity) > 0 else 0.0)
        results.append({
            "sensitivity": sensitivity,
            "specificity": specificity,
            "f1": f1,
        })
    return results


def evaluate(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    return {
        "global_accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": cm,
        "per_class": per_class_metrics(cm),
        "labels": labels,
    }


def print_report(target, results):
    print("\n[{}] Acuracia global: {:.4f}".format(target, results["global_accuracy"]))
    print("[{}] F1-score (macro): {:.4f}".format(target, results["f1_macro"]))
    print("[{}] F1-score (ponderado): {:.4f}".format(target, results["f1_weighted"]))
    print("[{}] Metricas por classe:".format(target))
    header = "{:<22} {:>12} {:>13} {:>10}".format("classe", "sensibilidade", "especificidade", "f1")
    print(header)
    for label, m in zip(results["labels"], results["per_class"]):
        print("{:<22} {:>12.4f} {:>13.4f} {:>10.4f}".format(
            str(label)[:22], m["sensitivity"], m["specificity"], m["f1"]))
    print("[{}] Matriz de confusao (linhas=verdadeiro, colunas=previsto):".format(target))
    print(results["confusion_matrix"])
