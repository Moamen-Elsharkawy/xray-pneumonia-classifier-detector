from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

def evaluate_classification(y_true, y_pred):

    acc = accuracy_score(y_true, y_pred)

    f1 = f1_score(y_true, y_pred)

    auc = roc_auc_score(y_true, y_pred)

    print("Accuracy:", acc)
    print("F1:", f1)
    print("AUC:", auc)