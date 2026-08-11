# utils.py
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (f1_score, confusion_matrix, ConfusionMatrixDisplay, accuracy_score, roc_auc_score)

def choose_threshold(y_val_prob: np.ndarray, y_val: np.ndarray) -> float:
    """
    Choose threshold maximizing F1 (or extendable to other metrics).
    """
    thresholds = np.linspace(0., 1., 101)
    best = {'th': 0.5, 'score': -1.}
    for t in thresholds:
        pred = (y_val_prob > t).astype(int)
        score = f1_score(y_val, pred, zero_division=0)
        if score > best['score']:
            best.update({'th': t, 'score': score})
    return best['th']

def monthly_confusion_plot(indexed_true: pd.Series, indexed_pred: pd.Series, title: str = ""):
    """
    Compute monthly TP/FP/TN/FN counts and plot grouped bars.
    indexed_true and indexed_pred must be pd.Series with DateTimeIndex.
    """
    df = pd.DataFrame({"y_true": indexed_true, "y_pred": indexed_pred})
    df.index = pd.to_datetime(df.index)
    df["TP"] = ((df["y_true"] == 1) & (df["y_pred"] == 1)).astype(int)
    df["FP"] = ((df["y_true"] == 0) & (df["y_pred"] == 1)).astype(int)
    df["TN"] = ((df["y_true"] == 0) & (df["y_pred"] == 0)).astype(int)
    df["FN"] = ((df["y_true"] == 1) & (df["y_pred"] == 0)).astype(int)

    monthly = df.resample("ME").sum()[["TP", "FP", "TN", "FN"]]
    monthly = monthly[monthly.sum(axis=1) > 0]

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(monthly))
    width = 0.18
    ax.bar(x - 1.5*width, monthly["TP"], width, label="TP")
    ax.bar(x - 0.5*width, monthly["FP"], width, label="FP")
    ax.bar(x + 0.5*width, monthly["TN"], width, label="TN")
    ax.bar(x + 1.5*width, monthly["FN"], width, label="FN")
    xticks = [d.strftime("%Y-%m") for d in monthly.index]
    ax.set_xticks(x)
    ax.set_xticklabels(xticks, rotation=45, ha="right")
    ax.set_xlabel("Month")
    ax.set_ylabel("Count")
    ax.set_title("Monthly counts of TP / FP / TN / FN\n" + title)
    ax.legend()
    fig.tight_layout()
    plt.show()

def print_classification_report(y_true, y_pred):
    from sklearn.metrics import classification_report
    print(classification_report(y_true, y_pred, zero_division=0))

def plot_confusion_matrix(y_true, y_pred, labels=None, ax=None, title: str = ""):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    f1 = f1_score(y_true, y_pred, zero_division=0.)
    accuracy = accuracy_score(y_true, y_pred)
    #roc_auc = roc_auc_score(y_true,y_pred)
    title+=f'\n F1: {f1:.3f}, Acc: {accuracy:.3f}'
    return disp.plot(ax=ax), title

def time_series_rfe(X, y, step=1, min_features=5, n_splits=4, multiclass=True):
    """
    Performs Recursive Feature Elimination with Time Series Cross-Validation and a random forest model.
    
    Parameters:
    - X: pd.DataFrame of features
    - y: pd.Series of target
    - step: Number of features to remove at each iteration
    - min_features: Stop when this many features remain
    - n_splits: Number of TimeSeriesSplit folds
    """
    
    # 1. Setup
    # Create a copy of the feature list to whittle down
    current_features = list(X.columns)
    results = []
    
    # Check inputs
    if not isinstance(X, pd.DataFrame):
        raise ValueError("X must be a pandas DataFrame to track feature names.")
        
    print(f"Starting RFE with {len(current_features)} features...")
    print(f"Method: Random Forest | Metric: AUC | Folds: {n_splits} (TimeSeries)")
    print("-" * 60)

    # 2. RFE Loop
    while len(current_features) > min_features:
        
        # A. Cross-Validation Loop for the Current Feature Set
        tscv = TimeSeriesSplit(n_splits=n_splits)
        fold_aucs = []
        folds_ll = []
        feature_importances_accum = np.zeros(len(current_features))
        
        # We process the reduced dataframe
        X_curr = X[current_features]
        
        for train_idx, val_idx in tscv.split(X_curr, y):
            X_train, X_val = X_curr.iloc[train_idx], X_curr.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # --- MODEL TRAINING ---
            # Using a fast RF configuration. 
            # Note: We don't need deep trees to find feature importance.
            clf = RandomForestClassifier(
                n_estimators=100,
                max_depth=7,       # Restrict depth to prevent overfitting noise
                n_jobs=-1,
                random_state=2025,
                class_weight='balanced'
            )
            
            clf.fit(X_train, y_train)
            
            # --- EVALUATION ---
            try:
                probs = clf.predict_proba(X_val)
                if multiclass:
                    auc = roc_auc_score(y_val, probs, multi_class='ovr', average='macro')
                    
                else:
                    auc = roc_auc_score(y_val, probs[:, 1])
                ll = log_loss(y_val, probs)
                fold_aucs.append(auc)
                folds_ll.append(ll)
            except ValueError:
                # Handle edge case if a fold has only 1 class
                pass

            # Accumulate Feature Importance (Gini Importance)
            feature_importances_accum += clf.feature_importances_

        # B. Aggregate Results
        mean_auc = np.mean(fold_aucs)
        mean_ll = np.mean(folds_ll)
        avg_importances = feature_importances_accum / n_splits
        
        # Store history
        results.append({
            'n_features': len(current_features),
            'auc': mean_auc,
            'log_loss': mean_ll,
            'features': list(current_features) # Copy list
        })
        
        print(f"Features: {len(current_features):<3} | Mean macro AUC: {mean_auc:.4f} | log_loss {mean_ll:.3f}")

        # C. Eliminate Weakest Features
        # Create a DataFrame to sort features by importance
        imp_df = pd.DataFrame({
            'feature': current_features,
            'importance': avg_importances
        })
        
        # Sort ascending (weakest first)
        imp_df = imp_df.sort_values(by='importance', ascending=True)
        
        # Determine how many to drop (don't drop below min_features)
        n_to_drop = min(step, len(current_features) - min_features)
        
        # Identify dropped features
        dropped_features = imp_df.head(n_to_drop)['feature'].tolist()
        
        # Update current_features list
        current_features = [f for f in current_features if f not in dropped_features]

    # 3. Final Result Formatting
    results_df = pd.DataFrame(results)
    best_iter = results_df.loc[results_df['auc'].idxmax()]
    
    print("-" * 60)
    print(f"RFE Complete.")
    print(f"Best AUC: {best_iter['auc']:.4f} with {best_iter['n_features']} features.")
    
    return results_df, best_iter['features']

def optimize_rf(x_train, y_train, x_val, y_val, n_splits=3, n_runs=50, multi_class=False):
    """
    Looks for optimal hyperparameters of a random forest, given a test and a validation set.
    The hyperparameter search is done via walk forward cross validation with `n_splits` splits on the concatenated 
    `x_train` and `x_val` by Optuna's Tree Parzen Estimator (TPE).

    The objective is to maximise roc auc and minimise log loss.
    """
    
    # Combine for splitting logic
    X_full = pd.concat([x_train, x_val], axis=0).reset_index(drop=True)
    y_full = pd.concat([y_train, y_val], axis=0).reset_index(drop=True)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 15, 200),
            "max_depth": trial.suggest_int("max_depth", 3, 9), # Keep depth low for small data!
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
            "max_features": trial.suggest_float("max_features", 0.1, 0.9), # Don't look at all features at once
            "class_weight": trial.suggest_categorical("class_weight", ["balanced", "balanced_subsample", None]),
            "random_state": 2025,
        }
        clf =  RandomForestClassifier(n_jobs=1, **params)

        tscv = TimeSeriesSplit(n_splits=n_splits)
        fold_scores = []
        fold_log_loss = []
        for train_idx, val_idx in tscv.split(X_full, y_full):
            X_t, X_v = X_full.iloc[train_idx], X_full.iloc[val_idx]
            y_t, y_v = y_full[train_idx], y_full[val_idx]

            clf.fit(X_t, y_t)
            
            # Predict
            if multi_class:
                probs = clf.predict_proba(X_v)
            else:
                probs = clf.predict_proba(X_v)[:, 1]
            
            score = roc_auc_score(y_v, probs, multi_class='ovr', average='macro')
            fold_scores.append(score)
            ll = log_loss(y_v, probs)
            fold_log_loss.append(ll)

        return np.mean(fold_scores), np.mean(fold_log_loss)

    study = optuna.create_study(directions=["maximize", "minimize"], sampler=optuna.samplers.TPESampler(seed=2025))
    study.optimize(objective, n_trials=n_runs)
    return study

def optimize_hp_hgb(x_train, y_train, x_val, y_val, categorical_features, n_splits=3, n_runs=100, multiclass=False):
    """
    Looks for optimal hyperparameters of a histogram gradient boosting method, given a test and a validation set.
    The hyperparameter search is done via walk forward cross validation with `n_splits` splits on the concatenated 
    `x_train` and `x_val` by Optuna's Tree Parzen Estimator (TPE).

    The objective is to maximise average precision.
    """
    def objective(trial, X, y, cat_indices, n_splits=3, random_state=2025):
        """Optuna objective: returns mean ROC AUC across TimeSeriesSplit folds."""
        # --- Hyperparameter search space ---
        params = {
            # integer hyperparameters
            "max_iter": trial.suggest_int("max_iter", 10, 300),    # number of boosting iterations
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 5, 128),
            "max_depth": trial.suggest_int("max_depth", 2, 7),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 101),
            "max_bins": trial.suggest_int("max_bins", 30, 255),

            # float hyperparameters
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2),
            "max_features": trial.suggest_float("max_features", 0.2, 1.0),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.0, 50.0),

            # class weight multiplier for positive class (keep negative at 1.0)
            #"pos_weight": trial.suggest_float("pos_weight", 1., 4.0, step=0.05),

            # fixed / not-tuned options (you can change these)
            "random_state": random_state,
            "early_stopping": False,
            "warm_start": False,
            "n_iter_no_change": 30,
        }

        # We'll assemble class_weight dict from pos_weight
        #class_weight = {0: 1.0, 1: float(params["pos_weight"])}

        tscv = TimeSeriesSplit(n_splits=n_splits)
        fold_aucs = []
        fold_aps = []
        fold_f1s = []
        fold_metrics = []
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X, y), 1):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            clf = HistGradientBoostingClassifier(
                max_iter=int(params["max_iter"]),
                learning_rate=float(params["learning_rate"]),
                max_leaf_nodes=int(params["max_leaf_nodes"]),
                max_depth=int(params["max_depth"]),
                min_samples_leaf=int(params["min_samples_leaf"]),
                max_features=float(params["max_features"]),
                l2_regularization=float(params["l2_regularization"]),
                class_weight='balanced',
                categorical_features=cat_indices,
                random_state=params["random_state"],
                early_stopping=params["early_stopping"],
                n_iter_no_change=int(params["n_iter_no_change"]),
                warm_start=params["warm_start"],
                max_bins=params['max_bins']
            )

            # Fit on train fold and predict probabilities on validation fold
            clf.fit(X_train, y_train)
            # get probability for positive class
            if multiclass:
                proba = clf.predict_proba(X_val)
            else:
                proba = clf.predict_proba(X_val)[:, 1]
            ap = average_precision_score(y_val, proba, average='macro')
            fold_aps.append(ap)
            auc = roc_auc_score(y_val, proba, multi_class='ovr', average='macro')
            fold_aucs.append(auc)
            preds = clf.predict(X_val)
            #cm = confusion_matrix(y_val, preds).tolist()
            f1 = f1_score(y_val, preds, zero_division=0., average='macro')
            fold_f1s.append(f1)
            fold_dict = {
            'fold': fold,
            'f1': f1,
            #'confusion_matrix': cm,
            'ap':ap,
            'auc': auc,
            }
            fold_metrics.append(fold_dict)

            intermediate = float(np.mean(fold_f1s))
            trial.report(intermediate, step=fold)

        # return mean ap across folds (Optuna will maximize this)
        mean_ap = float(np.mean(fold_aps))
        trial.set_user_attr("mean_roc_auc", float(np.mean(fold_aucs)))
        trial.set_user_attr("fold_metrics", fold_metrics)
        return mean_ap
    
    def run_optuna_study(X, y, cat_indices, n_trials=50, n_splits=3, random_state=2025):
        # create study
        sampler = optuna.samplers.TPESampler(seed=random_state)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        func = lambda trial: objective(trial, X, y, cat_indices, n_splits=n_splits, random_state=random_state)
        study.optimize(func, n_trials=n_trials, show_progress_bar=False)

        print("Best trial:")
        print("  Value (mean CV AP): {:.4f}".format(study.best_value))
        print("  Params:")
        for k, v in study.best_params.items():
            print("    {}: {}".format(k, v))

        return study

    X_train_full = pd.concat([x_train, x_val], axis=0).reset_index(drop=True)
    y_train_full = pd.concat([y_train, y_val], axis=0).reset_index(drop=True)
    study = run_optuna_study(X_train_full, y_train_full, categorical_features, n_splits=n_splits, n_trials=n_runs)

    return study