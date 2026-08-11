import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report, f1_score, confusion_matrix
from ML_plots import plot_confusion_matrix
import shap
import re
from cycler import cycler


import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import PrecisionRecallDisplay
from sklearn.preprocessing import label_binarize

def parse_probs_from_file(path: str):
    """Load data computed by LSTM neural network"""
    prob_idxs = None
    probs = []
    true = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            # ignore divider lines
            if '|' not in line:
                continue

            cols = [c.strip() for c in line.strip().split('|')]

            # detect header row: it contains "Prob"
            if any(c.lower().startswith('prob') for c in cols):
                # record which columns are probability columns
                prob_idxs = [i for i, c in enumerate(cols) if c.lower().startswith('prob')]
                true_idx = [i for i, c in enumerate(cols) if c.lower().startswith('true')]
                continue

            # skip lines before header
            if prob_idxs is None:
                continue

            # skip if this line doesn't have enough columns
            if len(cols) <= max(prob_idxs):
                continue

            # extract the values at prob_idxs, remove '*' and non-numeric garbage
            row_probs = []
            
            for i in prob_idxs:
                token = cols[i]
                # remove any '*' or stray chars and extract a float (handles "0.1496 *" or "0.1496*")
                m = re.search(r'[-+]?\d*\.\d+([eE][-+]?\d+)?|[-+]?\d+', token)
                if m:
                    row_probs.append(float(m.group()))
                else:
                    row_probs.append(np.nan) 
            
            true.append(int(re.search(r'[-+]?\d*\.\d+([eE][-+]?\d+)?|[-+]?\d+', cols[true_idx[0]]).group()))
            

            probs.append(row_probs)

    return np.asarray(probs, dtype=float), np.asarray(true, dtype=int)


if __name__ == "__main__":

    final_df3 = pd.read_pickle('../saved_datasets/new_df_3classes_with_all_features.pkl')

    final_df3.rename({'air_temp_2m_meanh_mean_8h': 'air_temp_mean_8h',
                'water_temp_max_20-30m_slope_16D_v': 'water_temp_max_20-30m_slope_16D',
                'water_temp_max_10-20m_slope_6D_v': 'water_temp_max_10-20m_slope_6D',
                'water_temp_mean_all_slope_16D_v': 'water_temp_mean_all_slope_16D',
                'water_temp_mean_all_slope_30D_v': 'water_temp_mean_all_slope_30D',
                'glob_rad_hmean_sum_8D': 'global_radiation_sum_8D',
                'Diff_rad_hmean_sum_8D': 'diffuse_radiation_sum_8D',
                'water_temp_max_0-5m_minus_min_5-10m': 'top_stratification'},
                    inplace=True, axis=1)

    df_for_ml = final_df3.reset_index(drop=True, inplace=False)
    labels = df_for_ml['deep_max']
    xtrain = df_for_ml.drop(columns = ['peaks', 'max_chla', 'depth_of_max_chla', 'deep_max', 'Mean (m)'])#, axis=1)
    split1 = int(len(df_for_ml)*0.65)
    split2 = int(len(df_for_ml)*0.81)
    x_train, y_train = xtrain.iloc[:split1], labels[:split1]
    x_val, y_val = xtrain.iloc[split1:split2], labels[split1:split2]
    x_test, y_test = xtrain.iloc[split2:], labels[split2:]
    feature_names = list(x_train.columns)

    X_train_full = pd.concat([x_train, x_val])
    y_train_full = pd.concat([y_train, y_val])

    chosen_features = ['water_temp_max_0-5m', 'water_temp_max_20-30m', 
        'water_speed_mean_all_rolling_8D_mean', 
        'top_stratification', 'water_temp_max_10-20m_slope_6D', 
        'water_temp_mean_all_slope_16D', 
        'water_temp_max_20-30m_slope_16D', 
        'water_temp_mean_all_slope_30D', 
        'water_temp_max_20-30m_slope_30D_v', 
        'water_temp_max_gt30m_slope_30D_v', 
        'air_temp_mean_8h', 'wind_mixing_energy_1D', 
        'Wind_transport_1D', 
        'air_hum_2m_meanh_mean_8D', 
        'press_alt_meanh_mean_8D', 
        'global_radiation_sum_8D', 
        'diffuse_radiation_sum_8D', 
        'wind_mixing_energy_8D', 
        'Wind_transport_8D', 
        'mean_pressure_20D_slope_v', 
        'Secchi_4D_mean', 'sat_Chla_4D_mean', 
        'FNU_4D_mean', 
        'dayofyear_sin', 
        'dayofyear_cos', 
        'Stability_vs_Wind_Ratio', 
        'Thermal_momentum']
    best_features = chosen_features


    best_params = {'n_estimators': 140, 
                'max_depth': 9, 
                'min_samples_split': 12, 
                'min_samples_leaf': 5, 
                'max_features': 0.1431551807407472, 
                'class_weight': None}

    best_params.update({'random_state': 2025})
    clf_final = RandomForestClassifier(**best_params) 

    clf_final.fit(X_train_full[best_features], y_train_full)

    rf_probs = clf_final.predict_proba(x_test[best_features])
    score = roc_auc_score(y_test, rf_probs, multi_class='ovr', average='macro')
    ap = average_precision_score(y_test, rf_probs, average='macro')
    print(f"\n Random Forest Unbiased Test AUC: {score:.3f}, AP: {ap:.3f}\n") 

    # ================= Matrice de confusion ==========================
    y_pred_best_optuna = clf_final.predict(x_test[chosen_features])
    f1a = f1_score(y_test, y_pred_best_optuna, average='weighted')
    f1m = f1_score(y_test, y_pred_best_optuna, average='macro')
    print(f" Best F1 score with optuna: {f1a:.3f}\n ")
    cm = confusion_matrix(y_test, y_pred_best_optuna, labels=[0,1,2])
    plot_confusion_matrix(cm, ['no peak', 'shallow peak', 'deep peak'], cmap='Blues', normalize=False, shrink=0.7125, font_size=20,
                        title=f"RF with CV tuning - LéXPLORE \n F1 weighted: {f1a:.3f}, F1 macro: {f1m:.3f}")
    print("Classification report:\n", classification_report(y_test, y_pred_best_optuna, zero_division=0), "\n")


    # ==================== SHAP =============================
    model = clf_final
    preds = y_pred_best_optuna
    explainer = shap.TreeExplainer(model)
    shap_vals_raw = explainer.shap_values(x_test[best_features])

    shap_values_class2 = shap_vals_raw[:, :, 2] # Deep peaks
    fig= plt.figure()
    shap.summary_plot(
        shap_values_class2, 
        x_test[best_features], 
        plot_type="bar",
        max_display=6,
        show=False
    )
    plt.gcf().set_size_inches(8.75,4)
    plt.show()

    fig= plt.figure()
    shap.summary_plot( #beeswarm
        shap_values_class2, 
        x_test[best_features],
        max_display=6,
        show=False
    )
    plt.gcf().set_size_inches(4,8)
    plt.show()

    # ========================== Autres modèles pour comparer
    # LightGBM

    best_params_lgbm={
        'seed': 2025,
        'objective': 'multiclass',
        'num_classes': 3,
        'boosting_type': 'gbdt',
        'metric': 'multi_logloss',
        'max_depth': 6,
        'feature_pre_filter': True,
        'is_unbalance': True,
        'num_leaves': 49, 
        'learning_rate': 0.0816822117440433, 
        'min_child_samples': 53, 
        'lambda_l1': 0.5056471536673013, 
        'lambda_l2': 0.19284287213083506, 
        'feature_fraction': 0.4, 
        'bagging_fraction': 0.9000000000000001, 
        'bagging_freq': 1,
        'verbose':-1}
    final_rounds = 25

    X_final = pd.concat([x_train[chosen_features], x_val[chosen_features]], axis=0)
    y_final = pd.concat([y_train, y_val], axis=0)

    dtrain_final = lgb.Dataset(X_final, label=y_final)
    final_model_lgbm = lgb.train(best_params_lgbm, dtrain_final, num_boost_round=final_rounds)

    lgbm_probs = final_model_lgbm.predict(x_test[chosen_features])
    lgbm_auc = roc_auc_score(y_test, lgbm_probs, multi_class='ovr', average='macro')
    lgbm_ap = average_precision_score(y_test, lgbm_probs, average='macro')
    print(f"\n LightGBM Final Test AUC: {lgbm_auc:.3f}, AP: {lgbm_ap:.3f}\n") 

    # Histogram Gradient Boosting
    best_params = {'max_iter': 40, 
               'max_leaf_nodes': 69, 
               'max_depth': 5, 
               'min_samples_leaf': 92, 
               'max_bins': 53, 
               'learning_rate': 0.06579021181892275, 
               'max_features': 0.26248265529519643, 
               'l2_regularization': 46.89350942802107}
    best_params['warm_start'] = True
    hgb = HistGradientBoostingClassifier(**best_params, random_state=2025)

    X_combined = pd.concat([x_train[chosen_features], x_val[chosen_features]])
    y_combined = pd.concat([y_train, y_val])
    hgb.fit(X_combined, y_combined)

    # Evaluate on Test (Unbiased)
    hgb_probs = hgb.predict_proba(x_test[chosen_features])
    hgb_auc = roc_auc_score(y_test, hgb_probs, average='macro', multi_class='ovr')
    hgb_ap = average_precision_score(y_test, hgb_probs, average='macro')
    print(f"\n HGB Final Test AUC: {hgb_auc:.3f}, AP: {hgb_ap:.3f} \n")

    # Logistic Regression

    final_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(
            solver='saga',
            penalty='elasticnet',
            #l1_ratio=best_params['l1_ratio'],
            #C=best_params['C'],
            #class_weight={0: 1.0, 1: best_params['pos_weight_1'], 2:best_params['pos_weight_2']},
            l1_ratio= 0.48539495052564907,
            C = 0.022575221601382756,
            class_weight={0: 1.0, 1: 1.0286089140768588, 2:2.333719623287459},
            max_iter=8000,
            random_state=2025,
        ))
    ])

    X_combined = pd.concat([x_train[chosen_features], x_val[chosen_features]])
    y_combined = pd.concat([y_train, y_val])
    final_pipeline.fit(X_combined, y_combined)

    lr_probs = final_pipeline.predict_proba(x_test[chosen_features])
    print(f"\n LR Final Test AUC: {roc_auc_score(y_test, lr_probs, average='macro', multi_class='ovr'):.3f}, AP: {average_precision_score(y_test, lr_probs, average='macro'):.3f} \n")

    # LSTM
    probs_array, y_true_lstm = parse_probs_from_file('deep_learning/model_results.txt')

    # ============================ Precision recall plot ==============================
    classes = np.unique(y_test)
    y_bin = label_binarize(y_test, classes=classes)  # shape (n_samples, n_classes)
    y_bin_lstm = label_binarize(y_true_lstm, classes=classes)

    CB_color_cycle = ['#56B4E9', '#009E73', '#CC79A7',
                    '#D55E00', '#F0E442', '#0072B2',
                    '#E69F00', '#000000']

    fig, ax = plt.subplots(figsize=(8, 8), layout='constrained')
    ax=plt.gca()
    ax.set_prop_cycle(cycler(color=CB_color_cycle))

    # ======================================================================
    #================ Change value here to plot an other class =============
    plot_class_number = 0 # can be 0, 1 or 2
    # ======================================================================

    if plot_class_number==0:
        class_name = 'no'
    elif plot_class_number==1:
        class_name = 'shallow'
    else:
        class_name = 'deep'

    for i, cls in enumerate(classes):
        if plot_class_number !=0 and i<plot_class_number:
            continue
        # y_bin[:, i] is binary true/false for class i, probs[:, i] are the predicted probabilities for class i
        PrecisionRecallDisplay.from_predictions(
            y_bin[:, i], lgbm_probs[:, i],
            name=f"LightGBM Class {cls}",
            ax=ax,
            plot_chance_level=False
        )
        PrecisionRecallDisplay.from_predictions(
            y_bin[:, i], lr_probs[:, i],
            name=f"LR Class {cls}",
            ax=ax,
            plot_chance_level=False
        )
        PrecisionRecallDisplay.from_predictions(
            y_bin[:, i], hgb_probs[:, i],
            name=f"HGB Class {cls}",
            ax=ax,
            plot_chance_level=False
        )
        PrecisionRecallDisplay.from_predictions(
            y_bin[:, i], rf_probs[:, i],
            name=f"RF Class {cls}",
            ax=ax,
            plot_chance_level=False
        )
        PrecisionRecallDisplay.from_predictions(
            y_bin_lstm[:, i], probs_array[:, i],
            name=f"LSTM Class {cls}",
            ax=ax,
            plot_chance_level=True
        )
        break
    ax.set_title(f"Precision-Recall curve for '{class_name} peak' against rest")
    ax.legend(loc="best")
    # ax.set_ylim(bottom=0.53, top=1.0)
    plt.show()