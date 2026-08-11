import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score, confusion_matrix, ConfusionMatrixDisplay, f1_score, classification_report
from ML_plots import plot_confusion_matrix
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
import shap
from sklearn.metrics import average_precision_score, roc_auc_score
import lightgbm as lgb

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

import re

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
    df = pd.read_pickle('../saved_datasets/shl2_with_predictors.pkl') #is computed in the file 'testing_shl2chloro.ipynb'
    df.drop(columns=['depth_of_PO4_nutricline', 'PO4_at_nutricline'], inplace=True)
    df.rename({'air_temp_2m_meand_mean_8D': 'air_temp_mean_8D',
                'radiation_8d_avg_wm2': 'global_radiation_mean_8D',
                'temp_diff_0_5m_max_vs_5_10m_min': 'top_stratification',
                'mean_air_temp_20D_slope_v': 'mean_air_temp_20D_slope'},
                    inplace=True, axis=1)

    optical_depth = df['Secchi depth (m)'].ffill()/1.7
    depths = df['param_mu']
    peak_exists = depths.notna()

    # init a Series of 1s (peak present)
    deep_max = pd.Series(1, index=df.index, dtype='int8')

    # 0 = no peak
    deep_max.loc[~peak_exists] = 0

    # create mask for "deep (not seen)" but only where optical_depth is present
    optical_present = optical_depth.notna()
    not_seen_mask = peak_exists & optical_present & (depths > optical_depth)

    deep_max.loc[not_seen_mask] = 2

    df['overall_optical_depth'] = optical_depth
    df['deep_max'] = deep_max

    # Compute some additional features
    df['Stability_vs_wind_ratio'] = df['top_stratification']/(df['wind_speed_3d_avg_ms']+0.1)
    df['Available_light'] = df['Diff_rad_dmean_sum_3D']*df['overall_optical_depth']

    df_for_ml = df.reset_index(drop=True, inplace=False)
    labels = df_for_ml['deep_max']
    xtrain = df_for_ml.drop(columns = ['deep_max', 'peaks', 'max1', 'param_mu', 'overall_optical_depth'])
    split1 = int(len(df_for_ml)*0.65)
    split2 = int(len(df_for_ml)*0.8)
    x_train, y_train = xtrain.iloc[:split1], labels[:split1]
    x_val, y_val = xtrain.iloc[split1:split2], labels[split1:split2]
    x_test, y_test = xtrain.iloc[split2:], labels[split2:]
    feature_names = list(x_train.columns)
    X_train_full = pd.concat([x_train, x_val])
    y_train_full = pd.concat([y_train, y_val])
    chosen_features = ['wind_speed_max_d', 'air_temp_2m_meand_std_3D',
    'Wind_norm_3D', 'air_temp_mean_8D', 'mean_pressure_3D_slope_v',
    'max_glob_rad_3D_slope_v', 'mean_air_temp_7D_slope_v', 'mean_pressure_7D_slope_v',
    'mean_air_temp_20D_slope', 'mean_pressure_20D_slope_v', 'Secchi depth (m)',
    'depth_of_thermocline', 'mixed_layer_depth', 'top_stratification',
    'euphotic_mix_ratio', 'global_radiation_mean_8D',
    'Brunt_Vaisala_N2_max', 'Brunt_Vaisala_N2_at_thermocline',
    'Schmidt_stability', 'temp_mixed_layer_avg', 'Stability_vs_wind_ratio']

    # ================= Histogram Gradient Boosting
    best_params = {
    'max_iter': 89,
    'max_leaf_nodes': 9,
    'max_depth': 2,
    'min_samples_leaf': 69,
    'max_bins':243,
    'learning_rate': 0.009278510932413261,
    'max_features': 0.3690476749144476,
    'l2_regularization': 36.577901143019574
    }
    best_params['warm_start'] = True
    hgb = HistGradientBoostingClassifier(**best_params, random_state=2025)

    X_combined = pd.concat([x_train[chosen_features], x_val[chosen_features]])
    y_combined = pd.concat([y_train, y_val])
    hgb.fit(X_combined, y_combined)
    hgb_probs = hgb.predict_proba(x_test[chosen_features])
    hgb_auc = roc_auc_score(y_test, hgb_probs, average='macro', multi_class='ovr')
    hgb_ap = average_precision_score(y_test, hgb_probs, average='macro')
    print(f"\n HGB Final Test AUC: {hgb_auc:.3f}, AP: {hgb_ap:.3f}\n ")
    y_pred_best_optuna = np.argmax(hgb_probs, axis=1)
    y_pred_hgb = np.argmax(hgb_probs, axis=1)
    y_pred_hgb = np.where(hgb_probs[:, 1]>0.088, 1, y_pred_hgb) #Tune the threshold using precision-recall curve
    f1a = f1_score(y_test, y_pred_hgb, average='weighted')
    f1m = f1_score(y_test, y_pred_hgb, average='macro')
    print(f"\n HGB Best F1 score with optuna: {f1a:.3f}\n ")
    cm = confusion_matrix(y_test, y_pred_hgb, labels=[0,1,2])
    plot_confusion_matrix(cm, ['no peak', 'shallow peak', 'deep peak'], cmap='Blues', normalize=True, shrink=0.7125,
                        title=f"HGB with CV tuning - SHL2 \n F1 weighted: {f1a:.3f}, F1 macro: {f1m:.3f}", font_size=20)
    print("\n HGB Classification report:\n", classification_report(y_test, y_pred_hgb, zero_division=0), "\n")

    # ============== SHAP ========================0
    model = hgb
    preds = y_pred_best_optuna
    explainer = shap.TreeExplainer(model)
    shap_vals_raw = explainer.shap_values(x_test[chosen_features])
    shap_values_class2 = shap_vals_raw[:, :, 2]
    fig= plt.figure()
    shap.summary_plot(
        shap_values_class2, 
        x_test[chosen_features], 
        plot_type="bar",
        max_display=8,
    show=False
    )
    plt.gcf().set_size_inches(10,4)
    plt.show()
    fig=plt.figure()
    shap.summary_plot(
        shap_values_class2, 
        x_test[chosen_features],
        max_display=6,
        show=False
    )
    plt.gcf().set_size_inches(4,8)
    plt.show()

    # ====================== Random forest =======================

    best_params_rf = {
        'n_estimators': 87, 
        'max_depth': 8, 
        'min_samples_split': 13, 
        'min_samples_leaf': 5, 
        'max_features': 0.10201700165844761, 
        'class_weight': 'balanced_subsample'
    }
    best_params_rf.update({'random_state': 2025})
    clf_final = RandomForestClassifier(**best_params_rf)

    clf_final.fit(X_train_full[chosen_features], y_train_full)

    rf_probs = clf_final.predict_proba(x_test[chosen_features])
    score = roc_auc_score(y_test, rf_probs, multi_class='ovr', average='macro')
    ap = average_precision_score(y_test, rf_probs, average='macro')
    print(f"\n RF Unbiased Test AUC: {score:.3f}, AP: {ap:.3f}\n ")

    # ====================== LightGBM =========================
    best_params_lgbm = {
        'num_leaves': 13, 
        'learning_rate': 0.1781310820324237, 
        'min_child_samples': 95, 
        'lambda_l1': 4.455681640475952, 
        'lambda_l2': 3.882355461139826, 
        'feature_fraction': 0.475, 
        'bagging_fraction': 0.775, 
        'bagging_freq': 5, 
        'num_boost_round': 53
        }

    best_params_lgbm.update({'seed': 2025,
        'objective': 'multiclass',
        'num_classes': 3,
        'boosting_type': 'gbdt',
        'metric': 'multi_logloss',
        'max_depth': 6,
        'feature_pre_filter': True,
        'is_unbalance': True,
        'verbose':-1
        })
    final_rounds = best_params_lgbm.pop('num_boost_round')
    X_final = pd.concat([x_train[chosen_features], x_val[chosen_features]], axis=0)
    y_final = pd.concat([y_train, y_val], axis=0)

    dtrain_final = lgb.Dataset(X_final, label=y_final)
    final_model_lgbm = lgb.train(best_params_lgbm, dtrain_final, num_boost_round=final_rounds)
    lgbm_probs = final_model_lgbm.predict(x_test[chosen_features])
    lgbm_auc = roc_auc_score(y_test, lgbm_probs, multi_class='ovr', average='macro')
    lgbm_ap = average_precision_score(y_test, lgbm_probs, average='macro')
    print(f"\n LightGBM Final Test AUC: {lgbm_auc:.3f}, AP: {lgbm_ap:.3f}\n ")

    # =================== Logistic Regression ======================
    final_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(
            solver='saga',
            penalty='elasticnet',
            #l1_ratio=best_params['l1_ratio'],
            #C=best_params['C'],
            #class_weight={0: 1.0, 1: best_params['pos_weight_1'], 2:best_params['pos_weight_2']},
            C= 0.022568430500044284, 
            l1_ratio= 0.4339333755343911,
            class_weight={0: 1.0, 1:  1.907127159587747, 2:1.8565996990584719},
            max_iter=8000,
            random_state=2025,
        ))
    ])

    X_combined = pd.concat([x_train[chosen_features], x_val[chosen_features]])
    y_combined = pd.concat([y_train, y_val])
    final_pipeline.fit(X_combined, y_combined)

    lr_probs = final_pipeline.predict_proba(x_test[chosen_features])
    print(f"\n LR Final Test AUC: {roc_auc_score(y_test, lr_probs, average='macro', multi_class='ovr'):.3f}, AP: {average_precision_score(y_test, lr_probs, average='macro'):.3f}\n")

    # =================== LSTM ========================
    probs_array, y_true_lstm = parse_probs_from_file('deep_learning/model_results_shl2.txt')

    # =================== Precision recall plots ==========================
    classes = np.unique(y_test)
    y_bin = label_binarize(y_test, classes=classes)  # shape (n_samples, n_classes)
    y_bin_lstm = label_binarize(y_true_lstm, classes=classes)
    from cycler import cycler
    CB_color_cycle = ['#56B4E9', '#009E73', '#CC79A7',
                    '#D55E00', '#F0E442', '#0072B2',
                    '#E69F00', '#000000']

    fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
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
    #ax.set_ylim(bottom=0.37, top=1.0)
    plt.show()

