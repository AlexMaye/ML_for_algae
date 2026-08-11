import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score, roc_auc_score, classification_report,
                                f1_score, confusion_matrix)
from plots import plot_confusion_matrix

from utils import time_series_rfe, optimize_rf
from sklearn.ensemble import RandomForestClassifier

if __name__ == '__main__':

    df = pd.read_csv('saved_datasets/df_3classes_lexplore.csv')

    df_for_ml = df.reset_index(drop=True, inplace=False)
    labels = df_for_ml['deep_max'] # Three classes problem
    xtrain = df_for_ml.drop(columns = ['peaks', 'max_chla', 'depth_of_max_chla', 'deep_max', 'Mean (m)'])
    # Splits chosen to accomodate time series nature. 
    split1 = int(len(df_for_ml)*0.65)
    split2 = int(len(df_for_ml)*0.81)
    x_train, y_train = xtrain.iloc[:split1], labels[:split1]
    x_val, y_val = xtrain.iloc[split1:split2], labels[split1:split2]
    x_test, y_test = xtrain.iloc[split2:], labels[split2:]
    feature_names = list(x_train.columns)

    # No concatenation for lstm
    X_train_full = pd.concat([x_train, x_val])
    y_train_full = pd.concat([y_train, y_val])
    # Uncomment to search for best features, and comment the following line
    # results, best_features = time_series_rfe(X_train_full, y_train_full, step=2, min_features=14, n_splits=3)

    best_features = ['water_temp_max_0-5m', 'water_temp_max_20-30m', 'water_speed_mean_all_rolling_8D_mean', 
    'top_stratification', 'water_temp_max_10-20m_slope_6D', 'water_temp_mean_all_slope_16D', 
    'water_temp_max_20-30m_slope_16D', 'water_temp_mean_all_slope_30D', 'water_temp_max_20-30m_slope_30D_v', 
    'water_temp_max_gt30m_slope_30D_v', 'air_temp_mean_8h', 'wind_mixing_energy_1D', 'Wind_transport_1D', 
    'air_hum_2m_meanh_mean_8D', 'press_alt_meanh_mean_8D', 'global_radiation_sum_8D', 'diffuse_radiation_sum_8D', 
    'wind_mixing_energy_8D', 'Wind_transport_8D', 'mean_pressure_20D_slope_v', 'Secchi_4D_mean', 'sat_Chla_4D_mean', 
    'FNU_20D_mean', 'dayofyear_sin', 'dayofyear_cos', 'Stability_vs_Wind_Ratio', 'Thermal_momentum']
    
    chosen_features =  best_features # If you looked for those features automatically, made sure you passed the right ones.

    # ======= Look for best hyperparameters ========
    #study_rf = optimize_rf(x_train[chosen_features], y_train, x_val[chosen_features], y_val, n_runs=37, multi_class=True)
    #best_trials = study_rf.best_trials
    #print('best trials: \n', best_trials)

    # best_params = best_trials[0].params

    # ======= Optimal parameters saved from a previous run ========
    print('Running model with pre-computed hyperparameters.')
    best_params = {'n_estimators': 140, 
                'max_depth': 9, 
                'min_samples_split': 12, 
                'min_samples_leaf': 5, 
                'max_features': 0.1431551807407472, 
                'class_weight': None}

    # Make sure to fix a random state for reproducible results
    best_params.update({'random_state': 2025})
    # Create a random forest classifier with computed or chosen hyperparameters
    clf_final = RandomForestClassifier(**best_params) 

    # Train the final model
    clf_final.fit(X_train_full[best_features], y_train_full)

    # Get its predictions on the test set
    rf_probs = clf_final.predict_proba(x_test[best_features])

    # Compute different metrics
    score = roc_auc_score(y_test, rf_probs, multi_class='ovr', average='macro')
    ap = average_precision_score(y_test, rf_probs, average='macro')
    print(f"Unbiased Test AUC: {score:.3f}, AP: {ap:.3f}") # Should be 0.825 and 0.653 for the written parameters

    # Get predictions using argmax
    y_pred_best_optuna = clf_final.predict(x_test[chosen_features])
    f1a = f1_score(y_test, y_pred_best_optuna, average='weighted')
    f1m = f1_score(y_test, y_pred_best_optuna, average='macro')
    print(f"Best F1 score (weighted): {f1a:.3f}")
    cm = confusion_matrix(y_test, y_pred_best_optuna, labels=[0,1,2])
    plot_confusion_matrix(cm, ['no peak', 'shallow peak', 'deep peak'], cmap='Blues', normalize=False, shrink=0.7125, font_size=15,
                           title=f"RF with CV tuning \n F1 weighted: {f1a:.3f}, F1 macro: {f1m:.3f}")
    print("Classification report:\n", classification_report(y_test, y_pred_best_optuna, zero_division=0))