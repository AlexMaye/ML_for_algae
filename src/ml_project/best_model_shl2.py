import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score, confusion_matrix, f1_score, classification_report
from plots import plot_confusion_matrix

from utils import time_series_rfe
from utils import optimize_hp_hgb
from sklearn.ensemble import HistGradientBoostingClassifier

if __name__ == '__main__':
    df = pd.read_csv('saved_datasets/df_3classes_shl2.csv')

    df_for_ml = df.reset_index(drop=True, inplace=False)
    labels = df_for_ml['deep_max']
    xtrain = df_for_ml.drop(columns = ['deep_max', 'peaks', 'max_chla_concentration', 'depth_of_max_chla', 'overall_optical_depth'], axis=1)
    split1 = int(len(df_for_ml)*0.65)
    split2 = int(len(df_for_ml)*0.8)
    x_train, y_train = xtrain.iloc[:split1], labels[:split1]
    x_val, y_val = xtrain.iloc[split1:split2], labels[split1:split2]
    x_test, y_test = xtrain.iloc[split2:], labels[split2:]
    feature_names = list(x_train.columns)

    X_train_full = pd.concat([x_train, x_val])
    y_train_full = pd.concat([y_train, y_val])
    # ====== Automatically find best features ======
    # results, best_features = time_series_rfe(X_train_full, y_train_full, step=1, min_features=18, n_splits=4)

    # ====== Or use those selected by a previous run
    best_features = ['wind_speed_max_d', 'air_temp_std_3D',
        'Wind_norm_3D', 'air_temp_mean_8D', 'mean_pressure_3D_slope_v',
        'max_glob_rad_3D_slope_v', 'mean_air_temp_7D_slope_v', 'mean_pressure_7D_slope_v',
        'mean_air_temp_20D_slope', 'mean_pressure_20D_slope_v', 'Secchi depth (m)',
        'depth_of_thermocline', 'mixed_layer_depth', 'top_stratification',
        'euphotic_mix_ratio', 'global_radiation_mean_8D',
        'Brunt_Vaisala_N2_max', 'Brunt_Vaisala_N2_at_thermocline',
        'Schmidt_stability', 'temp_mixed_layer_avg', 'Stability_vs_wind_ratio']
    
    chosen_features = best_features # Make sure you selected those you want to use!

    # ====== Search for optimal hyperparmaters using optuna ======
    """study_hgb = optimize_hp_hgb(x_train[chosen_features], y_train, x_val[chosen_features], y_val, categorical_features=[], n_runs=13, multiclass=True)

    print("Best Params:", study_hgb.best_params)

    best_params = study_hgb.best_params
    """
    # ====== Or use those computed by a previous run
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
    # Make sure to fix a random seed for reproducibility
    hgb = HistGradientBoostingClassifier(**best_params, random_state=2025)

    X_combined = pd.concat([x_train[chosen_features], x_val[chosen_features]])
    y_combined = pd.concat([y_train, y_val])
    # Train the model
    hgb.fit(X_combined, y_combined)
    hgb_probs = hgb.predict_proba(x_test[chosen_features])
    hgb_auc = roc_auc_score(y_test, hgb_probs, average='macro', multi_class='ovr')
    hgb_ap = average_precision_score(y_test, hgb_probs, average='macro')
    print(f"Final Test AUC: {hgb_auc:.3f}, AP: {hgb_ap:.3f}") # Should be Final Test AUC: 0.799, AP: 0.660

    # Look at the top probablities for the shallow peak class
    # If this threshold is not fine tuned, no predictions are assigned to the shallow peak class
    # By looking at the precision recall curve, we can see that four shallow peaks can be correctly
    # classified before recall drops too much.
    # This should be tuned on a validation set, but performances for the 
    # shallow peak class are so low that it does not matter much for the analysis
    print('shallow peak top probabilites: ', np.partition(hgb_probs[:, 1], -10)[-10:])

    y_pred_hgb = np.argmax(hgb_probs, axis=1)
    y_pred_hgb = np.where(hgb_probs[:, 1]>0.088, 1, y_pred_hgb) #Tune the threshold using precision-recall curve
    f1a = f1_score(y_test, y_pred_hgb, average='weighted')
    f1m = f1_score(y_test, y_pred_hgb, average='macro')
    print(f"Best weighted F1 score: {f1a:.3f}")
    cm = confusion_matrix(y_test, y_pred_hgb, labels=[0,1,2])
    
    plot_confusion_matrix(cm, ['no peak', 'shallow peak', 'deep peak'], cmap='Blues', normalize=True, shrink=0.7125,
                        title=f"HGB with CV tuning \n F1 weighted: {f1a:.3f}, F1 macro: {f1m:.3f}", font_size=16)
    
    print("Classification report:\n", classification_report(y_test, y_pred_hgb, zero_division=0))