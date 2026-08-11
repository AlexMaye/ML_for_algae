#for single invocation on cuda:
# XLA_FLAGS=--xla_gpu_cuda_data_dir=/home/almayer/miniconda3/envs/deep_alga2 python3 lstm.py

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, auc, f1_score, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Dropout, LSTM, Dense, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2

def choose_threshold(y_val, val_preds) -> float:
    """
    Args
    - `y_val`: true labels of validation data
    - `val_preds`: values predicted by model on `x_val` 
    """
    thresholds = np.linspace(0.0, 1., 1001)
    
    f1_scores = [f1_score(y_val, (val_preds >= t).astype(int), zero_division=0.) for t in thresholds]
    
    best_idx = int(np.argmax(f1_scores))
    best_threshold = thresholds[best_idx]
    print(f"Best threshold on val (grid):  {best_threshold:.3f}, F1: {f1_scores[best_idx]:.3f}")
    low = max(0.0, best_threshold - 0.01)
    high = min(1.0, best_threshold + 0.01)
    refined = np.linspace(low, high, 501)
    refined_f1 = [f1_score(y_val, (val_preds >= t).astype(int), zero_division=0.) for t in refined]
    best_threshold = refined[np.argmax(refined_f1)]
    print(f"Refined best threshold: {best_threshold:.3f},F1: {max(refined_f1):.3f}")

    return best_threshold

def prepare_data(df: pd.DataFrame, window_size: int, multiclass=True):
    DF = df.sort_index().copy()
    DF['delta_hours'] = df.index.to_series().diff().dt.total_seconds().div(3600.)
    DF['delta_hours'] = DF['delta_hours'].fillna(0.)
    DF['delta_hours_log'] = np.log1p(DF['delta_hours'])

    features = [col for col in DF.columns if col not in ['peaks', 'max_chla', 'depth_of_max_chla', 'deep_max', 'Mean (m)', 'delta_hours']]
    #features.remove('delta_hours')
    if multiclass:
        target_col = 'deep_max'
    else: 
        target_col = 'peaks'

    split1 = int(len(DF) * 0.65)
    split2 = int(len(DF) * 0.8)
    df_train = DF.iloc[:split1]
    df_val = DF.iloc[split1:split2]
    df_test = DF.iloc[split2:]

    # Identify columns to scale
    cols_to_scale = [col for col in features if col != 'delta_hours_log']

    scaler = StandardScaler()
    # Fit ONLY on the training data
    scaler.fit(df_train[cols_to_scale])

    # Transform all splits
    DF.loc[df_train.index, cols_to_scale] = scaler.transform(df_train[cols_to_scale])
    DF.loc[df_val.index, cols_to_scale] = scaler.transform(df_val[cols_to_scale])
    DF.loc[df_test.index, cols_to_scale] = scaler.transform(df_test[cols_to_scale])

    # --- Windowing ---
    X_windows, y_windows = [], []
    feature_arr = DF[features].values
    label_arr = DF[target_col].values

    for i in range(len(DF) - window_size):
        X_windows.append(feature_arr[i : i + window_size])
        # This is the fix for the many-to-one prediction task
        y_windows.append(label_arr[i + window_size])

    X, y = np.array(X_windows), np.array(y_windows)

    # --- Final Split ---
    # The splits are now applied to the windowed data
    X_train, X_val, X_test = X[:split1], X[split1:split2], X[split2:]
    y_train, y_val, y_test = y[:split1], y[split1:split2], y[split2:]

    print('='*30, 'The data was splitted.', '='*30)

    return X_train, X_val, X_test, y_train, y_val, y_test

def build_lstm(df):

    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data(df, window_size=32)

    regressor = Sequential()

    num_features = X_train.shape[2]
    window_size = X_train.shape[1]

    regressor.add(LSTM(units=50, return_sequences=True, input_shape=(window_size, num_features)))
    regressor.add(Dropout(0.2))

    regressor.add(LSTM(units = 50, return_sequences = True))
    regressor.add(Dropout(0.25))

    regressor.add(LSTM(units = 50))
    regressor.add(Dropout(0.25))

    regressor.add(Dense(units = 1, activation='sigmoid'))

    regressor.compile(optimizer = 'adam', loss = 'binary_crossentropy')

    regressor.summary()

    class_weight = {0:1.0, 1: 3.}
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', patience=6, factor=0.5, min_lr=1e-6)
    ]
    history = regressor.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=32,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1
    )

    threshold = 0.4
    print(f'chosen threshold = {threshold:.3f}')
    preds = regressor.predict(X_test).ravel()
    precision, recall, _ = precision_recall_curve(y_test, preds)
    pr_auc = auc(recall, precision)
    pred_labels = (preds >= threshold).astype(int)
    print(f"Test PR-AUC: {pr_auc:.4f}")
    print(f"Test F1: {f1_score(y_test, pred_labels, zero_division=0.):.4f}")
    cm = confusion_matrix(y_test, (preds >= threshold).astype(int), labels=[0,1])
    print("Confusion matrix: \n", cm)

import keras_tuner as kt

class LSTMHyperModel(kt.HyperModel):
    def __init__(self, input_shape, multiclass=False, num_classes=2):
        """
        input_shape: shape for the LSTM input (timesteps, features)
        class_weight: dict mapping class index -> weight (works for binary and multiclass)
        multiclass: bool, if True builds a multiclass (softmax) output
        num_classes: number of classes when multiclass=True (e.g. 3)
        """
        self.input_shape = input_shape
        self.multiclass = bool(multiclass)
        self.num_classes = int(num_classes)

    def build(self, hp):
        """This is the function the tuner will call internally."""
        model = Sequential()

        # Tune the number of units in the first LSTM layer
        hp_units_1 = hp.Int('units_1', min_value=32, max_value=128, step=16)
        model.add(LSTM(
            units=hp_units_1,
            return_sequences=False,
            input_shape=self.input_shape
        ))

        # Tune the dropout rate
        hp_dropout_1 = hp.Float('dropout_1', min_value=0.1, max_value=0.6, step=0.05)
        model.add(Dropout(hp_dropout_1))

        if not self.multiclass:
            model.add(Dense(1, activation='sigmoid'))
            loss = 'binary_crossentropy'
            metrics = [tf.keras.metrics.AUC(curve='PR', name='pr_auc')]
        else:
            model.add(Dense(self.num_classes, activation='softmax'))
            loss = 'sparse_categorical_crossentropy'  # expects integer labels 0..num_classes-1
            metrics = [tf.keras.metrics.SparseCategoricalAccuracy(name='sparse_categorical_accuracy')]


        # Tune the learning rate for the Adam optimizer
        hp_learning_rate = hp.Float('learning_rate', min_value=0.01, max_value=0.05, step=0.001)

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=hp_learning_rate),
            loss=loss,
            metrics=metrics
        )
        return model

    def fit(self, hp, model, *args, **kwargs):
        """This optional method allows you to tune things like batch_size."""
        hp_batch_size = hp.Choice('batch_size', values=[16, 32, 64])
        weight_for_class_1 = hp.Float('class_1_weight', min_value=1.0, max_value=3., step=0.05)
        current_class_weight = {
            0: 1.0, 
            1: weight_for_class_1, 
            2: 1.0
        }

        return model.fit(
            *args,
            batch_size=hp_batch_size,
            class_weight=current_class_weight,
            **kwargs,
        )


from sklearn.impute import SimpleImputer
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report, confusion_matrix, f1_score
from tensorflow.keras.callbacks import CSVLogger

if __name__=='__main__':
    df = pd.read_pickle('../../saved_datasets/df_shl2_bin.pkl')
    multiclass = False
    num_classes = 2

    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data(df, window_size=16, multiclass=multiclass)

    n_features = X_train.shape[2]
    imputer = SimpleImputer(strategy='median')

    # fit on train flattened over time and samples
    X_train_flat = X_train.reshape(-1, n_features)
    imputer.fit(X_train_flat)

    # transform and reshape back
    X_train = imputer.transform(X_train_flat).reshape(X_train.shape)
    X_val  = imputer.transform(X_val.reshape(-1, n_features)).reshape(X_val.shape)
    X_test = imputer.transform(X_test.reshape(-1, n_features)).reshape(X_test.shape)

    print('='*30, 'data was imputed', '='*30)

# ---- Model / tuner setup ----
    input_shape = (X_train.shape[1], X_train.shape[2])
    

    hypermodel = LSTMHyperModel(
        input_shape=input_shape,
        multiclass=multiclass,
        num_classes=num_classes
    )
    print('='*30, 'Hypermodel built', '='*30)
    # choose appropriate tuner objective
    if multiclass:
        tuner_objective = kt.Objective("val_loss", direction="min")
    else:
        tuner_objective = kt.Objective("val_pr_auc", direction="max")

    tuner = kt.Hyperband(
        hypermodel,
        objective=tuner_objective,
        max_epochs=30,
        factor=3,
        directory='tuning_dir',
        project_name='lstm_tuning_shl2_bin'
    )

    # Define a callback to stop training early
    stop_early = EarlyStopping(monitor='val_loss', patience=5)

    print("--- Starting Hyperparameter Search ---")
    # STEP 4: Run the search. This is where the magic happens.
    # The tuner will call the build and fit methods repeatedly.
    tuner.search(
        X_train, y_train,
        validation_data=(X_val, y_val),
        callbacks=[stop_early]
    )

    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    print(f"Best learning rate: {best_hps.get('learning_rate')}")
    print('*'*30, 'search done!', '*'*30)
    print(f"Best batch size: {best_hps.get('batch_size')}")
    print(f"Best units 1: {best_hps.get('units_1')}")
    print(f"Best dropout 1: {best_hps.get('dropout_1')}")
    print(f"Best Class 1 Weight: {best_hps.get('class_1_weight')}")
    # print(f"Best units 2: {best_hps.get('units_2')}")
    # print(f"best dropout 2: {best_hps.get('dropout_2')}")

    # Build the final model with the optimal hyperparameters
    final_model = tuner.hypermodel.build(best_hps)
    best_weight_val = best_hps.get('class_1_weight')
    final_class_weight = {0: 1.0, 1: best_weight_val, 2: 1.0}
    best_batch_size = best_hps.get('batch_size')
    final_model.summary()

    # Train it for a longer duration with your full callbacks
    print("\n--- Training the Best Model ---")
    csv_logger = CSVLogger('training_log_lstm_shl2_bin.csv', append=True)
    tf.random.set_seed(2025)
    history = final_model.fit(
        X_train, y_train,
        epochs=3,
        batch_size=best_batch_size,
        validation_data=(X_val, y_val),
        class_weight=final_class_weight,
        callbacks=[
            EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True),
        csv_logger]
        
    )
    
     # ---- Predict & multiclass metrics ----
    probs = final_model.predict(X_test)  # shape (n_samples, num_classes)
    # ensure correct shape for multiclass
    if probs.ndim == 1:
        # fallback: model returned single-prob (binary); convert to two-column probs
        probs = np.vstack([1.0 - probs, probs]).T

    # binarize labels for metric functions
    y_test_bin = label_binarize(y_test, classes=list(range(num_classes)))  # shape (n_samples, num_classes)

    # Macro ROC AUC (one-vs-rest) and Macro average precision
    try:
        roc_auc_macro = roc_auc_score(y_test_bin, probs, multi_class='ovr', average='macro')
    except ValueError:
        roc_auc_macro = float('nan')  # e.g., if a class is missing in y_test

    try:
        ap_macro = average_precision_score(y_test_bin, probs, average='macro')
    except ValueError:
        ap_macro = float('nan')

    print(f"Test ROC AUC (OVR, macro): {roc_auc_macro:.4f}")
    print(f"Test Average Precision (macro): {ap_macro:.4f}")

    # Hard predictions via argmax
    if multiclass:
        pred_labels = probs.argmax(axis=1)
    else:
        pred_labels = np.squeeze(np.array((probs>0.5).astype('int')))

    # print('pred_labels = \n', pred_labels)

    # Macro F1 and classification report
    f1_macro = f1_score(y_test, pred_labels, average='macro', zero_division=0)
    print(f"Test F1 (macro): {f1_macro:.4f}")
    print("Classification report:\n", classification_report(y_test, pred_labels, zero_division=0))

    # Confusion matrix (rows = true, cols = pred)
    cm = confusion_matrix(y_test, pred_labels, labels=list(range(num_classes)))
    print("Confusion matrix:\n", cm)

    # Define output filename
    output_file = "model_results_shl2_bin.txt"

    with open(output_file, "w") as f:
        # --- Header ---
        f.write("="*30 + " MODEL RESULTS " + "="*30 + "\n\n")
        
        # --- Part A: Best Hyperparameters (if available) ---
        f.write(f"Best Class 1 Weight: {best_hps.get('class_1_weight')}\n")
        f.write(f"Best Learning Rate: {best_hps.get('learning_rate')}\n")
        f.write(f"Best batch size: {best_hps.get('batch_size')}\n")
        f.write(f"Best units 1: {best_hps.get('units_1')}\n")
        f.write(f"Best dropout 1: {best_hps.get('dropout_1')}\n\n")

        # --- Part B: Classification Report ---
        f.write("-" * 20 + " Classification Report " + "-" * 20 + "\n")
        report = classification_report(y_test, pred_labels, zero_division=0)
        f.write(report + "\n\n")
        
        # --- Part C: Confusion Matrix ---
        f.write("-" * 20 + " Confusion Matrix " + "-" * 20 + "\n")
        cm = confusion_matrix(y_test, pred_labels)
        f.write(np.array2string(cm) + "\n\n")

        # --- Part D: Detailed Predictions (Optional but useful) ---
        # This writes: Index | True Label | Pred Label | Probability of Pred Class
        f.write("-" * 20 + " Individual Predictions " + "-" * 20 + "\n")
        if multiclass:
            f.write(f"{'Idx':<6} | {'True':<4} | {'Pred':<4} | {'Prob 0':<4} | {'Prob 1':<4} | {'Prob 2':<4} \n")
        else:
            f.write(f"{'Idx':<6} | {'True':<4} | {'Pred':<4} | {'Prob 0':<4} | {'Prob 1':<4} \n")
        
        if multiclass:
            for i in range(len(y_test)):
                true_lbl = y_test[i]
                pred_lbl = pred_labels[i]
                prob_0 = probs[i][0]
                prob_1 = probs[i][1]
                prob_2 = probs[i][2]
                
                # Mark errors with a star * for easy searching
                marker = " " if true_lbl == pred_lbl else "*"
                
                f.write(f"{i:<6} | {true_lbl:<4} | {pred_lbl:<4} | {prob_0:.4f} | {prob_1:.4f} | {prob_2:.4f} {marker}\n")
        else:
            for i in range(len(y_test)):
                true_lbl = y_test[i]
                pred_lbl = pred_labels[i]
                prob_1 = probs[i][0]
                prob_0 = 1.-prob_1
                
                # Mark errors with a star * for easy searching
                marker = " " if true_lbl == pred_lbl else "*"
                
                f.write(f"{i:<6} | {true_lbl:<4} | {pred_lbl:<4} | {prob_0:.4f} | {prob_1:.4f} {marker}\n")

    print(f"Results saved to {output_file}")


