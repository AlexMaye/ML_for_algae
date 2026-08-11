import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import itertools

from skimage.color import rgb2gray
from skimage.filters import sobel
import os
import re
from pathlib import Path
from PIL import Image

import optuna
from optuna.samplers import TPESampler

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, accuracy_score, recall_score, 
                             precision_score, confusion_matrix, 
                             average_precision_score, roc_auc_score,
                             brier_score_loss, precision_recall_curve,
                             log_loss)


import lightgbm as lgb

def _parse_datetime_from_filename(filename):
    """
    Extract the first token of form YYYYMMDDTHHMMSS from filename stem.
    Returns a timezone-aware pandas.Timestamp (UTC) or raises ValueError.
    """
    base = Path(filename).stem
    m = re.search(r'(\d{8}T\d{6})', base)
    if not m:
        raise ValueError(f"Could not find datetime token in filename: {filename}")
    # using pandas for convenience and UTC tz
    return pd.to_datetime(m.group(1), format='%Y%m%dT%H%M%S', utc=True)


def df_with_images(df, folder: str = 'images_downloaded', resize=(205, 118)) -> pd.DataFrame:
    """
    Build dataframe by matching each row in `df` (time-indexed) to the best satellite image
    (one per day with highest pixel coverage). Returns df merged with image-derived features.
    """
    # Create a list which contain all the img names
    folder_path = Path(folder)
    filenames = sorted([f for f in os.listdir(folder_path) if f.lower().endswith('.tif')])

    records = []
    W, H = resize

    # Single pass: parse datetime and compute pixel coverage and basic precomputed features
    for fname in filenames:
        try:
            tm = _parse_datetime_from_filename(fname)
        except ValueError:
            # Skip or log
            print(f"Skipping file with no datetime: {fname}")
            continue

        img_path = folder_path / fname
        with Image.open(img_path) as im:
            # Ensure RGB for consistent behavior
            im_rgb = im.convert('RGB').resize((W, H))
            arr = np.array(im_rgb).astype('float64')  # shape (H, W, 3)
            # grayscale 0..1
            gray = rgb2gray(arr / 255.0)
            # pixel coverage: fraction of pixels that are non-zero (or finite)
            nonzero_pixels = np.count_nonzero(np.isfinite(gray) & (gray > 0))
            pixel_coverage = nonzero_pixels / gray.size

            # histogram based on grayscale values mapped to an expected range.
            hist, _ = np.histogram(gray.flatten(), bins=8, range=(0.0, 0.16)) #0.16*255=40.8
            n_pixels = np.nansum(hist)

            # edge strength on grayscale
            edge_strength = np.sum(sobel(gray) > 0.1)

            # mean intensity
            mean_val = np.nanmean(gray)

        records.append({
            'filename': fname,
            'Time': tm,                 # timezone-aware Timestamp (UTC)
            'Pixel_coverage': pixel_coverage,
            'hist': hist,               # keep raw array; we'll expand later
            'n_pixels': n_pixels,
            'edge_strength': int(edge_strength),
            'mean_gray': float(mean_val)
        })

    if not records:
        raise RuntimeError("No valid images found in folder")

    img_df = pd.DataFrame(records)
    # For grouping by calendar day, use local date (no tz) or use UTC date consistently
    img_df['Date'] = img_df['Time'].dt.normalize().dt.date

    # For each Date keep row with maximum Pixel_coverage
    idx = img_df.groupby('Date')['Pixel_coverage'].idxmax()
    keep_df = img_df.loc[idx].copy()
    # set Time as index (sorted) to allow asof merges
    keep_df.sort_values('Time', inplace=True)
    keep_df.set_index('Time', inplace=True)

    # Expand hist arrays into columns
    hist_cols = [f'hist_{i}' for i in range(len(keep_df.iloc[0]['hist']))]
    hist_matrix = np.vstack(keep_df['hist'].values)  # shape (n_rows, n_bins)
    hist_df = pd.DataFrame(hist_matrix, index=keep_df.index, columns=hist_cols)
    hist_df['n_pixels'] = keep_df['n_pixels'].values

    # Compose final right table for merge_asof
    right = pd.concat([
        keep_df[['filename', 'Pixel_coverage', 'edge_strength', 'mean_gray']],
        hist_df
    ], axis=1)

    # Ensure indices sorted by time and left df index is datetime
    df_left = df.sort_index()
    right = right.sort_index()

    # Merge nearest within tolerance 2 days (left index must be datetime)
    merged = pd.merge_asof(
        left=df_left.reset_index(),   # make Time a column for asof to work on
        right=right.reset_index(),    # right has Time column because index was Time
        left_on=df_left.index.name or 'index',   # if df has named index use it; else 'index'
        right_on='Time',
        direction='nearest',
        tolerance=pd.Timedelta('2D')
    )

    # Postprocess: if hist columns exist, good. If not, create placeholders
    return merged

def add_mean_secchi(df: pd.DataFrame, secchi_csv_file: str = '../../Data/satellite_images/geneva_secchi_satellite_summary.csv'):
    """
    for a pandas DataFrame with a 'Datetime' column and a summary file downloaded from Alplakes with mean secchi measurements,
    located in the folder `secchi_csv_file`, adds the mean Secchi measurement to the corresponding dates in `df`.

    Returns:
    - pd.DataFrame with a datetime index and with an additional column containing the corresponding mean Secchi measurements.
    """

    secchi_df = pd.read_csv(secchi_csv_file, sep=',',
                            usecols=[0, 1, 2, 5])
    secchi_df['Datetime'] = pd.to_datetime(secchi_df['Datetime'])
    secchi_df['Date'] = secchi_df['Datetime'].dt.date
    secchi_df_reduced = secchi_df.loc[secchi_df.groupby('Date')['Pixel Coverage (%)'].idxmax()].set_index('Date')
    # drop unwanted columns
    secchi_df_reduced = secchi_df_reduced.drop(columns=['Datetime', 'Satellite', 'Pixel Coverage (%)'], errors='ignore')

    # df: ensure merge_date is date (no tz)
    df = df.copy()
    df['merge_date'] = pd.to_datetime(df['time']).dt.date

    final_df = df.merge(
        secchi_df_reduced, 
        left_on='merge_date', 
        right_index=True, 
        how='left')
    
    final_df.drop(columns=['merge_date'], inplace=True)
    return final_df


def ml_with_images_and_mean_secchi(df: pd.DataFrame, split1=0.729, split2=0.9):
    """
    this function ended up not being used.

    Separates the peak class into two subclasses, shallow peak and deep peak based on the satellite's first optical depth, computed via the
    Secchi depth. 
    `df` is supposed to have a column called 'param_mu' for the peak's depth, 'Secchi_rolling_4D_mean' for the value
    of Secchi depth at one point in the lake, and 'Mean (m)' for the mean values of the entire lake.
    If neither values are available for a date, the value 5 is used instead.
    
    :param df: dataframe with all columns to train an ML model on
    :type df: pd.DataFrame
    :param split1: portion of data to be used for training (first `split1` portion of `df`)
    :type split1: float
    :param split2: portion of data to be used for testing  (last `split2` portion of `df`)
    :type split2: float
    """


    df_for_ml = df.copy()
    df_for_ml['Time'] = df.index

    folder='images_downloaded'

    my_df_with_images = df_with_images(df_for_ml, folder)

    df_with_secchi = add_mean_secchi(my_df_with_images)


    deep_max = np.ones_like(df_with_secchi['max1'].to_numpy(), dtype=np.int8)
    depths = df_with_secchi['param_mu'].to_numpy()
    peak_exists = ~np.isnan(depths)
    deep_max[~peak_exists] = 0
    inv_1_7 = 1.0 / 1.7
    secchi = df_with_secchi['Secchi_rolling_4D_mean'].to_numpy()
    mean_m = df_with_secchi['Mean (m)'].to_numpy()
    locally_not_seen = peak_exists & ~np.isnan(secchi) & (depths > inv_1_7 * secchi)
    globally_not_seen = peak_exists & np.isnan(secchi) & ~np.isnan(mean_m) & (depths > inv_1_7 * mean_m)
    mean_not_seen = peak_exists & np.isnan(secchi) & np.isnan(mean_m) & (depths > 5.)

    deep_max[locally_not_seen | globally_not_seen | mean_not_seen] = 2
    df_with_secchi['deep_max'] = deep_max

    interpolated_df = df_with_secchi.copy()
    interpolated_df['overall_optical_depth'] = (
        (interpolated_df['Secchi_rolling_4D_mean']/1.7)
        .fillna(interpolated_df['Mean (m)']/1.7)
        .fillna(5.0)
    )

    df_for_ml = interpolated_df.reset_index(drop=True, inplace=False)
    df_for_ml = df_for_ml[df_for_ml['deep_max']!=0]
    labels = df_for_ml['deep_max']
    xtrain = df_for_ml.drop(columns = ['peaks', 'max1', 'param_mu', 'deep_max', 'time', 'window_turbid', 'sat_turbid',
                                       'Time_x', 'Time_y', 'filename', ],
                             axis=1)
    xtrain.rename({'Mean (m)': 'secchi_mean'}, axis = 1, inplace=True)
    split1_idx = int(len(df_for_ml)*split1)
    split2_idx = int(len(df_for_ml)*split2)
    x_train, y_train = xtrain.iloc[:split1_idx], labels[:split1_idx]
    x_val, y_val = xtrain.iloc[split1_idx:split2_idx], labels[split1_idx:split2_idx]
    x_test, y_test = xtrain.iloc[split2_idx:], labels[split2_idx:]
    feature_names = list(x_train.columns)

    return df_for_ml, x_train, y_train, x_val, y_val, x_test, y_test, feature_names


def predict_by_half_month(x_train, y_train, x_test,
                          days_in_year=365,
                          day_index_zero_based=False,
                          tie_breaker=0):
    """
    Predict 1 for a test row if the majority of training rows that fall
    in the same half-month have label 1, otherwise 0. <br>
    A half month is defined as 1-15 and 16-month's end

    Parameters
    ----------
    x_train : DataFrame-like with columns 'dayofyear_sin' and 'dayofyear_cos'
    y_train : 1D array-like of 0/1, same length as x_train
    x_test  : DataFrame-like with columns 'dayofyear_sin' and 'dayofyear_cos'
    days_in_year : 365 or 366 -- must match how sin/cos were generated
    day_index_zero_based : True if the original encoding used day_index in [0..days_in_year-1],
                          False if it used day_of_year in [1..days_in_year]
    tie_breaker : 0 or 1 used when a half-month has exactly 50% ones

    Returns
    -------
    y_pred : ndarray of 0/1 predictions for x_test
    """
    # helper: get sin/cos arrays
    def _get_sc(df):
        s = np.asarray(df['dayofyear_sin']).astype(float)
        c = np.asarray(df['dayofyear_cos']).astype(float)
        return s, c

    s_train, c_train = _get_sc(x_train)
    s_test, c_test = _get_sc(x_test)
    y_train = np.asarray(y_train).astype(int)

    # reconstruct angles in [0, 2π)
    ang_train = np.mod(np.arctan2(s_train, c_train), 2.0 * np.pi)
    ang_test  = np.mod(np.arctan2(s_test,  c_test),  2.0 * np.pi)

    # convert angle -> day index
    # day_frac in [0,1)
    frac_train = ang_train / (2.0 * np.pi)
    frac_test  = ang_test  / (2.0 * np.pi)

    if day_index_zero_based:
        day_idx_train = np.floor(frac_train * days_in_year).astype(int)   # 0..days_in_year-1
        day_idx_test  = np.floor(frac_test  * days_in_year).astype(int)
        day_of_year_train = day_idx_train + 1
        day_of_year_test  = day_idx_test  + 1
    else:
        # original encoding used 1..days_in_year
        day_idx_train = np.floor(frac_train * days_in_year).astype(int)  # 0..days_in_year-1
        day_idx_test  = np.floor(frac_test  * days_in_year).astype(int)
        day_of_year_train = day_idx_train + 1
        day_of_year_test  = day_idx_test  + 1

    # convert day_of_year to half-month bins 0..23
    year_for_calendar = 2016 if days_in_year == 366 else 2019
    base = pd.Timestamp(f"{year_for_calendar}-01-01")            # single Timestamp (scalar)
    deltas_train = pd.to_timedelta(day_of_year_train - 1, unit='D')
    deltas_test  = pd.to_timedelta(day_of_year_test  - 1, unit='D')

    ts_train = base + deltas_train   # works because base is a scalar Timestamp
    ts_test  = base + deltas_test

    months_train = ts_train.month
    days_train   = ts_train.day
    months_test  = ts_test.month
    days_test    = ts_test.day

    half_train = (months_train - 1) * 2 + (days_train > 15).astype(int)
    half_test  = (months_test  - 1) * 2 + (days_test  > 15).astype(int)


    # compute majority (mean) per half-month based on training data
    df_train = pd.DataFrame({'half': half_train, 'y': y_train})
    agg = df_train.groupby('half')['y'].agg(['sum', 'count'])
    agg['mean'] = agg['sum'] / agg['count']

    # mapping for quick lookup
    half_to_mean = agg['mean'].to_dict()

    # global fallback majority (use tie_breaker policy for exact 0.5)
    global_mean = y_train.mean()
    if global_mean > 0.5:
        global_majority = 1
    elif global_mean < 0.5:
        global_majority = 0
    else:
        global_majority = int(tie_breaker)

    # predict for each test sample
    y_pred = np.empty(len(half_test), dtype=int)
    for i, h in enumerate(half_test):
        if h in half_to_mean:
            m = half_to_mean[h]
            if m > 0.5:
                y_pred[i] = 1
            elif m < 0.5:
                y_pred[i] = 0
            else:
                y_pred[i] = int(tie_breaker)
        else:
            # no training samples in that half-month bin: fallback to global majority
            y_pred[i] = global_majority

    return y_pred

def choose_threshold(y_val_prob: np.ndarray, y_cv: np.ndarray):
    """
    Chooses a threshold for binary classification from a validation set, that either maximises accuracy, F1 score or youden.
    
    :param y_val_prob: computed probabilities of x_val
    :type y_val_prob: np.ndarray
    :param y_cv: correctly labelled validation y
    :type y_cv: np.ndarray
    """
    
    thresholds = np.linspace(0., 1., 101)
    best_by_f1 = {'th': None, 'f1': -1.}
    best_by_acc = {'th': None, 'acc': -1.}
    best_by_youden = {'th': None, 'youden': -1.}
    results = []
    for t in thresholds:
        pred = (y_val_prob > t).astype(int)
        acc  = accuracy_score(y_cv, pred)
        f1   = f1_score(y_cv, pred, zero_division=0)
        prec = precision_score(y_cv, pred, zero_division=0)
        rec  = recall_score(y_cv, pred, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_cv, pred).ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0. else 0.0
        youden = rec - (fp / (fp + tn)) if (fp + tn) > 0. else rec  # tpr - fpr

        results.append((t, acc, f1, prec, rec, spec, youden))

        if f1 > best_by_f1['f1']:
            best_by_f1.update({'th': t, 'f1': f1})
        if acc > best_by_acc['acc']:
            best_by_acc.update({'th': t, 'acc': acc})
        if youden > best_by_youden['youden']:
            best_by_youden.update({'th': t, 'youden': youden})

    print(f"validation set Best F1: {best_by_f1}")
    print("validation set Best Accuracy:", best_by_acc)
    print("validation set Best Youden J:", best_by_youden)

    return best_by_f1['th'], best_by_acc['th'], best_by_youden['th'] 

def extract_features(images, bins_per_channel=8, range=(0, 45)):
    """
    detects edges and computes histogram of values for pictures in `images`
    
    :param images: list of images
    :param bins_per_channel: number of bins to aggregate values of images in
    :param range: range of the values of the image

    Returns:
    numpy array with all features.
    """
    
    features=[]
    
    for img in images:
        
        # Color histogram for each of the 3 RGB channels
        hist_features=[]
        
        # If image have RGB channal 
        
        if img.ndim == 3 and img.shape[2] == 3:
            
            for c in range(3):
                hist, _ =np.histogram(img[:,:,c], bins=bins_per_channel, 
                                      range=(0, 255))
                hist_features.extend(hist)
                
            gray_img=rgb2gray(img)
            
        else:
            
            hist, _ = np.histogram(img, bins=bins_per_channel, 
                                       range=range)
            hist_features.extend(hist)
                
            gray_img = img
                
        
        # Edge detection on grayscale image
        edges=sobel(gray_img)
        edge_strength=np.sum(edges > 0.1)
        
        # Merging features
        features.append(hist_features+[edge_strength])
    
    return np.array(features, dtype=np.float32)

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

def nested_cross_validation(X, y, cat_indices, n_outer_splits=5):
    """
    Using a HistogramGradientBoostingClassifier, provides metrics for succesive training and evaluation using cross validation.
    Hyperparameters are searched for on each successive training and validation set using the optimize_hp_hgb() function.

    The function returns several metrics for each fold.
    
    :param X: features
    :param y: labels
    :param cat_indices: name of categorical indices
    :param n_outer_splits: number of splits for the cross validation
    """
    # 1. The Outer Loop (Splitting for unbiased evaluation)
    outer_cv = TimeSeriesSplit(n_splits=n_outer_splits)
    
    outer_scores = []
    outer_auc = []
    
    print(f"Starting Nested CV with {n_outer_splits} outer folds...")
    
    for i, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
        print(f"\n--- Outer Fold {i+1} / {n_outer_splits} ---")
        
        # Create the Outer Train and Outer Test sets
        X_outer_train, X_outer_test = X.iloc[train_idx], X.iloc[test_idx]
        y_outer_train, y_outer_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # 2. The Inner Loop (Hyperparameter Optimization)
        # We pass ONLY the Outer Train data to Optuna
        # Optuna will do its own internal CV splitting on this data
        study = optimize_hp_hgb(
            X_outer_train.iloc[:-2, :], 
            y_outer_train.iloc[:-2], 
            X_outer_train.iloc[-2:, :],
            y_outer_train.iloc[-2:],
            cat_indices, 
            n_splits=3,  # Internal splits for Optuna
            n_runs=20    # Keep trials lower to save time
        )
        
        # Process params (class weights etc) similar to your original code
        final_params = study.best_params.copy()
        #final_params['class_weight'] = {0: 1.0, 1: float(final_params.pop('pos_weight'))}
        final_params['categorical_features'] = cat_indices
        
        # 3. Refit and Evaluate
        # Train on the ENTIRE Outer Train chunk with best params
        clf = HistGradientBoostingClassifier(**final_params)
        clf.fit(X_outer_train, y_outer_train)
        
        # Evaluate on the unseen Outer Test chunk
        probs = clf.predict_proba(X_outer_test)[:, 1]
        score = average_precision_score(y_outer_test, probs)
        auc = roc_auc_score(y_outer_test, probs)
        
        train_pos_rate = y_outer_train.mean()
        test_pos_rate = y_outer_test.mean()

        print(f"Fold {i+1}:")
        print(f"  Train Pos Rate: {train_pos_rate:.2%}")
        print(f"  Test Pos Rate : {test_pos_rate:.2%}") 
        print(f"  AP Score      : {score:.4f}")
        print(f"  AUC Score      : {auc:.4f}")
        outer_scores.append(score)
        outer_auc.append(auc)

    return outer_scores, outer_auc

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

def optimize_lr(x_train, y_train, x_val, y_val, n_splits=3, n_runs=50, multiclass=False):
    """
    Looks for optimal hyperparameters of a logistic regression classifier, given a test and a validation set.
    The hyperparameter search is done via walk forward cross validation with `n_splits` splits on the concatenated 
    `x_train` and `x_val` by Optuna's Tree Parzen Estimator (TPE).

    The objective is to maximise roc auc.
    """
    
    X_full = pd.concat([x_train, x_val], axis=0).reset_index(drop=True)
    y_full = pd.concat([y_train, y_val], axis=0).reset_index(drop=True)

    def objective(trial):
        # LR Hyperparameters
        # We tune C (Inverse regularization strength). Smaller C = Stronger Regularization
        c_value = trial.suggest_float("C", 1e-4, 10.0)
        l1_ratio = trial.suggest_float("l1_ratio", 0.0, 1.0) # Mixing parameter for ElasticNet
        if not multiclass:
            # Binary: single positive weight multiplier for class 1
            weight_mult = trial.suggest_float("pos_weight", 1.0, 5.0)
            class_weight = {0: 1.0, 1: float(weight_mult)}
        else:
            # Multiclass (3 classes assumed: 0,1,2): separate weight multipliers for classes 1 and 2
            weight_mult_1 = trial.suggest_float("pos_weight_1", 1.0, 5.0)
            weight_mult_2 = trial.suggest_float("pos_weight_2", 1.0, 5.0)
            class_weight = {0: 1.0, 1: float(weight_mult_1), 2: float(weight_mult_2)}

        # PIPELINE: Impute -> Scale -> Model
        # Scaling is MANDATORY for Logistic Regression
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()), 
            ('clf', LogisticRegression(
                solver='saga',          # Supports ElasticNet
                penalty='elasticnet',   # Allows mixing L1 (feature selection) and L2
                l1_ratio=l1_ratio,
                C=c_value,
                class_weight=class_weight,
                max_iter=10000,    # High max_iter to ensure convergence
                random_state=2025
            ))
        ])

        tscv = TimeSeriesSplit(n_splits=n_splits)
        fold_scores = []

        for train_idx, val_idx in tscv.split(X_full, y_full):
            X_t, X_v = X_full.iloc[train_idx], X_full.iloc[val_idx]
            y_t, y_v = y_full[train_idx], y_full[val_idx]

            pipeline.fit(X_t, y_t)
            probs = pipeline.predict_proba(X_v)
            
            try:
                if not multiclass:
                    # binary: use class 1 probability
                    score = roc_auc_score(y_v, probs[:, 1])
                else:
                    # multiclass: use one-vs-rest macro AUC (requires prob matrix)
                    score = roc_auc_score(y_v, probs, multi_class='ovr', average='macro')
            except ValueError:
                # Handle edge case where fold has only 1 class (or other issues)
                score = 0.5 
                
            fold_scores.append(score)

        return np.mean(fold_scores)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=2025))
    study.optimize(objective, n_trials=n_runs)
    return study

def optimize_lightgbm(x_train, y_train, x_val, y_val, n_splits=3, n_runs=25, multi_class = False, study_name='lgbm_hpsearch', storage_path=None):
    """
    Looks for optimal hyperparameters of a lightgbm classifier, given a test and a validation set.
    The hyperparameter search is done via walk forward cross validation with `n_splits` splits on the concatenated 
    `x_train` and `x_val` by Optuna's Tree Parzen Estimator (TPE).

    The objective is to maximise roc auc and minimise logloss.
    """

    X_train_full = pd.concat([x_train, x_val], axis=0).reset_index(drop=True)
    y_train_full = pd.concat([y_train, y_val], axis=0).reset_index(drop=True)
    if storage_path is None:
        storage = f"sqlite:///{study_name}.db"
    else:
        storage = storage_path

    def objective(trial, X, y, n_splits=3, random_state=2025):
        
        params={
            # --- parameters to tune ---
            'num_leaves': trial.suggest_int('num_leaves', 6, 64),
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.2),
            'min_child_samples': trial.suggest_int('min_child_samples', 15, 100),
            'lambda_l1': trial.suggest_float('lambda_l1', 0., 10.0),
            'lambda_l2': trial.suggest_float('lambda_l2', 0., 10.0),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.3, 1.0, step=0.025),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.3, 1.0, step=0.025),
            'bagging_freq': trial.suggest_int('bagging_freq', 0, 10),
            #'scale_pos_weight': trial.suggest_float('scale_pos_weight', 1., 5.),
            'boosting_type': 'gbdt',
            'seed': random_state,
            'verbosity': -1,
            'max_depth': 6,
            'feature_pre_filter': False,
        }
        if multi_class:
            params.update({
            # --- fixed parameters ---
            'objective': 'multiclass',
            'metric': 'multi_logloss',
            'num_classes': 3,
            'is_unbalance': True
            })
        else:
            params.update({
            # --- fixed parameters ---
            'objective': 'binary',
            'metric': 'auc',
            'is_unbalance': True})

        num_boost_round= trial.suggest_int("num_boost_round", 3, 54)

        tscv = TimeSeriesSplit(n_splits=n_splits)
        fold_aucs = []
        fold_aps = []
        fold_metrics = []
        fold_log_loss = []
        # TimeSeriesSplit: folds are in chronological order, no shuffling
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X, y), 1):
            X_train, y_train = X.iloc[train_idx], y[train_idx]
            X_val, y_val = X.iloc[val_idx], y[val_idx]

            dtrain = lgb.Dataset(X_train, label=y_train)
            dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)

            # Use pruning callback to stop unpromising trials early
            # LightGBM reports metric name 'auc' here, which we pass into the callback
            gbm = lgb.train(
                params,
                dtrain,
                valid_sets=[dval],
                num_boost_round=num_boost_round,
                #callbacks=[LightGBMPruningCallback(trial, "auc")]
            )

            # predict using best iteration
            y_pred = gbm.predict(X_val)#, num_iteration=gbm.best_iteration)
            fold_auc = roc_auc_score(y_val, y_pred, multi_class='ovr', average='macro')
            fold_aucs.append(fold_auc)
            ap = average_precision_score(y_val, y_pred, average='macro')
            #fold_aps.append(ap)
            fold_dict = {
                'fold': fold,
                'ap': ap,
                'auc': fold_auc
            }
            fold_metrics.append(fold_dict)
            ll = log_loss(y_val, y_pred)
            fold_log_loss.append(ll)

        mean_auc = float(np.median(fold_aucs))

        # Store fold-level metrics in the trial
        trial.set_user_attr("fold_metrics", fold_metrics)

        return mean_auc, np.median(fold_log_loss)

    
    # create study
    sampler = TPESampler(seed=2025)
    study = optuna.create_study(directions=["maximize", "minimize"], sampler=sampler, storage=storage, load_if_exists=True)
    func = lambda trial: objective(trial, X_train_full, y_train_full, n_splits=n_splits, random_state=2025)
    remaining = max(0, n_runs - len(study.trials))
    if remaining > 0:
        study.optimize(func, n_trials=remaining, show_progress_bar=False)
    else:
        print(f"Study '{study_name}' already has {len(study.trials)} trials; no new trials run.")
    return study

def nested_cv_random_forest(X, y, n_outer_splits=5, n_inner_splits=3, n_trials=30):
    """
    Performs Nested Cross-Validation for Random Forest.
    Includes Imputation (No scaling needed for RF).
    """
    
    print(f"Starting Nested CV for RANDOM FOREST (Outer={n_outer_splits}, Inner={n_inner_splits})")
    
    
    outer_cv = TimeSeriesSplit(n_splits=n_outer_splits)
    outer_results = []

    for i, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
        # --- 1. OUTER SPLIT ---
        X_outer_train, X_outer_test = X.iloc[train_idx], X.iloc[test_idx]
        y_outer_train, y_outer_test = y.iloc[train_idx], y.iloc[test_idx]

        # --- 2. INNER LOOP ---
        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 25, 200),
                "max_depth": trial.suggest_int("max_depth", 3, 9), # Restrict depth for small data
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 15),
                "max_features": trial.suggest_float("max_features", 0.1, 0.8),
                "class_weight_opt": trial.suggest_categorical("cw", ["balanced", "subsample", "none"])
            }
            
            cw = None if params['class_weight_opt'] == "none" else \
                 ("balanced_subsample" if params['class_weight_opt'] == "subsample" else "balanced")

            
            rf = RandomForestClassifier(
                    n_estimators=params['n_estimators'],
                    max_depth=params['max_depth'],
                    min_samples_split=params['min_samples_split'],
                    max_features=params['max_features'],
                    class_weight=cw,
                    random_state=2025
                )
            
            tscv_inner = TimeSeriesSplit(n_splits=n_inner_splits)
            fold_aucs = []
            
            for t_idx, v_idx in tscv_inner.split(X_outer_train, y_outer_train):
                X_t, X_v = X_outer_train.iloc[t_idx], X_outer_train.iloc[v_idx]
                y_t, y_v = y_outer_train.iloc[t_idx], y_outer_train.iloc[v_idx]
                
                rf.fit(X_t, y_t)
                if len(np.unique(y_v)) < 2: continue
                preds = rf.predict_proba(X_v)[:, 1]
                fold_aucs.append(roc_auc_score(y_v, preds))
            
            return np.mean(fold_aucs) if fold_aucs else 0.5

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials)
        best_params = study.best_params
        
        # --- 3. FINAL EVALUATION ---
        cw_final = None if best_params['cw'] == "none" else \
                   ("balanced_subsample" if best_params['cw'] == "subsample" else "balanced")
        
        final_rf = RandomForestClassifier(
                n_estimators=best_params['n_estimators'],
                max_depth=best_params['max_depth'],
                min_samples_split=best_params['min_samples_split'],
                max_features=best_params['max_features'],
                class_weight=cw_final,
                random_state=2025
            )
        
        final_rf.fit(X_outer_train, y_outer_train)
        probs = final_rf.predict_proba(X_outer_test)[:, 1]

        auc = roc_auc_score(y_outer_test, probs)
        ap = average_precision_score(y_outer_test, probs)
        
        train_pos_rate = y_outer_train.mean()
        test_pos_rate = y_outer_test.mean()

        print(f"Fold {i+1}:")
        print(f"  Train Pos Rate: {train_pos_rate:.2%}")
        print(f"  Test Pos Rate : {test_pos_rate:.2%}") 
        print(f"  AP Score      : {ap:.4f}")
        print(f"  AUC Score      : {auc:.4f}")

        preds_hard = (probs > 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_outer_test, preds_hard).ravel()
        print(f"TP: {tp}, FP: {fp} (False Alarms), TN: {tn}, FN: {fn}")
        print(f"Precision at 0.5 threshold: {tp / (tp+fp) if (tp+fp)>0 else 0:.4f}")

        results_df = pd.DataFrame({'actual': y_outer_test, 'prob': probs})
        top_15 = results_df.sort_values(by='prob', ascending=False).head(15)
        print("\nTop 15 High Confidence Predictions:")
        #print(top_15)
        print(f"Precision @ Top 15: {top_15['actual'].mean():.2f}")

        # 3. Calibration check
        brier = brier_score_loss(y_outer_test, probs)
        print(f"Brier Score (lower is better): {brier:.4f}")
        

        if i == 1: # Fold 2 (index 1)
            fig, ax = plt.subplots(1, 2, figsize=(12, 5))
            
            # Precision-Recall Curve
            precision, recall, _ = precision_recall_curve(y_outer_test, probs)
            ax[0].plot(recall, precision, marker='.', label='RF')
            # Plot baseline (prevalence)
            ax[0].axhline(y=test_pos_rate, color='r', linestyle='--', label=f'Baseline ({test_pos_rate:.2f})')
            ax[0].set_title(f"Fold 2 PR Curve (AP={ap:.3f})")
            ax[0].set_xlabel('Recall')
            ax[0].set_ylabel('Precision')
            ax[0].legend()
            
            # Probability Histogram
            ax[1].hist(probs[y_outer_test==0], bins=20, alpha=0.5, label='No Bloom', density=True)
            ax[1].hist(probs[y_outer_test==1], bins=20, alpha=0.5, label='Bloom', density=True)
            ax[1].set_title("Probability Distribution")
            ax[1].set_xlabel("Predicted Probability")
            ax[1].legend()
            
            plt.show()

            fold2_df = pd.DataFrame({'actual': y_outer_test, 'prob': probs}).sort_index()

            plt.figure(figsize=(15, 5))
            plt.plot(fold2_df.index, fold2_df['actual'], label='Actual', color='black', alpha=0.3)
            plt.plot(fold2_df.index, fold2_df['prob'], label='Predicted Prob', color='red', alpha=0.7)
            plt.title("Fold 2 Timeline Analysis")
            plt.legend()
            plt.show()
                    
        outer_results.append({'auc': auc, 'ap': ap, 'train pos rate': train_pos_rate, 'test pos rate': test_pos_rate})

    return pd.DataFrame(outer_results)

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

def parse_probs_from_file(path):
    """
    This function is meant to be used to get probabilites computed by the provided lstm model and
    written to a .txt file located in `path`.
    This function will fail if the file format is not adequate.
    
    :param path: location of the file with probabilites computed by lstm.
    """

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