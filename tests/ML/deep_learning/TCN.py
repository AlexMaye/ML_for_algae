# This model had poor performances and ended up not being used

import numpy as np
import pandas as pd
from scipy.stats import linregress
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, auc, f1_score, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Input, Conv1D, Dropout, Add, ReLU, Dense, BatchNormalization, Flatten, Lambda
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2

import numpy as np
import pandas as pd
from scipy.stats import linregress
from numpy.lib.stride_tricks import sliding_window_view

def slope_intercept(new_features, window, col_name):
    slope_col = col_name + f'_linregress_slope_{window}'  # output column name
    intercept_col = col_name + f'_linregress_intercept_{window}'
    df = pd.DataFrame(index = new_features.index, dtype='float64')
    slopes = pd.Series(index=df.index, dtype='float64')
    intercepts = pd.Series(index=df.index, dtype='float64')
    real_slope = pd.Series(index=df.index, dtype='int8')
    real_intercept = pd.Series(index=df.index, dtype='int8')

    for idx in df.index:
        # window: strictly prior 7 days (exclude current timestamp to avoid leakage)
        window_start = idx - pd.Timedelta(days=int(window[0]))
        mask = (df.index > window_start) & (df.index < idx)
            
        y_window = new_features.loc[mask, col_name].dropna()

        if len(y_window) >= 4:
            x = (y_window.index - y_window.index[0]) / pd.Timedelta(days=1)

            res = linregress(x, y_window.values)
            slopes.loc[idx] = res.slope
            intercepts.loc[idx] = res.intercept
            real_slope.loc[idx] = 1
            real_intercept.loc[idx] = 1
        else:
            slopes.loc[idx] = 0.
            intercepts.loc[idx]= 0.
            real_slope.loc[idx] = 0
            real_intercept.loc[idx] = 0


    # modify original dataframe in-place
    df[slope_col] = slopes
    df[f'{col_name}_real_slope_{window}'] = real_slope
    df[intercept_col] = intercepts
    df[f'{col_name}_real_intercept_{window}'] = real_intercept

    return df.iloc[:, -4:]


def augment_sat():
    sat_df = pd.read_pickle('saved_datasets/sat.pkl')
    chla_col, secchi_col = "sat_Chla", "Secchi"
    sat_df.rename(columns={'Chla (µg/L)': secchi_col}, inplace=True)
    sat_df.rename(columns = {'Secchi (m)': chla_col}, inplace=True)
    sat_df = sat_df.reindex(pd.date_range(sat_df.index.min(), sat_df.index.max(), freq='D'))

    add_features = []
    window = '4D'
    for col in [secchi_col, chla_col]:
        ewm_mean = (
                    sat_df[col]
                    .shift(1)  # exclude current observation
                    .ewm(halflife=window, times=sat_df.index, min_periods=2)
                    .mean()
                    .rename(f"{col}_ewm_{window}_mean")
                    )
        add_features.append(ewm_mean)
    new_features = pd.concat([sat_df] + add_features, axis=1)

    ycol = chla_col + f'_ewm_{window}_mean'
    slope_col = chla_col + '_linregress_slope_5D'  # output column name
    intercept_col = chla_col + '_linregress_intercept_5D'
    df = new_features.copy()
    slopes = pd.Series(index=df.index, dtype='float64')
    intercepts = pd.Series(index=df.index, dtype='float64')
    real_slope = pd.Series(index=df.index, dtype='int8')
    real_intercept = pd.Series(index=df.index, dtype='int8')

    for idx in df.index:
        # window: strictly prior 7 days (exclude current timestamp to avoid leakage)
        window_start = idx - pd.Timedelta(days=7)
        mask = (df.index > window_start) & (df.index < idx)
            
        y_window = df.loc[mask, ycol].dropna()

        if len(y_window) >= 4:
            x = (y_window.index - y_window.index[0]) / pd.Timedelta(days=1)

            res = linregress(x, y_window.values)
            slopes.loc[idx] = res.slope
            intercepts.loc[idx] = res.intercept
            real_slope.loc[idx] = 1
            real_intercept.loc[idx] = 1
        else:
            slopes.loc[idx] = 0.
            intercepts.loc[idx]= 0.
            real_slope.loc[idx] = 0
            real_intercept.loc[idx] = 0


    # modify original dataframe in-place
    new_features[slope_col] = slopes
    new_features['real_slope_sat'] = real_slope
    new_features[intercept_col] = intercepts
    new_features['real_intercept_sat'] = real_intercept

    new_features.drop(columns=[secchi_col, chla_col], inplace=True)

    return new_features

def augment_hydro():
    features_df = pd.read_pickle('saved_datasets/raw_tuv.pkl')

    temp_col, speed_col = "water_temp", "water_speed"
    depth_col = 'Depth (m)'
    features_df.rename(columns={'Temperature (°C)': temp_col, 'speed': speed_col}, inplace=True)

    bins = [-0.1, 5.1, 10.1, np.inf]
    labels = ['0-5m', '5-10m', 'gt10m']
    features_df['depth_zone'] = pd.cut(features_df[depth_col], bins=bins, labels=labels, right=False)
    aggregations = {
            temp_col: ['mean', 'max'],
            speed_col: ['mean', 'std']
        }
    time_col = 'time'
    features_df[time_col] = features_df.index
    overall_stats = features_df.groupby(time_col).agg( aggregations )
    overall_stats.columns = ['_'.join(col) + '_all' for col in overall_stats.columns]

    zoned_aggregations = {
            temp_col: ['min', 'mean']
        }
    zoned_stats = features_df.groupby([time_col, 'depth_zone'], observed=True).agg( zoned_aggregations )
    # Pivot the 'depth_zone' level from the index into columns
    zoned_stats = zoned_stats.unstack(level='depth_zone')
    # Flatten the multi-level column index
    zoned_stats.columns = ['_'.join(col).strip() for col in zoned_stats.columns.values]

    ts_df = pd.concat([overall_stats, zoned_stats], axis=1)

    window = '3D'
    mean_cols = [col for col in ts_df.columns if (('mean' in col) and ('temp' in col))]
    rolling_features = []

    for col in mean_cols:
        new_col_name = f"{col}_{window}_mean"
        temp_df = pd.DataFrame(index=ts_df.index)
        temp_df[new_col_name] = ts_df[col].rolling(window=window, closed='left').mean() 
        rolling_features.append(temp_df)

        rolling_features.append(slope_intercept(ts_df, window, col))

    final_df = pd.concat([ts_df] + rolling_features, axis=1)
    return final_df

    
def augment_weather():
    weather_df = pd.read_pickle('saved_datasets/weather_18-25.pkl')
    weather_df.drop(columns=['air_temp_2m_minh', 'air_temp_2m_maxh',
                             'dew_point_2m_meanh', 'Sunshine_duration_htot_W/m2',
                             'evap_htot'],
                             inplace=True)
    
    aggregations = {
            'air_temp_2m_meanh': 'mean',
            'air_hum_2m_meanh': 'mean',
            'press_alt_meanh': 'mean',
            'rain_sum_1h': 'sum',
            'glob_rad_hmean': 'sum',
            'Diff_rad_hmean': 'sum'
        }
    
    rad = np.deg2rad(weather_df['wind_dir_mean_h'])
    weather_df['x_wind'] = -1*weather_df['wind_speed_mean_h']*np.sin(rad)
    weather_df['y_wind'] = -1*weather_df['wind_speed_mean_h']*np.cos(rad)

    
    windows = ['3h', '3D']
    new_features = []
    for window in windows:
        rolling_features = weather_df.rolling(window=window, closed='left')
        rolling_stats = rolling_features.agg(aggregations)
        rolling_stats.columns = [f"{col}_{window}" for col in rolling_stats.columns]
        new_features.append(rolling_stats)

        sum_x = weather_df['x_wind'].rolling(window, closed='left').sum() #add vectors together
        sum_y = weather_df['y_wind'].rolling(window, closed='left').sum()

        # resultant (vector) wind speed for the window
        count = weather_df['wind_speed_mean_h'].rolling(window, closed='left').count()
        wind_norm = np.linalg.norm(np.stack((sum_x, sum_y), axis = -1), axis = 1)
        normalized_wind_norm = wind_norm/count
        wind_df = pd.DataFrame(data=normalized_wind_norm)
        wind_df.columns=[f'wind_norm_{window}']
        new_features.append(wind_df)

    weather_df.drop(columns=['x_wind', 'y_wind'], inplace=True)
    augmented_df = pd.concat([weather_df] + new_features, axis=1)

    y_array = np.flip(augmented_df[['air_temp_2m_meanh',
                                'air_hum_2m_meanh', 'press_alt_meanh',
                                'Diff_rad_hmean', 'wind_norm_3h']].to_numpy(),
                                axis=0)
    n_features = y_array.shape[1]
    N = len(y_array)
    all_cols = []
    arrays_to_hstack = []
    for i in [3, 72]:
        window = i
        x = np.flip(np.arange(window))
        y_array_3d = sliding_window_view(y_array, [window, n_features]).squeeze()
        
        Sx = np.sum(x)
        Sxx = np.sum(x**2)
        denom = window*Sxx - Sx**2
        sum_y = y_array_3d.sum(axis=1)
        sum_xy = (y_array_3d*x[None, :, None]).sum(axis=1)
        a_3d = (window*sum_xy-Sx*sum_y) / denom
        #a_3d, _, _, _, _ = linregress(x_coords, y_array_3d, axis=1)

        all_cols.extend([
        f"mean_air_temp_{i}h_slope",
        f"mean_humidity_{i}h_slope",
        f"mean_pressure_{i}h_slope",
        f"max_diffuse_rad_{i}h_slope",
        f"wind_norm3h_{i}h_slope",
        ])

        # Don't forget to flip back
        to_pad = N-len(a_3d)
        arr = np.pad(np.flip(a_3d, axis=0), [(to_pad, 0), (0,0)], mode='constant', constant_values=np.nan)
        arrays_to_hstack.append(arr)
    big_array = np.hstack(arrays_to_hstack)
    big_df = pd.DataFrame(big_array, index=augmented_df.index, columns=all_cols)
    augmented_df = pd.concat([augmented_df, big_df], axis=1)

    return augmented_df

def augment_stratification():
    strat_df = pd.read_pickle('saved_datasets/lake_char_augmented.pkl')
    strat_df.drop(columns = ['abrupt_MLD_event'], inplace=True)
    strat_df = strat_df.reindex(pd.date_range(strat_df.index.min(), strat_df.index.max(), freq='10min'))
    mld_nan_mask = strat_df['water_mld_mov_med'].isna()
    tcd_nan_mask = strat_df['water_tcd_mov_med'].isna()
    strat_df.interpolate(inplace=True)
    strat_df.bfill(inplace=True)
    strat_df['real_mld'] = mld_nan_mask.astype(int)
    strat_df['real_cline'] = tcd_nan_mask.astype(int)

    return strat_df

def load_and_merge():
    target = pd.read_pickle('saved_datasets/df_for_ML.pkl')
    target.drop(columns=['param_r_squared'], inplace=True)
    target.set_index(target['time'], inplace=True)
    target.drop(columns=['time'], inplace=True)
    target.index = pd.to_datetime(target.index)

    weather_df = augment_weather()
    weather_df.index = pd.to_datetime(weather_df.index, utc=True)

    tuv_df = augment_hydro()
    tuv_df.index = pd.to_datetime(tuv_df.index, utc=True)

    sat_df = augment_sat()
    #sat_df.index = pd.to_datetime(sat_df.index, utc=True)

    lake_char_df = augment_stratification()
    lake_char_df.index = pd.to_datetime(lake_char_df.index, utc=True)

    merged_df = pd.merge_asof(
    left=target.sort_index(),   # Left DF must be sorted
    right=tuv_df.sort_index(),  # Right DF must be sorted
    left_index=True,
    right_index=True,
    direction='backward',              # Find the closest match in the past
    tolerance=pd.Timedelta('3 hour')  # Optional: only match if within 3 hours
    )

    merged_df = pd.merge_asof(
        left=merged_df.sort_index(),
        right=weather_df.sort_index(),
        left_index=True,
        right_index=True,
        direction='backward',
        tolerance=pd.Timedelta('3 hour')
    )

    merged_df = pd.merge_asof(
        left=merged_df.sort_index(),
        right=lake_char_df.sort_index(),
        left_index=True,
        right_index=True,
        direction='backward',
        tolerance=pd.Timedelta('3 hour')
    )

    merged_df['merge_date'] = merged_df.index.date
    merged_df['merge_date'] = pd.to_datetime(merged_df['merge_date'])

    final_df = pd.merge(
    left=merged_df,
    right=sat_df,
    left_on='merge_date', # Merge using the date column from the left DF
    right_index=True,     # Merge using the index from the right DF
    how='left'            # Keep all rows from the left (chla) DF
    )

    #final_df = create_cyclic_features(final_df, 'time')
    final_df.drop(columns=['merge_date'], inplace=True)
    final_df.interpolate(inplace=True)
    final_df.bfill(inplace=True)

    return final_df

def create_cyclic_features(df, datetime_col_name):
        """
        Creates sine and cosine features for daily and yearly cycles from a datetime column.
        
        Args:
            df (pd.DataFrame): The DataFrame to add features to.
            datetime_col_name (str): The name of the datetime index or column.
            
        Returns:
            pd.DataFrame: The DataFrame with new cyclic features.
        """
        # Ensure the column is in datetime format
        if isinstance(df.index, pd.DatetimeIndex):
            dt_series = df.index
        else:
            dt_series = pd.to_datetime(df[datetime_col_name])

        # --- Daily Cycle ---
        hour = dt_series.hour
        df['hour_sin'] = np.sin(2. * np.pi * hour / 24.)
        df['hour_cos'] = np.cos(2. * np.pi * hour / 24.)

        # --- Annual Cycle ---
        # Use 366 to handle leap years gracefully.
        # The cycle length is consistent.
        dayofyear = dt_series.dayofyear
        df['dayofyear_sin'] = np.sin(2. * np.pi * dayofyear / 366.)
        df['dayofyear_cos'] = np.cos(2. * np.pi * dayofyear / 366.)

        return df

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

def create_tcn(df):
    df = df.sort_index().copy()
    df['time_diff'] = df.index.to_series().diff()
    gap_threshold = pd.Timedelta('49 hours') #groups together measurements that were taken less than 49 hours apart
    df['is_gap'] = df['time_diff'] > gap_threshold
    df['block_id'] = df['is_gap'].cumsum()

    SEQ_LEN = 23          # number of past timesteps in each window (e.g., 24*3h = 3 days if 3h frequency)
    TARGET = 'peaks'          # binary 0/1 column
    DF = df.copy() 
    FEATURES = DF.columns[3:]  # your predictors' column names
    assert ('param_mu' not in FEATURES) and ('max1' not in FEATURES)

    # Interpolate within each block to fill small gaps, but do NOT cross block boundaries:
    #DF[FEATURES] = DF.groupby('block_id')[FEATURES].apply(lambda g: g.interpolate(method='time', limit_direction='both'))
    # After interpolation there may still be NaNs at block edges -> fill by forward/backward within block
    #DF[FEATURES] = DF.groupby('block_id')[FEATURES].apply(lambda g: g.fillna(method='ffill').fillna(method='bfill'))

    # Tell the model if the values are observed or interpolated
    #DF['mask'] = 1.0
    #original_data = df[FEATURES]
    #DF['mask'] = (~original_data.isna().any(axis=1)).astype(float)

    # delta: time since previous observation (in hours). For first row in a block, set a large value or 0.
    DF['delta_hours'] = DF.index.to_series().diff().dt.total_seconds().div(3600.0)
    # for block starts, set delta to large or to the gap size; keep raw gap (useful signal)
    # replace NaN for first row with gap value (time_diff already exists in original df)
    DF['delta_hours'] = DF['delta_hours'].fillna(DF['time_diff'].dt.total_seconds().div(3600.0)).fillna(0.0)
    # log-transform to compress heavy tail
    DF['delta_hours_log'] = np.log1p(DF['delta_hours'])

    FEATURES = list(FEATURES) + ['delta_hours_log']
    FEATURES.remove('time_diff')
    #FEATURES.remove('block_id')

    #DF['time_diff'].fillna(0., inplace=True)
    #print(DF[FEATURES].info())
    
    #arr = DF[FEATURES].values
    #labels = DF[TARGET].values
    X_windows, y_windows = [], []
    #n = len(DF)
    for block in DF['block_id'].unique():
        block_df = DF[DF['block_id'] == block]
        arr = block_df[FEATURES].values
        labels = block_df[TARGET].values
        n = len(block_df)
        
        # Only create windows if the block is long enough
        if n > SEQ_LEN:
            for i in range(n - SEQ_LEN):
                X_windows.append(arr[i:i+SEQ_LEN])
                y_windows.append(labels[i+SEQ_LEN])

    X = np.asarray(X_windows)   # shape (N, SEQ_LEN, n_features)
    y = np.asarray(y_windows)

    split1 = int(len(X) * 0.7)    # train+val cutoff
    split2 = int(len(X) * 0.85)    # val cutoff (inside train part)
    X_train, X_val, X_test = X[:split1], X[split1:split2], X[split2:]
    y_train, y_val, y_test = y[:split1], y[split1:split2], y[split2:]

    # find mask column index to exclude it from scaling
    #mask_idx = FEATURES.index('mask')
    ns_train, ts, nf = X_train.shape

    # fit scaler only on continuous columns (all except mask)
    #cont_cols = [i for i in range(nf) if i != mask_idx]
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, nf))#[:, cont_cols])

    def scale_windows(X_in):
        s = X_in.reshape(-1, nf)
        s = scaler.transform(s)
        return s.reshape(X_in.shape)

    X_train = scale_windows(X_train)
    X_val = scale_windows(X_val)
    X_test = scale_windows(X_test)

    # 4) Build a small dilated causal conv block with residual connection
    def tcn_block(x, filters, kernel_size, dilation_rate, dropout=0.1, l2_reg=5.):
        # Causal conv in Keras: padding='causal' ensures no future leakage
        # Gathers information from far away
        conv = Conv1D(filters, kernel_size, padding='causal',
                    dilation_rate=dilation_rate, kernel_regularizer=l2(l2_reg))(x)
        conv = ReLU()(conv)
        conv = Dropout(dropout)(conv)
        # See how the gathered information interacts with each other
        conv = Conv1D(filters, kernel_size, padding='causal',
                    dilation_rate=1, kernel_regularizer=l2(l2_reg))(conv)
        # project input to match filters if needed
        if x.shape[-1] != filters:
            x = Conv1D(filters, 1, padding='causal')(x)
        res = Add()([x, conv])
        res = ReLU()(res)
        return res

    # Model hyperparams
    filters = 24
    kernel_size = 3
    dilations = [1, 3, 6]   # receptive field: 1 + (k-1)*sum(dilations) = 1 + 2*(10) = 21
    dropout = 0.2

    """ model = Sequential([
        Input(shape=(SEQ_LEN, nf)), # Use an Input layer for clarity
        
        Conv1D(filters=32, kernel_size=3, dilation_rate=1, padding='causal', activation='relu', kernel_regularizer=l2(1e-4)),
        Dropout(0.15),
        BatchNormalization(),
        
        Conv1D(filters=32, kernel_size=3, dilation_rate=2, padding='causal', activation='relu', kernel_regularizer=l2(1e-4)),
        Dropout(0.15),
        BatchNormalization(),
        
        # Add a layer to aggregate sequence information
        Flatten(), # Or GlobalMaxPooling1D()
        
        # Now the final Dense layer for classification
        Dense(1, activation='sigmoid')
    ]) """
    #model.add(Conv1D(filters=64, kernel_size=3, dilation_rate=4, padding='causal', activation='relu'))
    #model.add(BatchNormalization())
    
    inp = Input(shape=(SEQ_LEN, nf))
    x = inp
    for d in dilations:
        x = tcn_block(x, filters, kernel_size, dilation_rate=d, dropout=dropout)
    # Global pooling via taking last timestep feature (causal -> last output depends on full receptive field)
    # Here we take the last timestep (most recent), which is allowed because convs are causal.
    x = Lambda(lambda t: t[:, -1, :])(x)   # Keras supports tensor slicing - returns last time step features
    out = Dense(1, activation='sigmoid')(x)
    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer='adam', loss='binary_crossentropy')

    model.summary()
    #plot_model(model, to_file='tcn_plot.png', show_shapes=True, show_layer_names=True)

    # 5) Training with time-based validation and class weights
    pos = y_train.sum()
    neg = len(y_train) - pos
    class_weight = {0:1.0, 1: 7.}# (neg / max(1, pos))}
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', patience=6, factor=0.5, min_lr=1e-6)
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=60,
        batch_size=32,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1
    )

    # 6) Evaluate on final unseen test
    threshold = choose_threshold(y_val, model.predict(X_val).ravel())
    print(f'chosen threshold = {threshold:.3f}')
    preds = model.predict(X_test).ravel()
    precision, recall, _ = precision_recall_curve(y_test, preds)
    pr_auc = auc(recall, precision)
    pred_labels = (preds >= threshold).astype(int)
    print(f"Test PR-AUC: {pr_auc:.4f}")
    print(f"Test F1: {f1_score(y_test, pred_labels, zero_division=0.):.4f}")
    cm = confusion_matrix(y_test, (preds >= threshold).astype(int), labels=[0,1])
    print("Confusion matrix: \n", cm)

    print('Cheating... \n')
    threshold = choose_threshold(y_test, preds)
    cm = confusion_matrix(y_test, (preds >= threshold).astype(int), labels=[0,1])
    print("Confusion matrix: \n", cm)

    #print('preds = ', preds)

    #for single invocation on cuda:
    # XLA_FLAGS=--xla_gpu_cuda_data_dir=/home/almayer/miniconda3/envs/deep_alga2 python3 TCN.py



if __name__=='__main__':
    df = pd.read_pickle('saved_datasets/df32_for_TCN.pkl')
    create_tcn(df)