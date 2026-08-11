import matplotlib.pyplot as plt
from data_classes.time_series_class import TimeSeries
import pandas as pd
import numpy as np
from scipy.stats import linregress
from numpy.lib.stride_tricks import sliding_window_view
import math

class TUVTimeSeries(TimeSeries):
    """
    An abstract class meant to plot profiles and compute aggregations on a pd.DataFrame called `self.df` containing columns 
    with time stamps, depth measurements as well as water temperature and speed. The name of these columns should be stored in the attributes `self.time`,
    `self.depth`, `self.temperature` and `self.speed`.
    """

    def plot_by_day(self, measurement_ids: list, cols_to_plot: list, depth_limit: float = 60.):
        df=self.df
        filtered_df = df[df['measurement_id'].isin(measurement_ids)]
        
        for measurement_id in measurement_ids:
            plt.figure(figsize=(10, 5))
            subset = filtered_df[filtered_df['measurement_id'] == measurement_id]
            subset = subset[subset[self.depth] <= depth_limit]
            for col in cols_to_plot:
                plt.plot(subset[self.depth], subset[col], label=col)
            plt.xticks(subset[self.depth][::max(1,int(len(subset[self.depth])/10.))])  # Set x-ticks to the depth values
            specific_date = subset[self.time].iloc[0]
            plt.title(f'Chla Measurements and Interpolated Values for {specific_date.strftime("%d-%m-%Y %H:%M:%S")}')

            plt.xlabel('Depth')
            #plt.ylabel('Chla')
            plt.legend()
            plt.show()

    def _window_to_hours(self, window_str):
        sampling_interval_hours = 3
        hours = pd.Timedelta(window_str).total_seconds() // 3600
        count = int(hours / sampling_interval_hours)
        if count<1:
             raise ValueError(f"window {window_str} is smaller than sampling interval")
        return count
    
    def _compute_slopes_for_window(self, y_array, window_hours):
        """
        y_array: numpy array shape (N, n_series)
        window_hours: integer number of rows per window (e.g. 12, 24, 96)
        returns: numpy array shape (N, n_series) with slopes aligned to same index
                (first window_hours-1 rows are np.nan)
        """
        N, n_series = y_array.shape
        w = int(window_hours)
        if w <= 1:
            raise ValueError("window must be >= 2")

        # sliding windows -> shape (n_windows, w, n_series) where n_windows = N - w + 1
        yw = sliding_window_view(np.flip(y_array, axis=0), (w, n_series)).squeeze()  # (n_windows, w, n_series)
        # check shape
        if yw.ndim == 2:  # happens when n_series == 1
            yw = yw[:, :, np.newaxis]

        x = np.flip(np.arange(w, dtype=float)) * 3 #3-hourly measurements
        n = w
        Sx = x.sum()
        Sxx = (x * x).sum()
        denom = n * Sxx - Sx * Sx
        if denom == 0:
            raise ValueError("invalid x values lead to zero denominator")

        # sums along window axis
        sum_y = yw.sum(axis=1)                  # (n_windows, n_series)
        sum_xy = (yw * x[None, :, None]).sum(axis=1)  # (n_windows, n_series)

        slopes = (n * sum_xy - Sx * sum_y) / denom  # (n_windows, n_series)

        # align to original index: pad the top with NaNs (w-1 rows)
        pad = N - slopes.shape[0]  # equals w-1
        padded = np.vstack([np.full((pad, n_series), np.nan), np.flip(slopes, axis=0)])  # shape (N, n_series)
        return padded


    def rolling_stats(self, df: pd.DataFrame, shallow_lim: float = 5.1, mid_lim: float = 10.1, deep_lim: float=20.1, very_deep_lim: float=30.1)-> pd.DataFrame:
        """
        Aggregates statistics of the given TUVTimeSeries DataFrame. The DataFrame is assumed to have a speed column, a temperature column, a 
        depth column and a time column. A new DataFrame with one row per measurement will be returned.
        """

        time_col, depth_col = self.time, self.depth
        temp_col, speed_col = "water_temp", "water_speed"
        u_col, v_col = 'wu', 'wv'
        features_df = df.copy()
        features_df.rename(columns={self.temperature: temp_col, self.speed: speed_col}, inplace=True) #Remove space and special characters for lightgbm
        features_df.rename(columns={self.u: u_col, self.v: v_col}, inplace=True)
        features_df.sort_values(by=[time_col, depth_col])
        features_df[time_col] = pd.to_datetime(features_df[time_col])
        features_df = features_df.set_index(time_col).sort_index()


        
        # Define the aggregations we want for each measurement
        aggregations = {
            temp_col: ['mean', 'max', 'min'],
            speed_col: ['mean', 'std', 'max']
        }

        def current_direction_from_arrays(u, v):
            u = np.asarray(u, dtype=float)
            v = np.asarray(v, dtype=float)
            if np.all(np.isnan(u)) or np.all(np.isnan(v)):
                return np.nan, np.nan
            sum_u = np.nansum(u)
            sum_v = np.nansum(v)
            vector_norm = np.sqrt(sum_u**2 + sum_v**2)
            total_current_speed = np.nansum(np.sqrt(np.square(u) + np.square(v)))
            consistency = vector_norm / total_current_speed if total_current_speed > 0. else np.nan
            return vector_norm, consistency

        # wrapper that returns a Series so groupby.apply yields a 2-col DataFrame
        def current_direction_group(group):
            vec, cons = current_direction_from_arrays(group[u_col].values, group[v_col].values)
            return pd.Series({'vector_norm': vec, 'consistency': cons})

        bins = [-0.1, shallow_lim, mid_lim, deep_lim, very_deep_lim, np.inf]
        labels = ['0-5m', '5-10m', '10-20m', '20-30m', 'gt30m']
        features_df['depth_zone'] = pd.cut(features_df[depth_col], bins=bins, labels=labels, right=False)

        # First, get overall stats for the whole water column
        overall_stats = features_df.groupby(time_col).agg( aggregations )
        overall_stats.columns = ['_'.join(col) + '_all' for col in overall_stats.columns]
        overall_stats.drop(columns=[col for col in overall_stats.columns if (('max' in col or 'median' in col) and 'temp' in col and 'all' in col) ],
                           inplace=True)

        overall_dir = features_df.groupby(time_col).apply(current_direction_group, include_groups=False)

        # rename columns and join into overall_stats
        overall_dir = overall_dir.rename(columns={
            'vector_norm': 'water_current_vector_norm_all',
            'consistency': 'water_current_consistency_all'
        })

        overall_stats = overall_stats.join(overall_dir, how='left')

        # Second, get stats per depth zone
        zoned_aggregations = {
            temp_col: ['max', 'min'],
            speed_col: ['mean', 'std', 'max'],
            u_col: 'mean',
            v_col: 'mean'
        }

        zoned_stats = features_df.groupby([time_col, 'depth_zone'], observed=True).agg( zoned_aggregations )
        # Pivot the 'depth_zone' level from the index into columns
        pivoted = zoned_stats.unstack(level='depth_zone')
        # Flatten the multi-level column index
        pivoted.columns = ['_'.join(col).strip() for col in pivoted.columns.values]

        u_surf = pivoted[f'{u_col}_mean_0-5m']
        v_surf = pivoted[f'{v_col}_mean_0-5m']
        u_deep = pivoted[f'{u_col}_mean_5-10m']
        v_deep = pivoted[f'{v_col}_mean_5-10m']
        
        # Calculate Shear (Vectorized)
        # This handles NaNs automatically (result will be NaN if either layer is missing)
        delta_u = u_surf - u_deep
        delta_v = v_surf - v_deep
        pivoted['water_shear_0-5m_vs_5-10m'] = np.sqrt(delta_u**2 + delta_v**2)

        zoned_dir = features_df.groupby([time_col, 'depth_zone'], observed=True).apply(
        current_direction_group, include_groups=False)

        # 'zoned_dir' is a DataFrame with MultiIndex (time, depth_zone)
        # unstack depth_zone so each zone becomes a column block
        zoned_dir_un = zoned_dir.unstack(level='depth_zone')  # columns are MultiIndex: (metric, zone)
        new_cols = []
        for metric, zone in zoned_dir_un.columns:
            new_cols.append(f"{metric}_{zone}")
        zoned_dir_un.columns = new_cols
        zoned_stats = pivoted.join(zoned_dir_un, how='left')

        ts_df = pd.concat([overall_stats, zoned_stats], axis=1)
        ts_df.drop(columns=[col for col in ts_df.columns if ('water_speed' in col) and ( ('20-30m' in col) or ('max' in col and 'all' not in col) )], inplace=True) #not enough observations in this area
        ts_df.drop(columns=[col for col in ts_df.columns if 'consistency' in col], inplace=True)
        rolling_features = []

        time_windows = ['8D']#, '16D']
        rolling_interval = 'both'
    
        # We will calculate rolling means for all the 'mean' columns we just created
        mean_cols = [col for col in ts_df.columns if 'mean' in col]

        for window in time_windows:
            for col in mean_cols:
                # Create a new column name for the rolling feature
                new_col_name = f"{col}_rolling_{window}_mean"
                
                # Calculate the rolling mean and store it in a temporary DataFrame
                temp_df = pd.DataFrame(index=ts_df.index)
                temp_df[new_col_name] = ts_df[col].rolling(window=window, closed=rolling_interval).mean() 
                rolling_features.append(temp_df)
                
        # Combine everything into the final DataFrame
        final_df = pd.concat([ts_df] + rolling_features, axis=1)

        # Temperature differences between depth zones
        diff_temp_cols = {} #We create a dictionary because it is faster to concatenate everything at once rather than inserting new cols one by one
        for i, label in enumerate(labels):
            name = f"water_temp_max_{label}_minus_min_{label}"
            if i<len(labels)-2:
                diff_temp_cols[name] = final_df[temp_col+'_max_'+label]-final_df[temp_col+'_min_'+label]

                for j in range(i+1, len(labels)-2):
                    further_label = labels[j]
                    #name = f"water_temp_mean_{label}_minus_mean_{further_label}"
                    #diff_temp_cols[name] = final_df[temp_col+'_mean_'+label]-final_df[temp_col+'_mean_'+further_label]

                    name = f"water_temp_max_{label}_minus_min_{further_label}"
                    diff_temp_cols[name] = final_df[temp_col+'_max_'+label]-final_df[temp_col+'_min_'+further_label]

                    # same as max-min within same zone
                    #name = f"water_temp_min_{label}_minus_min_{further_label}"
                    #diff_temp_cols[name] = final_df[temp_col+'_min_'+label]-final_df[temp_col+'_min_'+further_label]

                    # very similar to max-min (min_0-5m-max_20-30m similar to max_5-10m-min_10-20m)
                    #if j>i+1: #skip next depth zone
                        # Otherwise this is equal to 0
                        #name = f"water_temp_min_{label}_minus_max_{further_label}"
                        #diff_temp_cols[name] = final_df[temp_col+'_min_'+label]-final_df[temp_col+'_max_'+further_label]

        diff_temp_df = pd.DataFrame(diff_temp_cols, index = final_df.index)
        final_df = final_df.join(diff_temp_df)
        final_df = final_df.copy() # avoid de-fragmentation
        # median shallow temp is almost the same as mean
        final_df.drop(columns=[col for col in final_df.columns if ('median' in col and '0-5m' in col and 'temp' in col)],
                   inplace=True)
        # min temp of a zone is almost always max temp of deeper zone. min overall is almost always min gt30m
        final_df.drop(columns=[col for col in final_df.columns if ('min' in col and 'temp' in col and 'all' not in col and 'minus' not in col)],
                   inplace=True)

        def rolling_slope(y):
            if len(y) < 2:
                return np.nan
            # The x-values are just a sequence of numbers (0, 1, 2, ...)
            x = np.arange(len(y)) * 3
            # linregress returns slope, intercept, r_value, p_value, std_err
            slope, _, _, _, _ = linregress(x, y)
            return slope
        
        slope_time_windows = ['48h', '6D', '16D', '30D']
        
        arrays_to_hstack=[]
        all_col_names = []
        N = len(final_df)
        for time_str in slope_time_windows:
            window_hours = self._window_to_hours(time_str)

            # build the list of source columns to compute slopes for 
            src_cols = []
            out_names = []

            # overall columns
            src_cols += [
                f"{temp_col}_mean_all",
                #f"{temp_col}_max_all",
                f"{temp_col}_min_all",
                f"{speed_col}_mean_all",
                #f"{speed_col}_max_all",
            ]
            out_names += [
                f"water_temp_mean_all_slope_{time_str}_v",
                #f"water_temp_max_all_slope_{time_str}_v",
                f"water_temp_min_all_slope_{time_str}_v",
                f"water_speed_mean_all_slope_{time_str}_v",
                #f"water_speed_max_all_slope_{time_str}_v",
            ]

            # per-depth-label columns (temp always; speed only for first 3 labels 0-5m, 5-10m, 10-20m)
            for i_label, label in enumerate(labels):
                # temp mean/max/min
                src_cols += [
                    #f"{temp_col}_mean_{label}",
                    f"{temp_col}_max_{label}",
                    #f"{temp_col}_min_{label}", #same as max of deeper zone
                ]
                out_names += [
                    #f"water_temp_mean_{label}_slope_{time_str}_v",
                    f"water_temp_max_{label}_slope_{time_str}_v",
                    #f"water_temp_min_{label}_slope_{time_str}_v",
                ]

                # add speed columns for first 3 labels (i_label < 3)
                if i_label < 3:
                    src_cols += [
                        f"{speed_col}_mean_{label}",
                        #f"{speed_col}_max_{label}",
                    ]
                    out_names += [
                        f"water_speed_mean_{label}_slope_{time_str}_v",
                        #f"water_speed_max_{label}_slope_{time_str}_v",
                    ]

            # check all source columns exist
            missing = [c for c in src_cols if c not in final_df.columns]
            if missing:
                raise KeyError(f"Missing expected columns in final_df for window {time_str}: {missing}")

            # form y_array for this time window: shape (N, n_series)
            y_array = final_df[src_cols].to_numpy(dtype=float)

            # compute slopes (N, n_series)
            slopes_arr = self._compute_slopes_for_window(y_array, window_hours)

            # append to lists for hstack after loop
            arrays_to_hstack.append(slopes_arr)
            all_col_names.extend(out_names)

        # horizontally stack all results: shape (N, total_series)
        if arrays_to_hstack:
            big_array = np.hstack(arrays_to_hstack)
        else:
            big_array = np.empty((N, 0))

        # sanity check
        assert big_array.shape[1] == len(all_col_names)

        rolling_df = pd.DataFrame(big_array, index=final_df.index, columns=all_col_names)

        # join once
        final_df = final_df.join(rolling_df)
        
        """
        slope_cols = {}
        
        for time in slope_time_windows:
            name = f"water_temp_mean_overall_change_{time}"
            slope_cols[name] = final_df[temp_col+'_mean_overall'].rolling(window=time, closed=rolling_interval).apply(rolling_slope, raw=True)

            name = f"water_temp_max_overall_change_{time}"
            slope_cols[name] = final_df[temp_col+'_max_overall'].rolling(window=time, closed=rolling_interval).apply(rolling_slope, raw=True)
            
            name = f"water_temp_min_overall_change_{time}"
            slope_cols[name] = final_df[temp_col+'_min_overall'].rolling(window=time, closed=rolling_interval).apply(rolling_slope, raw=True)

            name = f"water_speed_mean_overall_change_{time}"
            slope_cols[name] = final_df[speed_col+'_mean_overall'].rolling(window=time, closed=rolling_interval).apply(rolling_slope, raw=True)
            
            name = f"water_speed_max_overall_change_{time}"
            slope_cols[name] = final_df[speed_col+'_max_overall'].rolling(window=time, closed=rolling_interval).apply(rolling_slope, raw=True)
            
            for i, label in enumerate(labels):
                name = f"water_temp_mean_{label}_change_{time}"
                slope_cols[name] = final_df[temp_col+'_mean_'+label].rolling(window=time, closed=rolling_interval).apply(rolling_slope, raw=True)
                
                name = f"water_temp_max_{label}_change_{time}"
                slope_cols[name] = final_df[temp_col+'_max_'+label].rolling(window=time, closed=rolling_interval).apply(rolling_slope, raw=True)
                
                name = f"water_temp_min_{label}_change_{time}"
                slope_cols[name] = final_df[temp_col+'_min_'+label].rolling(window=time, closed=rolling_interval).apply(rolling_slope, raw=True)
                if i<3:
                    name = f"water_speed_mean_{label}_change_{time}"
                    slope_cols[name] = final_df[speed_col+'_mean_'+label].rolling(window=time, closed=rolling_interval).apply(rolling_slope, raw=True)
                    
                    name = f"water_speed_max_{label}_change_{time}"
                    slope_cols[name] = final_df[speed_col+'_max_'+label].rolling(window=time, closed=rolling_interval).apply(rolling_slope, raw=True)
                     """
        #rolling_df = pd.DataFrame(slope_cols, index = final_df.index)
        #final_df = final_df.join(rolling_df)

        final_df.dropna(axis=1, how='all', inplace=True)
        final_df.drop(columns=[col for col in final_df.columns if ('vector_norm' in col or 'water_temp_max_5-10m' in col)], inplace=True)
        #final_df.drop(columns=[speed_col, temp_col], inplace=True)
        final_df.drop(columns=['water_temp_mean_all'], inplace=True)
        final_df.drop(columns=['water_speed_mean_5-10m_rolling_8D_mean',
                               'water_temp_max_10-20m', 'water_speed_mean_0-5m_slope_16D_v',
                               'water_speed_mean_0-5m_rolling_8D_mean', 'water_speed_mean_10-20m_rolling_8D_mean',
                               'water_speed_std_all', 'water_speed_mean_5-10m', 'water_speed_mean_5-10m_slope_48h_v',
                               'water_speed_mean_5-10m_slope_16D_v', 'water_speed_mean_5-10m_slope_6D_v',
                               'water_speed_mean_0-5m', 'water_temp_max_10-20m_slope_16D_v',
                               'water_speed_mean_0-5m_slope_48h_v', 'water_speed_mean_10-20m_slope_16D_v',
                               'water_temp_max_0-5m_slope_16D_v', 'water_speed_mean_0-5m_slope_6D_v',
                               'water_temp_mean_all_rolling_8D_mean', 'water_temp_max_0-5m_slope_16D_v',
                               'water_speed_mean_0-5m_slope_6D_v', 'water_temp_max_10-20m_minus_min_10-20m',
                               'water_temp_max_0-5m_minus_min_10-20m', 'water_speed_mean_10-20m_slope_6D_v',
                               'water_temp_max_0-5m_slope_30D_v', 'water_temp_max_10-20m_slope_30D_v',
                               'water_speed_mean_0-5m_slope_30D_v', 'water_speed_mean_5-10m_slope_30D_v',
                               'water_speed_mean_10-20m_slope_30D_v', 
                               'water_speed_max_all', 'water_temp_max_gt30m',
                               'water_speed_mean_10-20m', 'water_speed_std_5-10m',
                               'water_speed_std_10-20m', 'water_temp_max_gt30m_slope_48h_v',
                               'water_temp_max_gt30m_slope_6D_v',
                                 #'water_temp_mean_all_slope_16D_v',
                               #'water_speed_mean_10-20m', 'water_temp_max_10-20m_slope_6D_v',
                               'water_speed_mean_10-20m_slope_48h_v',# 'water_speed_std_0-5m',
                               #'water_temp_max_0-5m_minus_min_5-10m', 'water_temp_max_gt30m'
                               'water_temp_max_20-30m_slope_48h_v',
                               #'water_speed_mean_all_slope_6D_v',
                               'water_speed_mean_all_slope_48h_v',
                               'water_temp_min_all_slope_6D_v',
                               'water_temp_min_all_slope_48h_v',
                               ],
                      inplace=True)
        
        final_df.drop(columns=[col for col in final_df.columns if ('wu' in col or 'wv' in col)], inplace=True)

        return final_df


    def _rolling_stats_old(self, df, shallow_lim: float, mid_lim: float):
        """
        This method is obsolete. Use `rolling_stats()` instead.
        """
        new_df = df.copy()
        new_df = new_df.set_index(self.time) #Useful for .rolling() method
        new_df = new_df.sort_index()

        nb_meas_per_day = 8 #measurements were taken every 3 hours

        shallow_mask = (df[self.depth]>=0) & (df[self.depth]< shallow_lim)
        mid_mask = (df[self.depth]>=shallow_lim) & (df[self.depth]< mid_lim)
        deep_mask = df[self.depth]>=mid_lim
        masks = [shallow_mask, mid_mask, deep_mask]
        zones = ['shallow', 'mid', 'deep']
        cols = [self.temperature, self.speed]

        def new_stats(df_to_roll, col:str, time_lag: str):

            df[col+'_mean_'+time_lag] = df_to_roll[col].rolling(window=time_lag).mean()
            df[col+'_max_'+time_lag] = df_to_roll[col].rolling(window=time_lag).max()
            df[col+'_std_'+time_lag] = df[col].rolling(window=time_lag).std(ddof=1)

            return df
        
        def layered_stats(df, col, time_lag, mask, zone):
            df[col+'_mean_'+zone+'_'+time_lag] = (df[mask][col]).rolling(window=time_lag).mean()
            df[col+'_std_'+zone+'_'+time_lag] = (df[mask][col]).rolling(window=time_lag).std(ddof=1)
            return df
        
        for col in cols:

            for idx, mask in enumerate(masks):

                new_df = new_stats(new_df, col, '1H')
                new_df = layered_stats(new_df, col, '1H', mask, zones[idx])

                new_df = new_stats(new_df, col, '1d')
                new_df['temp_change_24H'] = df[self.temperature].diff(periods=nb_meas_per_day) 

                new_df = new_stats(new_df, '7d')
                new_df['temp_change_7d'] = df[self.temperature].diff(periods=7*nb_meas_per_day) #measurements were taken every 3 hours, so 8 times 3 hours is 1 day

                new_df = new_stats(new_df, '30d')
                new_df['temp_change_30d'] = df[self.temperature].diff(periods=30*nb_meas_per_day) #measurements were taken every 3 hours, so 8 times 3 hours is 1 day

                new_df = new_stats(new_df, '90d')
                new_df['temp_change_90d'] = df[self.temperature].diff(periods=90*nb_meas_per_day) #measurements were taken every 3 hours, so 8 times 3 hours is 1 day

        new_df['velocity_max_90d'] = new_df['speed'].rolling(window='90d').max()

        profile_features_df = new_df.groupby(self.groupby).apply(self.calculate_profile_features)

        final_df = pd.merge(new_df, profile_features_df, left_on=self.time, right_index=True, how='left')

        return final_df.sort_values(by=[self.time, self.depth])
    
    def stats_of_dataset(self, df, col):
        """
        Computes monthly and weekly mean statistics for a specified column.

        This function groups the DataFrame by the time column (`self.time`) using
        monthly and 7-day intervals, computes the mean of the chosen column for
        each period, and formats the resulting indices into readable month and
        week labels.

        Parameters
        ----------
        - `df`: pd.DataFrame  
            The input dataset containing the time column and the values to analyze.
        - `col`: str  
            The name of the column for which statistical means will be computed.

        Returns
        -------
        - `monthly_mean`: pd.Series  
            Monthly mean values of the specified column, indexed by month name.
        - `weekly_mean`: pd.Series  
            Weekly mean values of the specified column, indexed by week number.

        Notes
        -----
        - The method expects `self.time` to be the name of a datetime column in `df`
        that can be used for time-based grouping.
        """
        
        monthly_mean = df.groupby(pd.Grouper(key=self.time, freq='1M'))[col].mean()
        monthly_mean.index = monthly_mean.index.strftime('%B')

        weekly_mean = df.groupby(pd.Grouper(key=self.time, freq='7d'))[col].mean()
        weekly_mean.index = weekly_mean.index.strftime('%W')

    def calculate_profile_features(self, profile_df, shallow_lim=10., mid_lim=30.):
        """Computes zoned averages for a single vertical profile.
        Layers are defined as: 
        - shallow: [0, shallow_lim)
        - intermediate: [shallow_lim, mid_lim)
        - deep: [mid_lim, +∞)"""

        profile_df = profile_df.sort_values(by=self.depth)
    
        # Check if profile is too short to calculate a gradient
        if len(profile_df) < 3:
            return pd.Series({#'thermocline_depth': np.nan,
                             'temp_average_shallow': np.nan, 'speed_average_shallow': np.nan,
                             'temp_average_mid': np.nan, 'speed_average_mid': np.nan, #'strength_thermocline': np.nan,
                             'temp_average_deep': np.nan, 'speed_average_deep': np.nan})
        
        """ temp_gradient = np.gradient(profile_df[self.temperature], profile_df[self.depth])
        thermocline_idx = np.argmin(temp_gradient)
        thermocline_depth = profile_df[self.depth].iloc[thermocline_idx] """
        """ thermocline_temp = profile_df[self.temperature].iloc[thermocline_idx]

        thermocline_op_idx = np.argmax(temp_gradient)
        thermocline_op_depth = profile_df[self.depth].iloc[thermocline_op_idx]
        thermocline_op_temp = profile_df[self.temperature].iloc[thermocline_op_idx] """

        def my_mean(df, interval, col):
            left_interval = min(interval)
            right_interval = max(interval)
            mask = (df[self.depth]>=left_interval) & (df[self.depth]< right_interval)
            return np.mean(df[mask][col].values)
        
        shallow_interval = [0., shallow_lim]
        mid_interval = [shallow_lim, mid_lim]
        deep_interval = [mid_lim, np.inf]
        
        temp_average_shallow = my_mean(profile_df, shallow_interval, self.temperature)
        speed_average_shallow = my_mean(profile_df, shallow_interval, self.speed)

        temp_average_mid = my_mean(profile_df, mid_interval, self.temperature)
        speed_average_mid = my_mean(profile_df, mid_interval, self.speed)
        #strength_thermocline = (thermocline_temp-thermocline_op_temp) / abs(thermocline_op_depth-thermocline_depth)

        temp_average_deep = my_mean(profile_df, deep_interval, self.temperature)
        speed_average_deep = my_mean(profile_df, deep_interval, self.speed)

        return pd.Series({#'thermocline_depth': thermocline_depth,
                             'temp_average_shallow': temp_average_shallow, 'speed_average_shallow': speed_average_shallow,
                             'temp_average_mid': temp_average_mid, 'speed_average_mid': speed_average_mid, #'strength_thermocline': strength_thermocline,
                             'temp_average_deep': temp_average_deep, 'speed_average_deep':speed_average_deep})


class LexploreTimeSeriesTUV(TUVTimeSeries):
    """
    This class is designed to load, preprocess, and store T-U-V time-series data
    produced by hydrodynamic models for the Lexplore site.

    After loading the CSV files containing temperature and horizontal velocity
    components, the class sorts, filters, and augments the dataset by creating
    additional useful variables such as measurement identifiers and flow speed.

    Attributes
    ----------
    - `self.df`: pd.DataFrame
        The DataFrame containing the processed hydrodynamic time-series data
        with the following columns:

        - `self.time`: str  
            Name of the column of `self.df` containing timestamps of the
            measurements.

        - `self.depth`: str  
            Name of the column holding the depth values associated with each
            observation.

        - `self.temperature`: str  
            Name of the column containing the water temperature values (°C).

        - `self.u`: str  
            Name of the column containing the eastward (u) velocity component
            (m/s).

        - `self.v`: str  
            Name of the column containing the northward (v) velocity component
            (m/s).

        - `self.speed`: str  
            Name of the automatically computed column containing the flow speed
            magnitude computed from `u` and `v`.

        - `self.df['measurement_id']`: int  
            An automatically generated integer identifier representing unique
            measurement times, used for grouping profiles.

    - `self.groupby`: str  
        The name of the column used for group-by operations. Set to `self.time`.

    Notes
    -----
    - Only rows with depth ≥ 60 m are kept.  
    - The first two header rows (index 2–85) of the raw files are removed.  
    - CSV files are expected to follow the format produced by
      Delft3D hydrodynamic model outputs for the Lexplore region.
    """
    def csv_to_df(self, file_pattern: str='../../Data/RF_and_hydro/RF_and_hydro/alexandres_hydro/hydromodel_at_lexplore_csv/20*-20*_D3D_tuv_lexp.csv',
                   time_format: str='%d/%m/%Y %H:%M:%S' , sep = ';', encoding = 'ISO-8859-1',
                   cols = ['Time', 'Depth (m)', 'Temperature (°C)', 'u (m/s)', 'v (m/s)']):
        """
        Loads, formats, and stores hydrodynamic T–U–V time-series data for the Lexplore site.

        This method reads multiple CSV files matching the given `file_pattern`,
        delegates the raw loading and time formatting to the parent class
        (`TUVTimeSeries.csv_to_df`), then applies additional preprocessing steps
        specific to the Lexplore dataset. These include removing unwanted rows,
        sorting by time and depth, filtering shallow measurements, assigning
        measurement identifiers, and computing flow speed.

        Parameters
        ----------
        - `file_pattern`: str
            Glob pattern pointing to the hydrodynamic CSV files to load.
            Defaults to the standardized Lexplore TUV dataset naming scheme.
        - `time_format`: str, optional  
            Format used to parse the timestamp column. Passed to the parent method.
        - `sep`: str, optional  
            Column separator used in the CSV files.
        - `encoding`: str, optional  
            File encoding for reading the data.
        - `cols`: list of str, optional  
            List of column names to assign to the dataset, in the order:
            `[time, depth, temperature, u, v]`.

        Returns
        -------
        - `pd.DataFrame`  
            The fully processed and cleaned DataFrame containing T-U-V and temperature
            time-series for the Lexplore site.

        Notes
        -----
        - Rows with index values from 2 to 85 are removed to discard header metadata.
        - Depths shallower than 60 m are removed via `remove_below_depth`.
        - A `measurement_id` column is created to uniquely index each timestamp.
        - A `speed` column is added, computed as `sqrt(u² + v²)`.
        - The processed DataFrame is stored as `self.df`, and the column names are
        registered to the instance attributes (`self.time`, `self.depth`, etc.).
        """
        
        df_combined = super().csv_to_df(file_pattern, sep, encoding, time_format, cols)
        df_combined.drop(index=range(2, 86), inplace=True)
        self.df = df_combined.sort_values(by=[cols[0], cols[1]])
        self.time, self.depth, self.temperature, self.u, self.v = cols
        self.df = super().remove_below_depth(self.df, 60.)
        self.df['measurement_id'] = self.df.groupby(cols[0]).ngroup()
        self.groupby = self.time
        self.df['speed'] = np.sqrt(self.df[self.u]**2+self.df[self.v]**2)
        self.speed='speed'


    def transo_df_time(self, df: pd.DataFrame, time_format: str, cols: list) -> pd.DataFrame:
        """
        Transform DataFrame by converting date and converting comma-separated columns to float.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            time_format (str): Format for parsing datetime
            cols (list): List of column names
        
        Returns:
            pd.DataFrame: Transformed DataFrame
        """
        try:
            # Convert date column to datetime
            date_col = cols[0]
            df[date_col] = pd.to_datetime(df[date_col], format=time_format)
            
            # Columns to convert (using column indices)
            comma_cols_indices = [1, 2, 3, 4]
            
            # Convert comma-separated columns to float
            for idx in comma_cols_indices:
                col = cols[idx]
                # Replace comma with dot and convert to float
                # df[col] = df[col].str.replace(',', '.', regex=False).astype(float)
            
            return df
        
        except (IndexError, KeyError) as e:
            print(f"Error in column selection: {e}")
            return df
        
        except ValueError as e:
            print(f"Error in data conversion: {e}")
            return df

    def clean_data(self, df, col, my_groupby = 'Time', 
                                  filter_values=False, depth_limit=100., 
                                  remove_nans=False, max_nbr_nans=40, 
                                  remove_unique_values=False, limit_unique=30, 
                                  remove_high_low=False, lim_min=None, lim_max=None, 
                                  remove_few_values=True, limit_few=3):
        
        self.cleaned_df = super().clean_data(df, col, my_groupby,
                                  filter_values, depth_limit,
                                  remove_nans, max_nbr_nans,
                                  remove_unique_values=remove_unique_values, limit_unique=limit_unique,
                                  remove_high_low=remove_high_low, lim_min=lim_min, lim_max=lim_max,
                                  remove_few_values=remove_few_values, limit_few=limit_few)   