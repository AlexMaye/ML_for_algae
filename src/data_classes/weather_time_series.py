from scipy.stats import linregress
from data_classes.time_series_class import TimeSeries
import pandas as pd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
#from timeit import default_timer as timer

class WeatherTimeSeries(TimeSeries):
    """Holds the weather observations made at the Pully weather station 
(https://www.meteosuisse.admin.ch/services-et-publications/applications/ext/telecharger-des-donnees-sans-savoir-coder.html#lang=fr&mdt=normal&pgid=&sid=PUY&col=ch.meteoschweiz.ogd-smn&di=&tr=&hdr=)"""

    def csv_to_df(self, file_pattern: str='/home/almayer/ALGA/netcdf/ogd-smn_puy_h_historical_2020-2029.csv',
                   time_format: str='%d.%m.%Y %H:%M', sep = ';', encoding = 'ISO-8859-1',
                   cols = ['station', 'time', 
                           'air_temp_2m_meanh', 'air_temp_2m_minh', 'air_temp_2m_maxh',
                           'air_temp_5cm_mean_h', 'air_temp_5cm_min_h',
                           'air_hum_2m_meanh',
                           'pressure_2m_meanh',
                           'dew_point_2m_meanh',
                           'press_alt_meanh',
                           'pressure_sea_mean_h',
                           'pressure_sea_mean_h_2',
                           'geopotential_700hpa_mean_h',
                           'geopotential_850hpa_mean_h',
                           'wind_gusts_1s_max_h',
                           'wind_dir_mean_h',
                           'wind_speed_mean_h',
                           'wind_speed_mean_h_kmh',
                           'wind_gusts_1s_max_h_kmh',
                           'wind_gusts_3s_maxh',
                           'wind_gusts_3s_max_h_kmh',
                           'foehn_index_h',
                           'vectorial_wind_speed_ms_mean_h',
                           'rain_sum_1h',
                           'snow_height_6_UTC',
                           'glob_rad_hmean',
                           'longwav_incoming_rad_mean_1h_W/m2',
                           'longwav_outgoing_rad_mean_1h_W/m2',
                           'Shortwave reflected radiation; hourly mean_W/m2',
                           'Diff_rad_hmean',
                           'Sunshine_duration_htot_W/m2',
                           'evap_htot']):
                   #cols = ['time', 'AirTC (degC)', 'BP (mbar)', 'Ptemp (degC)', 'RH (%)', 'Rain (mm)',
                           #'Slrm (MJ m-2)', 'Slrw (W m-2)', 'WS (m s-1)', 'WindDir (deg)', 'WindGust (m/s)']):
       
        """
        Loads, formats, and stores weather time-series data from SMN/OGD hourly
        meteorological products.

        This method reads one or several CSV files containing meteorological
        observations (temperature, humidity, wind, radiation, precipitation, etc.),
        delegates the initial loading to the parent class (`TimeSeries.csv_to_df`),
        then performs dataset-specific preprocessing steps. These include sorting,
        dropping station identifiers, assigning readable attribute names for each
        meteorological variable, cleaning fully empty columns, and removing redundant
        variables.

        Parameters
        ----------
        - `file_pattern`: str, optional  
            Glob pattern pointing to the hourly meteorological CSV files to load.
            Defaults to the local SMN/OGD combined dataset.
        - `time_format`: str, optional  
            Datetime format used to parse the timestamp column.
        - `sep`: str, optional  
            Column separator used in the CSV files.
        - `encoding`: str, optional  
            File encoding for reading the data.
        - `cols`: list of str, optional  
            List of column names assigned to the DataFrame. The list must include
            all meteorological variables in the correct order, beginning with
            `[station, time, ...]`.

        Returns
        -------
        - `pd.DataFrame`  
            The fully processed and cleaned DataFrame containing hourly weather
            observations.

        Notes
        -----
        - The parent method handles file loading, concatenation, and timestamp parsing.
        - The `station` column is dropped after loading.
        - All variable names are stored on the class instance (e.g. `self.air_temp_2m_mean_h`,
        `self.wind_speed_mean_h`, `self.glob_rad_hmean`, etc.) according to the provided
        `cols` list.
        - Columns containing only NaN values are removed.
        - Several redundant or duplicate meteorological variables (pressure variants,
        wind speed/gust unit conversions, etc.) are removed for clarity.
        - The grouping column for future operations is set to `self.time`.
        """
        
        df_combined = super().csv_to_df(file_pattern, sep, encoding, time_format, cols)
        self.df = df_combined.sort_values(by=cols[1])
        self.df.drop(columns=cols[0], inplace=True) #drop station
        #Give same label to measures taken at the same time.
        #self.df['measurement_id'] = self.df.groupby(cols[1]).ngroup()
        #self.time, self.air_temp, self.pressure, self.panel_temp, self.humidity, self.rain, self.solarm, self.solarw, self.wind_speed, self.wind_dir, self.wind_gust = cols
        
        self.time, self.air_temp_2m_mean_h, self.air_temp_2m_min_h, self.air_temp_2m_max_h, = cols[1:5]
        self.air_temp_5cm_mean_h, self.air_temp_5cm_min_h = cols[5:7]
        self.air_hum_2m_mean_h, self.pressure_2m_mean_h, self.dew_point_2m_mean_h = cols[7:10]
        self.press_alt_mean_h, self.pressure_sea_mean_h, self.pressure_sea_mean_h_2 = cols[10:13]
        self.geopotential_700hpa_mean_h, self.geopotential_850hpa_mean_h = cols[13:15]
        self.wind_gusts_1s_max_h, self.wind_dir_mean_h, self.wind_speed_mean_h = cols[15:18]
        self.wind_speed_mean_h_kmh, self.wind_gusts_max_h_kmh, self.wind_gusts_3s_max_h = cols[18:21]
        self.wind_gusts_3s_max_h_kmh, self.foehn_index_h, self.vectorial_wind_speed_ms_mean_h = cols[21:24]
        self.rain_sum_1h, self.snow_height_6_UTC, self.global_radiation_mean_1h_W = cols[24:27]
        self.longwav_incoming_rad_mean_1h_W, self.longwav_outgoing_rad_mean_1h_W = cols[27:29]
        self.shortwave_reflected_radiation_hourly_mean_W_m2, self.diffuse_radiation_hourly_mean_W_m2 = cols[29:31]
        self.sunshine_duration_hourly_total_W_m2, self.reference_evaporation_FAO_hourly_total_mm_h = cols[31:33]

        self.groupby = self.time

        self.df.dropna(axis=1, how='all', inplace=True)

        #Drop columns that seem redundant
        self.df.drop(columns=[self.wind_gusts_3s_max_h_kmh, self.wind_speed_mean_h_kmh, 
                              self.wind_gusts_max_h_kmh, self.pressure_sea_mean_h, 
                              self.pressure_sea_mean_h_2, self.wind_gusts_1s_max_h,
                              self.pressure_2m_mean_h],
                              inplace=True)
        

    def transo_df_time(self, df: pd.DataFrame, time_format: str, cols: list) -> pd.DataFrame:
    
        try:
            # Convert date column to datetime
            date_col = cols[1]
            df[date_col] = pd.to_datetime(df[date_col], format=time_format)
            
            # Columns to convert (using column indices)
            comma_cols_indices = list(np.arange(2, len(cols)))
            
            # Convert comma-separated columns to float
            for idx in comma_cols_indices:
                col = cols[idx]
                # Replace comma with dot and convert to float
                df[col] = df[col].astype(float)
            
            return df
        
        except (IndexError, KeyError) as e:
            print(f"Error in column selection: {e}")
            return df
        
        except ValueError as e:
            print(f"Error in data conversion: {e}")
            return df
        
    def clean_data(self, df):
        """Removes rows where there are only nan values."""
        self.cleaned_df = df.dropna(axis=0, how='all')
        self.cleaned_df.reset_index(drop=True, inplace=True )
        self.cleaned_df = self.cleaned_df.set_index(self.time)
        #self.cleaned_df.drop(columns=self.time, inplace=True)

    """ def wind_direction_agg(self, wind_dir, wind_speed):
        #wind_dir = group["Wind_dir"].values
        rad_wind_dir = np.deg2rad(wind_dir) #For wind, 0° is North so pi/2, but I don't know if we need to take care of that.
        #wind_speed = group["Wind_speed"].values
        # Calculate x (Eastward) and y (Northward) components of the wind vector.
        # u (East-West component, positive East) = -Speed * sin(rad_direction)
        # v (North-South component, positive North) = -Speed * cos(rad_direction)
        x = -wind_speed * np.sin(rad_wind_dir)
        y = -wind_speed * np.cos(rad_wind_dir)
        coords = np.stack((x, y), axis = -1)
        full_vector = np.sum(coords, axis = 0)
        resultant_wind_speed = np.linalg.norm(full_vector)
        total_wind_speed = np.sum(np.linalg.norm(coords, axis = 1))
        
        wind_consistency = resultant_wind_speed / total_wind_speed if total_wind_speed>1e-4 else 1.

        return pd.Series({
            'Wind_norm': resultant_wind_speed,
            'Wind_consistency': wind_consistency
        }) """
    
    def rolling_stats_MeteoSuisse(self, df: pd.DataFrame) -> pd.DataFrame:
        features_df = df.copy()

        #day_mask = features_df[self.global_radiation_mean_1h_W]>10.
        #features_df_day = features_df[day_mask].copy()

        def rolling_slope(y):
            if len(y) < 2:
                return np.nan
            # The x-values are just a sequence of numbers (0, 1, 2, ...)
            x = np.arange(len(y))
            # linregress returns slope, intercept, r_value, p_value, std_err
            slope, _, _, _, _ = linregress(x, y)
            return slope
        
        # Don't remove 1D window, it is used for many other computations
        daily_time_windows = ['8h', '1D', '8D']
        daily_aggregations = {
            self.air_temp_2m_mean_h: ['mean', 'max', 'min', 'std'],
                                      #lambda x: np.percentile(x.dropna(), 75.),
                                      # lambda x: np.percentile(x.dropna(), 75.)] ,

            self.air_temp_2m_max_h: 'max',
                                      #lambda x: np.percentile(x.dropna(), 75.),
                                      #lambda x: np.percentile(x.dropna(), 75.)],
            #self.air_temp_2m_min_h: 'min',
                                      #lambda x: np.percentile(x.dropna(), 75.),
                                      #lambda x: np.percentile(x.dropna(), 75.)],
            
            self.air_hum_2m_mean_h: 'mean',

            self.dew_point_2m_mean_h: 'mean',

            self.press_alt_mean_h: 'mean',

            self.wind_gusts_3s_max_h: 'max',
            
            self.rain_sum_1h: 'sum',

            self.global_radiation_mean_1h_W :['max', 'sum'],
            self.diffuse_radiation_hourly_mean_W_m2: ['max', 'sum'],
                                                       #lambda x: np.percentile(x.dropna(), 75.),
                                                       #lambda x: np.percentile(x.dropna(), 25.)],

            #self.sunshine_duration_hourly_total_W_m2 : 'mean',
            
            #self.reference_evaporation_FAO_hourly_total_mm_h: ['sum', 'max']
            
        }

        #features_df['DF'] = features_df[self.diffuse_radiation_hourly_mean_W_m2] / features_df[self.global_radiation_mean_1h_W]

        rolling_interval = 'both'

        rad = np.deg2rad(features_df[self.wind_dir_mean_h])
        features_df['x_wind'] = -1*features_df[self.wind_speed_mean_h]*np.sin(rad)
        features_df['y_wind'] = -1*features_df[self.wind_speed_mean_h]*np.cos(rad)
        features_df['wind_speed_squared'] = features_df[self.wind_speed_mean_h] ** 2
        new_features = []

        minp=1

        for window in daily_time_windows:
            rolling_features = features_df.rolling(window=window, closed=rolling_interval)
            rolling_stats = rolling_features.agg(daily_aggregations)
            rolling_stats.columns = [f"{col[0]}_{col[1]}_{window}" for col in rolling_stats.columns]
            new_features.append(rolling_stats)

            sum_x = features_df['x_wind'].rolling(window, min_periods=minp, closed=rolling_interval).sum() #add vectors together
            sum_y = features_df['y_wind'].rolling(window, min_periods=minp, closed=rolling_interval).sum()
            wind_mixing_energy = features_df['wind_speed_squared'].rolling(window, min_periods=minp, closed=rolling_interval).mean()
            new_features.append(pd.DataFrame({f'wind_mixing_energy_{window}': wind_mixing_energy}))

            # resultant (vector) wind speed for the window
            count = features_df[self.wind_speed_mean_h].rolling(window, min_periods=minp, closed=rolling_interval).count()
            wind_norm = np.linalg.norm(np.stack((sum_x, sum_y), axis = -1), axis = 1)
            #wind_norm = np.sqrt(sum_x**2 + sum_y**2)

            # total scalar wind speed in the window (sum of magnitudes of individual vectors)
            total_wind_speed = np.sqrt(features_df['x_wind']**2 + features_df['y_wind']**2).rolling(window, min_periods=minp, closed=rolling_interval).sum()

            # consistency
            wind_consistency = wind_norm / total_wind_speed
            wind_consistency = wind_consistency.fillna(1.0) #Wind was consistent if there was none.

            normalized_wind_norm = wind_norm/count

            wind_stats = pd.concat(
                                [normalized_wind_norm.rename('Wind_transport'), wind_consistency.rename('Wind_consistency')],
                                axis=1
                            )
            
            # The new DataFrame has a standard integer index. We need to give it the correct DatetimeIndex
            # which corresponds to the end of each rolling window.
            wind_stats.index = rolling_stats.index          
            wind_stats.columns = [f"{col}_{window}" for col in wind_stats.columns]

            new_features.append(wind_stats)

        monthly_time_windows = ['16D', '30D', '60D']#, '180D']
        monthly_aggregations = {
            self.air_temp_2m_mean_h: ['mean', 'skew'],
            self.air_temp_2m_max_h: 'max',
            #self.air_temp_2m_min_h: 'min',

            # self.wind_gusts_3s_max_h: 'max',
            
            # self.rain_sum_1h: 'sum',
            
        }

        for window in monthly_time_windows:
            rolling_features = features_df.rolling(window=window, closed=rolling_interval)
            rolling_stats = rolling_features.agg(monthly_aggregations)
            rolling_stats.columns = [f"{col[0]}_{col[1]}_{window}" for col in rolling_stats.columns]

            new_features.append(rolling_stats)
        
        augmented_df = pd.concat([features_df] + new_features, axis=1)
        augmented_df.index = pd.to_datetime(augmented_df.index, errors='raise')
        augmented_df = augmented_df.sort_index()
        augmented_df.drop(columns=[col for col in augmented_df.columns if (('8h' in col) and ( (self.press_alt_mean_h in col) or (self.dew_point_2m_mean_h in col) ))],
                          inplace=True)
        #augmented_df.drop(columns=['evap_htot_max_8D'], inplace=True)

        augmented_df['GHI_norm_by_dailymax'] = augmented_df[self.global_radiation_mean_1h_W] / augmented_df[self.global_radiation_mean_1h_W+'_max_1D']
        
        #augmented_df['evaporation_deficit_4D'] = augmented_df[self.reference_evaporation_FAO_hourly_total_mm_h+'_sum_4D'] - augmented_df[self.rain_sum_1h+'_sum_2D']
        
        y_array = np.flip(augmented_df[[self.air_temp_2m_mean_h,
                                self.air_hum_2m_mean_h, self.press_alt_mean_h,
                                self.global_radiation_mean_1h_W, self.diffuse_radiation_hourly_mean_W_m2, 'Wind_transport_8h']].to_numpy(),
                                axis=0)
        n_features = y_array.shape[1]
        N = len(y_array)
        all_cols = []
        arrays_to_hstack = []
        # slope_times_h = ['4h', '6h', '8h', '12h']
        for i in [8, 12]:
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
            f"mean_air_temp_{i}h_slope_v",
            f"mean_humidity_{i}h_slope_v",
            f"mean_pressure_{i}h_slope_v",
            f"mean_glob_rad_{i}h_slope_v",
            f"mean_diffuse_rad_{i}h_slope_v",
            f"wind_transport_{i}h_slope_v",
            ])

            # Don't forget to flip back
            to_pad = N-len(a_3d)
            arr = np.pad(np.flip(a_3d, axis=0), [(to_pad, 0), (0,0)], mode='constant', constant_values=np.nan)
            arrays_to_hstack.append(arr)

        big_array = np.hstack(arrays_to_hstack)
        big_df = pd.DataFrame(big_array, index=augmented_df.index, columns=all_cols)

        # single concat
        augmented_df = pd.concat([augmented_df, big_df], axis=1)
        augmented_df = augmented_df.copy() # avoid de-fragmentation
        slope_columns = {}
        """ for time in slope_times_h:
            name = f"mean_air_temp_{time}_hourly_slope"
            slope_columns[name] = augmented_df[self.air_temp_2m_mean_h].rolling(window=time, closed=rolling_interval).apply(rolling_slope, raw=True)

            name = f"mean_global_radiation_{time}_hourly_slope"
            slope_columns[name] = augmented_df[self.global_radiation_mean_1h_W].rolling(window=time, closed=rolling_interval).apply(rolling_slope, raw=True)
            name = f"mean_diffuse_radiation_{time}_hourly_slope"
            slope_columns[name] = augmented_df[self.diffuse_radiation_hourly_mean_W_m2].rolling(window=time, closed=rolling_interval).apply(rolling_slope, raw=True)

            name = f"mean_humidity_{time}_hourly_slope"
            slope_columns[name] =  augmented_df[self.air_hum_2m_mean_h].rolling(window=time, closed=rolling_interval).apply(rolling_slope, raw=True)
            name = f"mean_pressure_{time}_hourly_slope"
            slope_columns[name] =  augmented_df[self.press_alt_mean_h].rolling(window=time, closed=rolling_interval).apply(rolling_slope, raw=True)

            name = f"wind_norm_{time}_hourly_slope"
            slope_columns[name] = augmented_df['Wind_norm_4h'].rolling(window=time, closed=rolling_interval).apply(rolling_slope, raw=True) """
            
        
        y_array = np.flip(augmented_df[[self.air_temp_2m_mean_h+'_mean_1D', #self.air_temp_2m_mean_h+'_max_1D', self.air_temp_2m_mean_h+'_min_1D',
                                self.air_hum_2m_mean_h+'_mean_1D', self.press_alt_mean_h+'_mean_1D', #self.air_hum_2m_mean_h+'_max_1D',
                                #self.press_alt_mean_h+'_max_1D', self.air_hum_2m_mean_h+'_min_1D', self.press_alt_mean_h+'_min_1D',
                                self.global_radiation_mean_1h_W+'_sum_1D', self.diffuse_radiation_hourly_mean_W_m2+'_sum_1D', 'Wind_transport_1D']].to_numpy(),
                                axis=0)
        """Flip the array as we would like to compute the linregress for past values.
        i.e, if the array is 
        [[1.  4.  1. ]
         [2.  3.  1.5]
         [3.  2.  2. ]
         [4.  1.  2.5]
         [5.  0.  3.5]],
         then the sliding view is 
         [[[1.  4.  1. ]
            [2.  3.  1.5]
            [3.  2.  2. ]]

            [[2.  3.  1.5]
            [3.  2.  2. ]
            [4.  1.  2.5]]

            [[3.  2.  2. ]
            [4.  1.  2.5]
            [5.  0.  3.5]]],
        which is not what we want since we would like the linregress of the past values.
        """
        n_features = y_array.shape[1]
        N = len(y_array)
        all_cols = []
        arrays_to_hstack = []
        for i in [3, 7, 20]:
            window = i*24
            x = np.flip(np.arange(window))
            y_array_3d = sliding_window_view(y_array, [window, n_features]).squeeze()
            Sx = np.sum(x)
            Sxx = np.sum(x**2)
            denom = window*Sxx - Sx**2
            sum_y = y_array_3d.sum(axis=1)
            sum_xy = (y_array_3d*x[None, :, None]).sum(axis=1)
            a_3d = (window*sum_xy-Sx*sum_y) / denom

            all_cols.extend([
            f"mean_air_temp_{i}D_slope_v",
            #f"max_air_temp_{i}D_slope_v",
            #f"min_air_temp_{i}D_slope_v",
            f"mean_humidity_{i}D_slope_v",
            f"mean_pressure_{i}D_slope_v",
            #f"max_humidity_{i}D_slope_v",
            #f"max_pressure_{i}D_slope_v",
            #f"min_humidity_{i}D_slope_v",
            #f"min_pressure_{i}D_slope_v",
            f"sum_glob_rad_{i}D_slope_v",
            f"sum_diffuse_rad_{i}D_slope_v",
            f"wind_transport_{i}D_slope_v",
            ])

            # Don't forget to flip back
            to_pad = N-len(a_3d)
            arr = np.pad(np.flip(a_3d, axis=0), [(to_pad, 0), (0,0)], mode='constant', constant_values=np.nan)
            arrays_to_hstack.append(arr)

        big_array = np.hstack(arrays_to_hstack)
        big_df = pd.DataFrame(big_array, index=augmented_df.index, columns=all_cols)

        # single concat
        augmented_df = pd.concat([augmented_df, big_df], axis=1)
        augmented_df = augmented_df.copy() # avoid de-fragmentation

        #augmented_df['strong_wind_gusts_1D'] = (augmented_df[self.wind_gusts_3s_max_h+'_max_1D'] > 15.).astype('category')
        # Value taken from https://www.meteosuisse.admin.ch/meteo/dangers/explications-aux-degres-de-danger/vent.html
        #augmented_df['strong_wind_speed_1D'] = (augmented_df['Wind_norm_1D'] > 2.5).astype('category')
        # Correlated to wind_norm_1D

        #No leakage here, since the sum_1D was taken on past data only.
        #augmented_df['has_rained_today'] = (augmented_df[self.rain_sum_1h+'_sum_1D']>0.).astype('category')

        #augmented_df['heavy_rain_event_1D'] = (augmented_df[self.rain_sum_1h+'_sum_1D']>40.).astype('category')
        #augmented_df['heavy_rain_event_2D'] = (augmented_df[self.rain_sum_1h+'_sum_2D']>70.).astype('category')
        #Values taken from https://www.meteosuisse.admin.ch/meteo/dangers/explications-aux-degres-de-danger/pluie.html
        rainy_hours = augmented_df[self.rain_sum_1h].to_numpy().nonzero()[0].reshape(1, -1)
        df_indices=augmented_df.reset_index(inplace=False).index.to_numpy().reshape(-1, 1)
        diff_matrix = df_indices-rainy_hours
        diff_matrix[diff_matrix<0]=max(diff_matrix.shape)+10 #put a positive value that is strictly greater than what the real max can be
        last_rain = np.argmin(diff_matrix, axis=1) # so that this line can work as intended
        time_since_rain = augmented_df.index - augmented_df.iloc[rainy_hours[0][last_rain]].index
        hours_since_rain = time_since_rain/pd.Timedelta('1 hour')

        #augmented_df['hours_since_rain'] = hours_since_rain.to_numpy().astype(int)
        augmented_df['hours_since_rain_log'] = np.log1p( np.clip(hours_since_rain.to_numpy(), 0., None) )
        #correlated to has_rained_today
        #augmented_df['hours_since_rain_long'] = (augmented_df['hours_since_rain'] > 7*24).astype('category')

        augmented_df.drop(columns=['x_wind', 'y_wind', self.air_temp_2m_max_h, self.air_temp_2m_min_h], inplace=True)
        augmented_df.drop(columns=[col for col in augmented_df.columns if (
                                   (self.air_temp_2m_mean_h in col) and ('mean' in col) and ('slope' not in col) and 
                                    ('D' in col or '4' in col or '6' in col or '12' in col))],
                          inplace=True)
        
        augmented_df.drop(columns=[self.air_temp_2m_mean_h, #self.air_temp_2m_min_h, self.air_temp_2m_max_h,
                                   self.air_hum_2m_mean_h, self.press_alt_mean_h, self.dew_point_2m_mean_h,
                                   self.rain_sum_1h, self.global_radiation_mean_1h_W, self.diffuse_radiation_hourly_mean_W_m2,
                                   self.reference_evaporation_FAO_hourly_total_mm_h, self.sunshine_duration_hourly_total_W_m2,
                                   self.wind_gusts_3s_max_h], inplace=True)
        
        augmented_df.drop(columns=['air_temp_2m_maxh_max_8h', 'air_temp_2m_meanh_min_8h',
                                    'dew_point_2m_meanh_mean_1D',
                                    'Wind_consistency_8D',  'mean_pressure_12h_slope_v', 'Wind_consistency_1D',
                                    'dew_point_2m_meanh_mean_8D', #'wind_norm_8h_slope_v',
                                    'air_hum_2m_meanh_mean_8h', #'glob_rad_hmean_sum_8D',
                                    'mean_air_temp_12h_slope_v', #'max_glob_rad_12h_slope_v',
                                    #'mean_air_temp_8h_slope_v', 'mean_humidity_8h_slope_v', 'mean_pressure_8h_slope_v',
                                    #'Diff_rad_hmean_sum_8D', 'Wind_norm_8h', 'max_diffuse_rad_8h_slope_v',
                                    #'max_glob_rad_8h_slope_v', 'air_hum_2m_meanh_mean_1D',
                                    'rain_sum_1h_sum_8h', 'air_hum_2m_meanh_mean_1D',
                                    'wind_speed_mean_h', 'mean_pressure_8h_slope_v',
                                    #'max_glob_rad_12h_slope_v', 
                                    'wind_transport_12h_slope_v',
                                    #'mean_pressure_7D_slope_v', 'mean_humidity_7D_slope_v'
                                    'rain_sum_1h_sum_1D', #'max_glob_rad_8h_slope_v',
                                    'wind_transport_7D_slope_v', 'Wind_consistency_8h',
                                    'mean_humidity_8h_slope_v', 'Wind_transport_8h',
                                    'wind_transport_8h_slope_v', 'wind_dir_mean_h',
                                    'press_alt_meanh_mean_1D', #'max_diffuse_rad_8h_slope_v',
                                    'wind_transport_20D_slope_v'
                                   ],
                            inplace=True)
        augmented_df.drop(columns=[col for col in augmented_df.columns if(
                        ((self.global_radiation_mean_1h_W in col) or (self.diffuse_radiation_hourly_mean_W_m2)) and ('max' in col) and ('slope' not in col) and ('gusts' not in col) )],
                           inplace=True)

        return augmented_df
        

    
    def rolling_stats_lexplore(self, df: pd.DataFrame) -> pd.DataFrame :
        """
    Compute rolling statistics and additional features for a DataFrame containing meteolorogical data.

    This function processes the input DataFrame `df` to compute various rolling statistics and additional
    features such as wind direction components, wind norm, and wind consistency. It also calculates
    linear regression slopes for air temperature and wind norm over specified time windows.

    Parameters
    ----------
    df : pandas.DataFrame
        The input DataFrame containing environmental data with columns for time, air temperature,
        pressure, humidity, rain, solar radiation, wind speed, wind direction, and wind gust.

    Returns
    -------
    pandas.DataFrame
        A DataFrame with the original data augmented with additional rolling statistics and features:
        - Rolling statistics for air temperature, rain, solar radiation, and wind gust over daily and monthly time windows.
        - Wind norm and wind consistency over daily time windows.
        - Linear regression slopes for air temperature and wind norm over the last 4 days.

    Notes:
    ------
    - The function renames the columns in the input DataFrame to standard names for consistency.
    - It computes wind direction components (`x_wind` and `y_wind`) and uses them to calculate wind norm and wind consistency.
    - Rolling statistics are computed for specified daily and monthly time windows which are ['4h', '12h', '1D', '2D', '4D', '8D']
    and ['16D', '30D', '60D']
    - Linear regression slopes are calculated for the maximum air temperature and wind norm over the last 4 days.
    - The function resamples the DataFrame to keep one measurement per hour.
    """

        features_df = df.copy()

        time_col, air_temp_col, pressure_col = self.time, "Air_Temperature", "Pressure"
        humidity_col, rain_col = "Rel_Hum", "Rain"
        slrm_col, wind_speed_col, = "Slrm", "Wind_speed"
        wind_dir_col, wind_gust_col = "Wind_dir", "Wind_gust"

        features_df.rename(columns={self.air_temp: air_temp_col,
                                    self.pressure: pressure_col,
                                    self.panel_temp: "Panel_temp",
                                    self.humidity: humidity_col,
                                    self.rain: rain_col, 
                                    self.solarm: slrm_col, 
                                    self.solarw: "Slrw", 
                                    self.wind_speed: wind_speed_col, 
                                    self.wind_dir: wind_dir_col, 
                                    self.wind_gust: wind_gust_col}, inplace=True)
        
        def rolling_slope(y):
            if len(y) < 2:
                return np.nan
            # The x-values are just a sequence of numbers (0, 1, 2, ...)
            x = np.arange(len(y))
            # linregress returns slope, intercept, r_value, p_value, std_err
            slope, _, _, _, _ = linregress(x, y)
            return slope

        daily_time_windows = ['4h', '12h', '1D', '2D', '4D', '8D']
        daily_aggregations = {
            air_temp_col: ['mean', 'max', 'min'],
            #pressure_col: ['mean', 'max', 'min'],
            #humidity_col: ['mean', 'max', 'min'],
            rain_col: ['sum'],
            slrm_col: ['sum'],
            #wind_speed_col: ['mean', 'max'],
            wind_gust_col: ['max']
        }

        monthly_time_windows = ['16D', '30D', '60D']#, '180D']
        monthly_aggregations = {
            air_temp_col: ['mean'],
            #pressure_col: ['mean'],
            #humidity_col: ['mean'],
            rain_col: ['sum'],
            slrm_col: ['sum'],
            #wind_speed_col: ['mean'],
            #wind_gust_col: ['max']
        }

        rolling_interval = 'left'

        features_df[time_col] = pd.to_datetime(features_df[time_col])
        features_df = features_df.set_index(time_col).sort_index()

        rad = np.deg2rad(features_df[wind_dir_col])
        features_df['x_wind'] = -1*features_df[wind_speed_col]*np.sin(rad)
        features_df['y_wind'] = -1*features_df[wind_speed_col]*np.cos(rad)

        new_features = []

        minp=1

        for window in daily_time_windows:
            rolling_features = features_df.rolling(window=window, closed=rolling_interval)
            rolling_stats = rolling_features.agg(daily_aggregations)
            rolling_stats.columns = [f"{col[0]}_{col[1]}_{window}" for col in rolling_stats.columns]
            new_features.append(rolling_stats)

            sum_x = features_df['x_wind'].rolling(window, min_periods=minp, closed=rolling_interval).sum() #add vectors together
            sum_y = features_df['y_wind'].rolling(window, min_periods=minp, closed=rolling_interval).sum()

            # resultant (vector) wind speed for the window
            count = features_df[wind_speed_col].rolling(window, min_periods=minp, closed=rolling_interval).count()
            wind_norm = np.linalg.norm(np.stack((sum_x, sum_y), axis = -1), axis = 1)
            #wind_norm = np.sqrt(sum_x**2 + sum_y**2)

            # total scalar wind speed in the window (sum of magnitudes of individual vectors)
            total_wind_speed = np.sqrt(features_df['x_wind']**2 + features_df['y_wind']**2).rolling(window, min_periods=minp, closed=rolling_interval).sum()

            # consistency
            wind_consistency = wind_norm / total_wind_speed
            wind_consistency = wind_consistency.fillna(1.0) #Wind was consistent if there was none.

            normalized_wind_norm = wind_norm/count

            wind_stats = pd.concat(
                                [normalized_wind_norm.rename('Wind_norm'), wind_consistency.rename('Wind_consistency')],
                                axis=1
                            )
            
            # The new DataFrame has a standard integer index. We need to give it the correct DatetimeIndex
            # which corresponds to the end of each rolling window.
            wind_stats.index = rolling_stats.index          
            wind_stats.columns = [f"{col}_{window}" for col in wind_stats.columns]

            new_features.append(wind_stats)

        for window in monthly_time_windows:
            rolling_features = features_df.rolling(window=window, closed=rolling_interval)
            rolling_stats = rolling_features.agg(monthly_aggregations)
            rolling_stats.columns = [f"{col[0]}_{col[1]}_{window}" for col in rolling_stats.columns]

            new_features.append(rolling_stats)
        
        augmented_df = pd.concat([features_df] + new_features, axis=1)
        augmented_df = augmented_df.resample('1h').first() #Only keep one measurement per hour as we do not have so many chla measurements.

        #Linear regression on
        # Max air temp last 4 days
        air_slope = augmented_df['Air_Temperature_max_1D'].rolling(window='4D', closed=rolling_interval).apply(rolling_slope, raw=True)
        # wind norm last 4 days
        wind_slope = augmented_df['Wind_norm_1D'].rolling(window='4D', closed=rolling_interval).apply(rolling_slope, raw=True)

        augmented_df['max_air_temp_4D_slope'] = air_slope
        augmented_df['wind_norm_4D_slope'] = wind_slope

        augmented_df.drop(columns=['x_wind', 'y_wind', 'wind_speed_squared'], inplace=True)

        return augmented_df




