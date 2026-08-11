import pandas as pd
import numpy as np
from data_classes.time_series_class import TimeSeries

class LakeCharacteristicsTimeSeries(TimeSeries):
    """
    This classes is meant to hold the mixed layer and thermocline depths computed by RLakeAnalyzer. 

    Attributes
    -------------
    - `self.df`: pd.DataFrame
        The DataFrame containing the relevant data with the following columns:
        - `self.date`: str
            The name of the column of `self.df` with timestamps at which the observations were made
        - `self.mld`: str
            The name of the column of `self.df` with mixed layer depth (mld) values
        - `self.tcd`: str
            The name of the column of `self.df` with thermocline depth (tcd) values
    - `self.groupby`: str
        the name of the column on which the _groupby_ operations should be applied, e.g `self.date`.
    """

    def csv_to_df(self,
                 file_pattern = '../../../netcdf/lexplore_MLD_TcD_csv/interpolated_temp/combined_profile_summary.csv',
                   sep=',', encoding='ISO-8859-1', time_format = "ISO8601",
                     cols = ['source_file','time','mld','cline','n_valid','status']):
        """
        Is meant to read a csv file with the columns `['source_file','time','mld','cline','n_valid','status']`. 
        Stores the value to `self.df`, and initialises `self.date`, `self.mld`, `self.tcd` with provided column names 1-3.
        Drops the first and last two columns
        """
        
        df_combined = super().csv_to_df(file_pattern=file_pattern, sep=sep, encoding=encoding,
                                time_format=time_format, cols=cols)

        #self.date, self.mld, self.tcd, self.schmidt, self.heat_content = cols
        self.date, self.mld, self.tcd = cols[1:4]
        self.groupby = self.date

        self.df = df_combined.sort_values(by=self.date)
        self.df.drop(columns=[cols[0], cols[-1], cols[-2]], inplace=True)

    def transo_df_time(self, df, time_format, cols):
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
            date_col = cols[1]
            df[date_col] = pd.to_datetime(df[date_col], format=time_format)

            convert_dict = {cols[2]: float, cols[3]: float}
            df = df.astype(convert_dict)
            
            return df
        
        except (IndexError, KeyError) as e:
            print(f"Error in column selection: {e}")
            return df
        
        except ValueError as e:
            print(f"Error in data conversion: {e}")
            return df
        
    def clean_data(self, time_window: str = '4h'):
        """Interpolate all columns (mld, tcd) of `self.df` using moving median. `self.df` should have a column named `time`.
        `self.df`'s index will become time based.
        The interpolation is not centered, i.e value at row _n_ only depends on previous observations.

        Parameters
        ---------------
        - `time_window`: str
            How much past data should be taken into account during interpolation. 

        Returns
        ----------
        - `self.df` with two new columns: `'water_mld_mov_med'` and `'water_tcd_mov_med'`
        - Two new attributes `self.mld_mm`, `self.tcd_mm` containing the previously mentioned names.


        """
        #my_groups = pd.Grouper(key=self.groupby, freq='1h', closed='left')
        
        self.df.index = pd.to_datetime(self.df['time'])
        self.cleaned_df = pd.DataFrame(index=self.df.index)

        window=time_window
        minp = 3
        center = False
        closed = 'both'

        mld_rm = self.df[self.mld].rolling(window=window, min_periods=minp, center=center, closed=closed).median()
        tcd_rm = self.df[self.tcd].rolling(window=window, min_periods=minp, center=center, closed=closed).median()
        #schmidt_rm = self.df[self.schmidt].rolling(window=window, min_periods=minp, center=center, closed=closed).median()
        #heat_rm = self.df[self.heat_content].rolling(window=window, min_periods=minp, center=center, closed=closed).median()

        # create an approximate "centered" timestamp series by shifting the *index*
        #    NOTE: This does not use future data; it only reassigns the timestamp to earlier (midpoint).
        half_window_td = pd.to_timedelta(window) / 2

        # move timestamp earlier by half window
        self.cleaned_df['water_mld_mov_med'] = mld_rm.shift(freq=-half_window_td).reindex(self.df.index)
        self.cleaned_df['water_tcd_mov_med'] = tcd_rm.shift(freq=-half_window_td).reindex(self.df.index)
        #self.cleaned_df['water_schmidt_stability_mov_med'] = schmidt_rm.shift(freq=-half_window_td).reindex(self.df.index)
        #self.cleaned_df['water_heat_content_mov_med'] = heat_rm.shift(freq=-half_window_td).reindex(self.df.index)
        
        #self.mld_mm, self.tcd_mm, self.schmidt_mm, self.heat_content_mm = self.cleaned_df.columns
        self.mld_mm, self.tcd_mm = 'water_mld_mov_med', 'water_tcd_mov_med'
        #self.cleaned_df.dropna(how='all', axis=0, inplace=True)

    def aggregate_stats(self) -> pd.DataFrame:
        """
        Cleans the data in `self.df` if it has not been done yet. <br>
        Augments the data in `self.cleaned_df` by computing max and min values of mld and tcd over the past 15 days, as 
        well as if the profile has a quick deepening or rise of the mld based on its z-score,
        and adds these values as new columns
        """

        try:
            features_df = self.cleaned_df.copy()
        except AttributeError:
            self.clean_data()
            features_df = self.cleaned_df.copy()

        time_windows = ['15D']
        rolling_interval = 'both'
        aggregations = {
            self.mld_mm: ['min', 'max'], #std turned out to be correlated to max
            self.tcd_mm: ['min', 'max'], #min correlated to instant mld
            #self.schmidt_mm: ['min', 'max', 'mean', 'std'],
            #self.heat_content_mm: ['min', 'max', 'mean', 'median', 'std'],
        }

        new_features = []

        def mark_spikes_by_zscore(s, window='4D', z_th=3., min_periods=5):
            s = s.copy()
            # use stats computed on the previous `window` values (shift(1) excludes current)
            med = s.shift(1).rolling(window, center=False, min_periods=min_periods).mean(numeric_only = True)
            mad = s.shift(1).rolling(window, center=False, min_periods=min_periods).std(ddof=1, numeric_only = True)
            # avoid division by zero
            mad = mad.replace(0, np.nan).fillna(1e-5)
            z = (s - med) / mad
            nanmask = s.isna()
            nothing_happened = z.abs()<z_th
        
            return np.where(nanmask, np.nan, np.where(nothing_happened, 0., np.where(z<0, 1., -1.)))
            #return z.abs() > z_th

        for window in time_windows:
            rolling_features = features_df.rolling(window=window, closed=rolling_interval)
            rolling_stats = rolling_features.agg(aggregations)
            rolling_stats.columns = [f"{col[0]}_{col[1]}_{window}" for col in rolling_stats.columns]

            new_features.append(rolling_stats)
        
        augmented_df = pd.concat([features_df] + new_features, axis=1)
        augmented_df.index = pd.to_datetime(augmented_df.index, errors='raise')
        augmented_df = augmented_df.sort_index()
        augmented_df['abrupt_MLD_event'] = mark_spikes_by_zscore(augmented_df[self.mld_mm])
        
        #augmented_df['abrupt_MLD_event_past_day'] = augmented_df['abrupt_MLD_event'].rolling(window='1D', min_periods=5, center=False).sum(numeric_only=True)
        augmented_df['abrupt_MLD_event'] = augmented_df['abrupt_MLD_event'].astype('category')
        #augmented_df['abrupt_MLD_event_past_day'] = augmented_df['abrupt_MLD_event_past_day'].astype('category') 
        #augmented_df = augmented_df.resample('1h').first() #Only keep one measurement per hour.

        #augmented_df.drop(columns=['water_mld_mov_med'],inplace=True)

        return augmented_df
