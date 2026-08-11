import abc
import pandas as pd
import numpy as np
from scipy.stats import linregress
import glob
import ephem #filter by night
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import warnings



class TimeSeries(abc.ABC):
    """An abstract base class that should hold a time series of a given CSV file."""

    @abc.abstractmethod
    def transo_df_time(self, df: pd.DataFrame, time_format: str, cols: list) -> pd.DataFrame:
        """
        Abstract method to transform DataFrame time-related columns.
        
        This method MUST be implemented by each subclass.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            time_format (str): time format of the csv file
            cols (list): The list of columns's names on which to work on
        
        Returns:
            pd.DataFrame: Transformed DataFrame
        """
        pass

    def csv_to_df(self, file_pattern: str, sep: str, encoding: str, time_format: str, cols: list):
        """
    Loads multiple CSV files into a combined DataFrame with standardized columns and time formatting.

    This function searches for CSV files matching the provided `file_pattern`, loads each file into
    a DataFrame using the specified separator and encoding, renames the columns according to `cols`,
    replaces string `"nan"` values with proper NaN values, and applies a time transformation via
    `self.transo_df_time`. All processed DataFrames are then concatenated into a single output
    DataFrame.

    Parameters
    ----------
    - `file_pattern`: str
        A glob pattern used to identify the CSV files to load (e.g. `"data/*.csv"`).
    - `sep`: str
        The delimiter used in the CSV files.
    - `encoding`: str
        Character encoding of the CSV files.
    - `time_format`: str
        Format string used to parse and standardize the time column inside each CSV.
        This value is passed to `self.transo_df_time`.
    - `cols`: list
        List of column names to assign to each loaded DataFrame.

    Returns
    -------
    - `pd.DataFrame`
        A single concatenated DataFrame containing all processed CSV data.

    Notes
    -----
    - If multiple files match the pattern, they are concatenated (index is ignored).
    - If only one file is matched, that DataFrame is returned as-is (after transformation).
    - The helper method `self.transo_df_time` must accept `(df, time_format, cols)` as arguments.
    """
        
        file_list = glob.glob(file_pattern)

        df_list = []
        for file in file_list:
            df = pd.read_csv(file, sep=sep, encoding=encoding)

            #change name col
            df.rename(dict(zip(list(df), cols)), axis=1, inplace=True)

            #NaN in good format
            df.replace('nan', np.nan)

            transformed_ds = self.transo_df_time(df, time_format, cols)
            df_list.append(transformed_ds)
            pass

        if len(df_list)>1:
            df_combined = pd.concat(df_list, ignore_index=True)
        else: 
            df_combined = df_list[0]

        return df_combined

    def clean_data(self, df: pd.DataFrame, col: str, my_groupby: str,
                   filter_values: bool, depth_limit: float,
                    remove_nans: bool, max_nbr_nans: int,
                    remove_unique_values: bool , limit_unique: int,
                    remove_high_low: bool, lim_min: float, lim_max:float,
                    remove_few_values: bool, limit_few: int) -> pd.DataFrame:
        """
        Cleans the data of the current attribute `df`, and stores it in a new attribute `cleaned_df`.

        Parameters
        -------------------
        - `df`: DataFrame to clean
        - `col`: column to be cleaned
        - `my_groupby`: entries by which the data should be grouped. Could be a day or a specific day and hour.
        - `filter_values`: if values of col are NaN after depth_limit, fill them with 0. 
                            If values of col are -1.<.<1. after depth limit, replace them with 0.
        - `remove_nans`: bool - removes profiles for which there are too many NaNs
        - `remove_unique_values`: bool - removes entries that contain only one value or all similar values. 
        - `remove_high_low`: bool - clips the values of the entries for Chla in the given interval.
        - `remove_few_values`: bool - removes time groups that have too few entries. Should not be used without the other cleanings.
        """
        
        if not (remove_high_low or remove_nans or remove_unique_values or remove_few_values or filter_values):
            print("All parameters are set to False. No cleaning was done.")
            return df
        
        df_copied = df.copy()
        
        if filter_values:
            df_copied = self.filter_values(df_copied, col, depth_limit)
        if remove_nans:
            df_copied = self.remove_nans(df_copied, col, my_groupby, max_nbr_nans)
        if remove_high_low:
            df_copied = self.remove_high_low(df_copied, col, lim_min, lim_max)
        if remove_unique_values:
            df_copied = self.remove_unique_value(df_copied, col, my_groupby, limit_unique)
        if remove_few_values:
            df_copied = self.remove_few_values(df_copied, col, my_groupby, limit_few)
        
        return df_copied
    
    def filter_values(self, df: pd.DataFrame, col: str, depth_limit: float) -> pd.DataFrame:
        """
        If values of col are NaN after depth_limit, fill them with 0. (Not anymore, this does not seem like
        a good idea after all.) <br>
        If values of col are -ε<.<ε after depth limit, replace them with 0.
        
        Parameters:
        -----------
        df : pandas DataFrame
        col : column to process
        depth_limit : threshold depth for filtering
        
        Returns:
        --------
        Processed DataFrame
        """
        # Define a small epsilon value
        epsilon = 0.3

        # Create a mask for values below the depth_limit
        depth_mask = df[self.depth] > depth_limit

        # Create a mask for values that are NaN
        #nan_mask = df[col].isna()

        # Create a mask for values that are very close to 0
        epsilon_mask = (df[col].abs() < epsilon)

        # Combine the masks
        #combined_mask = depth_mask & (nan_mask | epsilon_mask)
        combined_mask = depth_mask & epsilon_mask

        # Replace values with 0 where the combined mask is True
        df.loc[combined_mask, col] = 0

        return df

    def remove_nans(self, df: pd.DataFrame, col: int, my_groupby: str,  max_nbr_nans: int) -> pd.DataFrame:
            """Removes measurements for which there are too many nans. One can keep rows with NaNs as 
            they could be interpolated if there are few of them."""
            
            #Remove entire group if it has too many nans
            filtered_df = df.groupby(my_groupby).filter(lambda x: x[col].isna().sum() < max_nbr_nans)
            #Remove other nans
            
            return filtered_df #only drop rows that have a NaN on the considered column.
    
    def remove_unique_value(self, df: pd.DataFrame, col: str, my_groupby: str, limit: int) -> pd.DataFrame:
        """
        Removes rows where the number of unique values in a specified column is below a given threshold.

        This function groups the DataFrame by `my_groupby`, counts the number of distinct values
        in column `col` for each group (including NaN), and keeps only the groups where the number
        of unique values is greater than or equal to `limit`. The original DataFrame is then filtered
        to include only rows belonging to these retained groups.

        Parameters
        ----------
        - `df`: pd.DataFrame  
            Input DataFrame to filter.
        - `col`: str  
            Name of the column whose unique values will be counted.
        - `my_groupby`: str  
            Column name used to group the DataFrame before counting unique values.
        - `limit`: int  
            Minimum number of distinct values required for a group to be kept.

        Returns
        -------
        - `pd.DataFrame`  
            A filtered DataFrame containing only the rows belonging to groups that meet the
            minimum unique-value requirement.

        """
        
        # count the number of unique values
        chla_unique_count = df.groupby(my_groupby)[col].nunique(dropna=False)

        # Filter out dates where the number of distinct values in `col` is less than `limit`
        dates_to_keep = chla_unique_count[chla_unique_count >= limit].index

        # Filter the original DataFrame to keep only the times with enough distinct 'Chla' values
        return df[df[my_groupby].isin(dates_to_keep)]
    
    def remove_few_values(self, df: pd.DataFrame, col:str, my_groupby: str, limit: int) -> pd.DataFrame:
        """Keep only groups that have at least `limit` number of values. """
        return df.groupby(my_groupby).filter(lambda x: x[col].shape[0] >= limit)

    def remove_high_low(self, df: pd.DataFrame, col:str, lim_min: float, lim_max: float) -> pd.DataFrame:
        """
        Filters a DataFrame by keeping rows where the values of a specified column
        are outside a given range.

        This function selects rows where the value in column `col` is either less than
        or equal to `lim_max` **or** greater than or equal to `lim_min`, effectively
        removing only those rows whose values fall strictly between the two limits.

        Parameters
        ----------
        - `df`: pd.DataFrame  
            The input DataFrame to filter.
        - `col`: str  
            Name of the column to apply the filtering on.
        - `lim_min`: float  
            Minimum threshold. Values below this threshold will be kept.
        - `lim_max`: float  
            Maximum threshold. Values above this threshold will be kept.

        Returns
        -------
        - `pd.DataFrame`  
            A filtered DataFrame containing only rows where `col` is outside the
            (`lim_min`, `lim_max`) interval.

        """
        y = df[col]
        return df[(y <= lim_max) | (y >= lim_min)]
    
    def remove_below_depth(self, df: pd.DataFrame, max_depth: float) -> pd.DataFrame:
        """Removes all measurements taken below `max_depth`."""
        return df[df[self.depth]<max_depth]
    
    def remove_repeating_values_sr(self, df: pd.DataFrame, col: str, window_size: int) -> pd.DataFrame:
        """If a linear relationship of `window_size` points is found in column `col` with R2 threshold greater than 0.98, then the group is removed.
        This does not check every group: the group is removed as soon as one such linear relationship is found,
        hence the short circuit (sr) nature of the function. If the mean of the considered points in the window is
        below 20, then their linear relationship is not checked and we carry on. This is to avoid removing low values,
        and because the only strange profiles that were observed with such a pattern had values above 20."""
        
        grouped = df.copy().groupby(self.groupby)
        R2_threshold = 0.98

        def should_keep_group(group: pd.DataFrame) -> bool:
            """
            Checks a group for linear segments.
            Returns False as soon as a linear segment is found (short-circuits).
            Returns True if no linear segments are found after checking all windows.
            """
            rolling_windows = group[[self.depth, col]].rolling(window=window_size)
            
            # Iterate directly over the windows
            for window in rolling_windows:
                # The first few iterations will have fewer points than window_size.
                # We need at least 2 points to calculate a line.
                if len(window) < 2:
                    continue
                
                # window is now a DataFrame slice with 'depth' and 'col'
                x_vals = window[self.depth].values
                y_vals = window[col].values

                if np.median(y_vals) < 20.: 
                    # avoid tails of measurements, which are often close to 0 and quite flat.
                    # I am not certain if there are no strange measurements with linear sections under the value of 20, but 
                    # this method will still help eliminate some strange measurements
                    continue

                # Check for variance; if no variance, it's perfectly linear
                if np.var(y_vals) == 0:
                    return False # Found a flat horizontal line, drop the group
                
                # Perform linear regression
                _, _, r_value, _, _ = linregress(x_vals, y_vals)
                r_squared = r_value**2
                
                # The short-circuit condition
                if r_squared >= R2_threshold:
                    # We found a linear segment. We can stop checking this group
                    # and immediately decide to drop it.
                    return False
            
            # If the loop completes without finding any linear segments, keep the group.
            return True

        # .filter() will keep groups for which should_keep_group returns True
        filtered_df = grouped.filter(should_keep_group)
        
        return self._remap_meas_id(filtered_df)
    
    def remove_repeating_values(self, df: pd.DataFrame, col: str, window_size: int) -> pd.DataFrame:
        
        grouped = (df.copy()).groupby(self.groupby)
        R2_threshold = 0.99

        def r_squared_for_window(window):
            """
            Calculates the R-squared value for a given window.
            """
            # window will be a NumPy array of shape (window_size, 2)
            # The window must have at least 2 points to calculate a line
            if len(window) < 2:
                return np.nan
            
            x_vals = window[:, 0]  # depth
            y_vals = window[:, 1]  # chla
            
            # Check for variance; if all x or y values are the same, r-squared is undefined
            if np.var(x_vals) == 0 or np.var(y_vals) == 0:
                return 1.0 if np.var(y_vals) == 0 else np.nan
                
            _, _, r_value, _, _ = linregress(x_vals, y_vals)
            return r_value**2
                
            
        filtered_df = grouped.filter(lambda group: 
            # 1. Roll on a single column to get the window indices
            group[col].rolling(window=window_size)
            # 2. Apply a function that uses the window's index to slice the group
            .apply(lambda window_series: 
                   r_squared_for_window(group.loc[window_series.index, [self.depth, col]].values)
                   )
            # 3. Find the max R-squared and compare to the threshold
            .max() < R2_threshold
        )
        return self._remap_meas_id(filtered_df)
    
    def get_sunrise_sunset(self, df, time_col: str, get_sunrise: bool, get_sunset: bool):
        """Given a pandas df with a time column, computes the sunrise and/or sunset at Ouchy for the given dates.
        Returns a date series, sunrise maps and/or sunset maps. If one value is set to `False`, `None` will be returned
        for the corresponding variable.

        Parameters:
        ------------------------
        - `df`: pandas df to compute the sunrise and/or sunset time
        - `time_col`: name of the column containing the time values
        - `get_sunrise`: whether to compute the sunrise time
        - `get_sunset`: whether to compute the sunset time.

        Returns:
        --------------------------
        -`date_series`: pandas series with the day on which every observation was made <br>
        -`sunrise_map`: sunrise time for each day in date_series <br>
        -`sunset_map`: sunset time for each day in date_series. <br>
        """

        if time_col not in df.columns:
            raise ValueError(f"The column '{time_col}' does not exist in the DataFrame.")
        if df.empty:
            raise ValueError("The DataFrame is empty.")
        if not (get_sunrise or get_sunset):
            print("No sunrise or sunset computations were requested.")
            return (df, None, None)
        
        df = df.copy()
        df[time_col] = pd.to_datetime(df[time_col], dayfirst=True)

        local_tz = ZoneInfo("UTC")

        df[time_col] = df[time_col].dt.tz_localize(local_tz, ambiguous='NaT', nonexistent='NaT')
        # Drop rows where localization produced NaT (these were impossible times)
        n_before = len(df)
        clipped_df = df.dropna(subset=[time_col])
        n_after = len(clipped_df)
        n_dropped = n_before - n_after
        if n_dropped:
            warnings.warn(f"Dropped {n_dropped} rows with impossible (nonexistent) local times due to DST spring-forward.")

        if clipped_df.empty:
            # nothing left after dropping impossible times
            return clipped_df

        observer = ephem.Observer()
        sun = ephem.Sun()
        observer.lat = '46.5042413164' #Latitude for Ouchy
        observer.lon = '6.6227225091'  #Longitude for Ouchy
        observer.elev = 372. #Elevation of Lake Geneva, in meters

        def sun_local_for_date(date_obj: datetime.date, sunset: bool):
            # date_obj is a datetime.date in local timezone
            # get local midnight, convert to UTC, set observer.date in UTC
            midnight_local = datetime(date_obj.year, date_obj.month, date_obj.day, tzinfo=local_tz)
            midnight_utc = midnight_local.astimezone(timezone.utc)
            observer.date = midnight_utc  # PyEphem uses UTC internally
            # naive datetime in UTC
            sr_utc = observer.next_rising(sun).datetime() if not sunset else observer.next_setting(sun).datetime()
            sr_utc = sr_utc.replace(tzinfo=timezone.utc)
            return sr_utc.astimezone(local_tz)  # return tz-aware local datetime

        # compute sunrise once per unique date
        dates_series = clipped_df[time_col].dt.date
        unique_dates = pd.Series(dates_series.unique())
        sunrise_map, sunset_map = None, None

        if get_sunrise:
            sunrise_map = {d: sun_local_for_date(d, False) for d in unique_dates}
            
        if get_sunset:
            sunset_map = {d: sun_local_for_date(d, True) for d in unique_dates}

        return (df, dates_series, sunrise_map, sunset_map)


    
    def filter_sunrise(self, df: pd.DataFrame, time_col: str) -> pd.DataFrame:
        """
        Filters the provided DataFrame with respect to sunrise. This method removes rows with observations that were made
        outside of the time window [2:00, sunrise). Sunrise is calculated for Ouchy, Lausanne and depends on each day of the year.

        For summer and winter time, we currently drop impossible or ambiguous hours. After inspecting the Léxplore dataset,
        it seems that the offset is corrected only on the day after. We do not take this into account as 1 hour after sunrise
        in march seems like an acceptable error margin for two days of the year. 
        
        Parameters
        ------------------
        - `df`: DataFrame to filter
        - `time_col`: name of the column that contains the day and hour values.

        Returns
        -------------
        - Filtered DataFrame
        """
        

        #drop all measurement made between 10am and 2am
        #rough_mask = (df[time_col].dt.hour >= 2) & (df[time_col].dt.hour<=10)
        #clipped_df = df.loc[rough_mask].reset_index(drop=True)
        clipped_df = df.copy()

        (clipped_df, dates_series, sunrise_map, sunset_map) = self.get_sunrise_sunset(clipped_df, time_col,
                                                                                       get_sunset=True, get_sunrise=True)
        # map to each row
        sunrise_datetimes = dates_series.map(sunrise_map)
        sunset_datetimes = dates_series.map(sunset_map)

        # build interval [02:00, sunrise)
        # start_of_window = clipped_df[time_col].dt.normalize() + pd.Timedelta(hours=2)  # tz-aware midnight + 2h
        # mask = (clipped_df[time_col] > start_of_window) & (clipped_df[time_col] < sunrise_datetimes)

        mask = (clipped_df[time_col] > sunset_datetimes) | (clipped_df[time_col] < sunrise_datetimes)

        return clipped_df.loc[mask].reset_index(drop=True)
            
    def _remap_meas_id(self, df):
        """Re-assigns measurement ids if some transformation came to remove some measurements. Also resets indices."""
        if 'measurement_id' in df.columns:
            df.drop(columns=['measurement_id'], inplace=True)
        sort_by = self._append_element(self.groupby, self.depth)
        df.sort_values(by=sort_by)
        df.loc[:, 'measurement_id'] = df.groupby(self.groupby).ngroup()
        return df.reset_index(drop=True)
    
    def _append_element(self, V, N):
        """
        Appends an element N to V.

        If V is a string, it returns a new list [V, N].
        If V is a list, it appends N to V and returns the modified list.
        """
        if isinstance(V, str):
            # If V is a string, create a new list with V and N
            return [V, N]
        elif isinstance(V, list):
            # If V is already a list, append N to it
            V.append(N)
            return V
        else:
            # Optional: Handle other types if necessary
            raise TypeError("Input 'V' must be a string or a list.")
        
    