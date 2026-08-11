import matplotlib.pyplot as plt
from time_series_class import TimeSeries
from typing import Tuple, List
import pandas as pd
import numpy as np
from interpolation import generalized_normal
from scipy.signal import find_peaks_cwt
from scipy.stats import gennorm, linregress

#############################################################################################################
############ SEE THE BOTTOM OF THE SCRIPT FOR AN EXAMPLE USAGE OF ChlaAlhTimeSeries #########################
#############################################################################################################

class ChlaTimeSeries(TimeSeries):
    """
    Abstract class meant to provide utility methods for all DataFrames containing Chla measurements. 

    Methods
    ----------------
    See the functions' documentations for a preciser explanation. <br>
    - `plot_chla_by_date()`: Plot a Chla profile for a requested date.
    - `plot_chla_measurements()`: Plot Chla profiles for requested measurement ids.
    - `plot_DCM_at_depth()`: plots profiles for which the maximum is between specified depths.
    - `plot_DCMs()`: produces a scatter plot with the depth and intensity of each depth in a specified DataFrame.
    - `analyse_profiles()`: analyse profiles to detect flat profiles and profiles with a peak. Returns a new dataframe with relevant values
    See function documentation for more details
    - `flag_suspect_intensity()`: removes profiles whose minimum is too high or whose max is too deep and great.
    - `keep_max_chla_and_depth()`: runs the function `analyse_profiles()` and only keeps the max value of the profile, the depth at which it occurs
    and whether the profile has a peak or not.
    """

    def plot_chla_by_date(self, df: pd.DataFrame, date: str, cols_to_plot: list,
                          date_col: str, depth_limit=75., comment_col=[], vertical=False):
        """
        If requested date is available, plots it with the given conditions by calling the function `plot_chla_by_day`.
        
        Note: the date should be exact, including hours, minutes and seconds if those are available.

        Parameters
        -----------
        - `df`: pd.DataFrame 
                pd.DataFrame to plot. The chla in the column `self.chla` values will be plotted by default.
                The function does nothing if no column named this way is found, or if this value is empty.
        - `measurement_ids` : list of int or str
            List of measurement IDs to filter the DataFrame.
        - `cols_to_plot` : list of str
            List of column names to plot alongside the original Chla values, e.g the interpolated values.
        - `date`: str
             the name of the time/date column of `df`
        - `depth_limit`: float
             maximum depth to which the chla values will be plotted against
        - `comment_col`: list
            The name of the column containing additional comments. Will be plotted along the title.
        - `vertical`: bool
            If set to `True`, the plot will be vertical, i.e depth values decreasing on the y axis, and Chla values
            on the x axis.
        """
        
        date = pd.Timestamp(date)
        if not (df[date_col]==date).any():
            print('Requested date is not available.')
            return
        
        index = df[df[date_col]==date]['measurement_id'].values[0]
        print('index = ', index)
        self.plot_chla_measurements(df=df, measurement_ids=[index, index+1, index-1], cols_to_plot=cols_to_plot, 
                              date=date_col, depth_limit=depth_limit, comment_col=comment_col, vertical=vertical)

    def plot_chla_measurements(self, df: pd.DataFrame, measurement_ids: list, cols_to_plot: list,
                          date: str, depth_limit=75., comment_col=[], vertical=False):
        """
        Plots Chla measurements and interpolated values for specified measurement IDs.

        This function filters the DataFrame based on the provided measurement IDs and plots
        the Chla values against depth. It also plots additional columns specified in
        `cols_to_plot` for comparison.

        Parameters
        -----------
        - `df`: pd.DataFrame
            pd.DataFrame to plot. The chla values will be plotted by default
        - `measurement_ids` : list of int or str
            List of measurement IDs to filter the DataFrame.
        - `cols_to_plot` : list of str
            List of column names to plot alongside the original Chla values, e.g the interpolated values.
        - `date`: str
             the name of the time/date column of `df`
        - `depth_limit`: float
             maximum depth to which the chla values will be plotted against
        - `comment_col`: list
            The name of the column containing additional comments. Will be plotted along the title.
        - `vertical`: bool
            If set to `True`, the plot will be vertical, i.e depth values decreasing on the y axis, and Chla values
            on the x axis.

        """
        # Only consider rows with requested ids
        filtered_df = df[df['measurement_id'].isin(measurement_ids)]
        
        for measurement_id in measurement_ids:
            # Flip the figures depending on the requested orientation
            if vertical:
                plt.figure(figsize=(5, 10))
            else:
                plt.figure(figsize=(10, 5))
            subset = filtered_df[filtered_df['measurement_id'] == measurement_id]
            # Do no plot below requested depth
            subset = subset[subset[self.depth] <= depth_limit]
            # Plot the unfiltered measurements
            if vertical:
                plt.plot(subset[self.chla], subset[self.depth],  marker='o', label='Original Chla', color='black')
            else:
                plt.plot(subset[self.depth], subset[self.chla], marker='o', label='Original Chla', color='black')
            for col in cols_to_plot:
                if vertical:
                    plt.plot(subset[col], subset[self.depth], label=col)
                else:
                    plt.plot(subset[self.depth], subset[col], label=col)
            all_depths = len(subset[self.depth])
            if vertical:
                plt.yticks(subset[self.depth][::max(1,int(all_depths/10))])
            else:
                plt.xticks(subset[self.depth][::max(1,int(all_depths/10))])  # Set x-ticks to the depth values
            specific_date = subset[date].iloc[0]
            #specific_date = pd.to_datetime(specific_date.iloc[0])
            title = f'Chla Measurements and Interpolated Values for {specific_date.strftime("%d-%m-%Y %H:%M:%S")}'

            if len(comment_col)>0:
                title += f'\nComment: '
                for comment in comment_col:
                    if comment in subset.columns:
                        comment_val = subset[comment].iloc[0]
                        title += f'\n {comment} = {comment_val:.3f}'
            if 'unreliable_flag' in subset.columns:
                if subset['unreliable_flag'].iloc[0]:
                    title += f'\n Chla values are deemed unreliable.'
                else:
                    title += f'\n Chla values are deemed reliable.'

            plt.title(title)
            plt.legend()
            if not vertical:
                plt.xlabel(self.depth)
                plt.ylabel(self.chla)
            else:
                plt.ylabel(self.depth)
                plt.xlabel(self.chla)
                ax = plt.gca()
                ax.invert_yaxis()

                ax.xaxis.tick_top()          # move ticks to top
                ax.xaxis.set_label_position('top')
            plt.show()

    def plot_DCM_at_depth(self, df: pd.DataFrame, col: str,
                    depths: Tuple[float, float], plot_range: Tuple[int, int],
                    additional_cols: List[str] = [], vertical=True):
        """
        Plots the profiles from `start` to `stop` for which the maximum chla is observed at depth `depth`.

        Parameters
        ------------
        -`df` DataFrame to work on <br>
        -`col` on which column the DCM should be looked at. Could be either the chla col, or the interpolated chla col <br>
        -`depths` depths between which the maximum is to be found <br>
        -`plot_range`: which profiles to plot, defined by the measurement_id. <br>
        -`additional_cols`: other cols to plot. Note that the raw chla col will always be plotted 
           """
        
        # Get depth at which the maximum occurs and the corresponding row
        (_, maxs_depths, max_chla_rows) = self._max_chla_depth(df, col)
        if col not in additional_cols and col != self.chla:
            additional_cols.append(col)
        depth_min = min(depths)
        depth_max = max(depths)
        start = min(plot_range)
        stop = max(plot_range)

        #argmax = np.where(np.abs(maxs_depths-depth)<0.01)
        # Filter the profiles for the specified depths limits.
        mask = (maxs_depths>=depth_min) & (maxs_depths<=depth_max)
        print('Found ', mask.sum(), ' profiles for depths = [', depth_min, ',', depth_max, ']')
        if mask.sum()>0:
            meas_ids = df.loc[max_chla_rows[mask]]['measurement_id'].values
            # Plot the found profiles
            self.plot_chla_measurements(df=df, measurement_ids=meas_ids[start:stop], cols_to_plot=additional_cols,
                                  date=self.groupby, depth_limit=np.nanmax(maxs_depths), vertical=vertical)
            
    def _max_chla_depth(self, df, col:str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns
        ---------------
        -`maxs_chla`: max chla value for each group
        -`maxs_depths`: depths at which the maxim occur
        -`id_max_chla`: index of the max chla value of `df`, e.g if a maximum is observed at row 3, this would return 3."""
        #Get indices of maximum chla value for each date
        id_max_chla = df.groupby(self.groupby)[col].idxmax()
        #Store these chla values
        try:
            max_chla_rows = df.loc[id_max_chla]
        except KeyError:
            print('hum')
        maxs_chla = max_chla_rows[col].values
        #Store the depths at which they occur
        maxs_depths = max_chla_rows[self.depth].values
        return (maxs_chla, maxs_depths, id_max_chla.values) #last variable is the indices of the maxima

    def plot_DCMs(self, df, col: str = None, time_col: str = None, split_date: str = None, title: str=None):
        """
        Plots the intensity and depth of each DCM in `df`. The intensity is based on the z-score of the maximum
        to see how intense the peak really is.

        Parameters:
            df (pd.DataFrame): The input dataframe.
            col (str, optional): The column to analyze (e.g., chlorophyll). Defaults to self.chla.
            time_col (str, optional): The name of the datetime column. Required if using split_date.
            split_date (str, optional): A date string (e.g., '2022-01-01'). If provided,
                                        points before this date are plotted as 'x' and points
                                        on or after are plotted as 'o'.
        """
        if col is None:
            col = self.chla

        grouped = df.groupby(self.groupby)[col]
        group_means = grouped.transform('mean')
        group_stds = grouped.transform('std', ddof=0)
        group_maxs = grouped.transform('max')
        df['z_score'] = (group_maxs - group_means) / np.where(group_stds > 0, group_stds, np.nan)

        # 1. Get the maxima data using your helper function
        (_, _, id_max_chla) = self._max_chla_depth(df, col)

        # 2. Create a focused DataFrame containing only the data for the maxima points.
        #    This makes it much easier to handle all the associated values (depth, chla, z-score, time).
        maxima_df = df.loc[id_max_chla].copy() # Use .copy() to avoid SettingWithCopyWarning

        # --- PLOTTING LOGIC ---
        plt.figure(figsize=(12, 6))
        if title is None:
            title = col
        plt.title('Scatter plot of ' + title)

        # 4. Check if a date split is requested
        if split_date and time_col:
            # Ensure the time column is in datetime format for correct comparison
            maxima_df[time_col] = pd.to_datetime(maxima_df[time_col])
            split_timestamp = pd.to_datetime(split_date)
            
            # Create two separate dataframes for plotting
            before_df = maxima_df[maxima_df[time_col] < split_timestamp]
            after_df = maxima_df[maxima_df[time_col] >= split_timestamp]
            
            # Get the global min/max for the colorbar to ensure it's consistent across both plots
            z_min = maxima_df['z_score'].min()
            z_max = maxima_df['z_score'].max()

            # Plot points BEFORE the split_date as crosses ('x')
            plt.scatter(
                before_df[col], before_df[self.depth], 
                c=before_df['z_score'], cmap='turbo',
                marker='x', label=f'Before {split_date}',
                vmin=z_min, vmax=z_max
            )

            # Plot points ON or AFTER the split_date as circles ('o')
            sc = plt.scatter(
                after_df[col], after_df[self.depth], 
                c=after_df['z_score'], cmap='turbo',
                marker='o', label=f'On/After {split_date}',
                vmin=z_min, vmax=z_max
            )
            
            plt.legend(loc='lower right') # Add a legend to explain the markers

        else:
            # Original behavior: plot all points with the same marker if no date is given
            sc = plt.scatter(
                maxima_df[col], maxima_df[self.depth], 
                c=maxima_df['z_score'], cmap='turbo'
            )

        # 5. Create the colorbar and labels
        cb = plt.colorbar(sc)
        cb.set_label('z-score')
        plt.ylabel(self.depth)
        plt.xlabel(self.chla)
        plt.gca().invert_yaxis()
        plt.gca().xaxis.tick_top()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.show()

    def flag_suspect_intensity(self, df: pd.DataFrame, col: str,
                                depth_limit_for_max: float) -> pd.DataFrame:
        """
        Removes profiles with suspect intensity measurements.
        
        This method removes the profile if
        - the minimum value in `col` is greater than 8.84 <br>
        or if <br>
        - the z-score of the maximum in `col` is greater than 3 and the depth of the maximum is beyond `depth_limit`. 

        These conditions were derived from observations on the chemical measurements at SHL2.
        
        Parameters
        --------------------
        - `df`: Input DataFrame
        - `col`: Column containing intensity measurements
        - `depth_limit_for_max`: flags group as unreliable if profile has its max beyond this depth
        
        Returns
        ---------------------
        - DataFrame where strange measurements were removed
        """
        # Create a copy to avoid modifying the original DataFrame
        flagged_df = df.copy()

        grouped = flagged_df.groupby(self.groupby)[col]
        (_, max_depths, _) = self._max_chla_depth(flagged_df, col)
        group_means = grouped.transform('mean')
        #Some values are likely missing or were removed during cleaning, so use Bessel's correction
        group_stds = grouped.transform('std', ddof=1).replace(0, np.nan)
        group_maxs = grouped.transform('max')
        group_mins = grouped.transform('min')
    
        z_score = (group_maxs - group_means) / group_stds

        # ======= Remove profile if min value is too high =========
        min_too_high = group_mins>8.84
        #This 8.84 value corresponds to max(min (Shl2 chemical Chla measurements) )

        # ======= Remove profile if max is deep and not too low and if z-score is high an
        depth_mask = max_depths>=depth_limit_for_max 
        #depth_mask is of length (number of groups,), therefore we expand it
        unique_groups = df[self.groupby].unique()
        gmap = dict(zip(unique_groups, depth_mask))
        big_depth_mask = df[self.groupby].map(gmap).to_numpy()
        z_score_mask = (z_score > 3.) & (group_maxs>5.)

        # ======= Remove profile if z-score of max is too high ==========
        high_z = z_score>8.

        # ====== Remove profile if there is a chla concentration higher than 20 below 30m
        def _too_high_too_deep(grp):
            return bool(((grp[self.depth] > 30.0) & (grp[col] > 20.0)).any())
        g = flagged_df.groupby(self.groupby)
        group_too_high_too_deep = g.apply(_too_high_too_deep, include_groups=False)

        # ====== Remove profile if gradient is too high =========
        GRAD_THR = 100.0
        def _grad_too_high(grp):
            # compute |Δchla / Δz| and ignore zero dz
            dz = grp[self.depth].diff().abs()
            dv = grp[col].diff().abs()
            dz = dz.replace(0, np.nan)
            grads = (dv / dz).abs()
            return bool((grads > GRAD_THR).any())
        group_grad_too_high = g.apply(_grad_too_high, include_groups=False)
        
        remove_mask = min_too_high | (big_depth_mask&z_score_mask) | high_z
        group_unreliable = group_too_high_too_deep | group_grad_too_high

        flagged_series = flagged_df[self.groupby].map(group_unreliable.to_dict()).fillna(False).astype(bool)

        # reliable_profile = not unreliable
        flagged_df['reliable_profile'] = ~(remove_mask.astype(bool) | flagged_series.values)
            
        return flagged_df
    
    def _find_and_process_peaks(self, group, col):

        """Finds peaks using the function with wavelets from scipy. If more than on peak is found, the 
        two greatest are returned.

        This function is obsolete.
        """

        profile_values = group[col].values
        depth_values = group[self.depth].values

        peak_indices = find_peaks_cwt(profile_values, widths=np.arange(10, 25))
        if len(peak_indices) == 0:
            # No peaks were found, return NaNs
            return pd.Series({
                'max1': np.nan, 'param_mu': np.nan,
                'max2': np.nan, 'param_mu2': np.nan
            })
        
        # Extract the values and depths at the peak locations
        peak_vals = profile_values[peak_indices]
        peak_depths = depth_values[peak_indices]
        partially_sorted = np.argpartition(peak_vals, -2)
        largest = partially_sorted[-1]


        # --- Extract the top one or two peaks ---
        # Get the top peak
        max1 = peak_vals[largest]
        param_mu1 = peak_depths[largest]

        # Get the second peak if it exists
        if len(peak_indices) > 1:
            second_largest = partially_sorted[-2]
            max2 = peak_vals[second_largest]
            param_mu2 = peak_depths[second_largest]
        else:
            max2 = np.nan
            param_mu2 = np.nan
            
        # Return the results as a Series. `apply` will turn these into a DataFrame.
        return pd.Series({
            'max1': max1, 'param_mu': param_mu1,
            'max2': max2, 'param_mu2': param_mu2
        })
    
    def _gennorm_model(self, x, a, b, p, mu, sigma):
            """The generalized gaussian a+b(exp(|(x-mu)/sigma|^p))"""
            return a+b*gennorm.pdf(x, beta=p, loc=mu, scale=sigma)
    
    def _gennorm_prime(self, x, b, p, mu, sigma) -> np.ndarray:
            """The derivate of the generalized gaussian b(exp(|(x-mu)/sigma|^p))(p(mu-x)/(sigma^2)|(x-mu)/sigma|^(p-2))"""
            return self._gennorm_model(x, 0., b, p, mu, sigma)*( p*(mu-x)/(sigma**2) * np.abs((x-mu)/sigma)**(p-2.))
    
    def _detect_flat_with_derivative(self, group) -> float:
        """Flags profiles as flat if the derivative of the generalized gaussian is negative for x>=15
        and the third greatest value of the derivative is less than 0.1 for x<15.
        
        This function seems to produce many false positives, and was therefore unused.
        """

        x = group[self.depth].values

        b = group['param_b'].values[0]
        p = group['param_p'].values[0]
        mu = group['param_mu'].values[0]
        sigma = group['param_sigma'].values[0]

        derivative = self._gennorm_prime(x, b, p, mu, sigma)
        if not np.any(derivative[x>=15.]>0.) and np.partition(np.abs(derivative[x<15.]), -3)[-3]<0.1:
            return -np.partition(np.abs(derivative[x<15.]), -3)[-3]
        else:
            return 1.
    
        
    def _flag_sparse_profiles(self, x: np.ndarray, y: np.ndarray)->bool:
        """Returns `True` if profile is okay, `False` otherwise. Checks if profile is empty, if it has enough values 
        before 35m and if it has values before 15m and between 15m and 35m."""

        vals = y

        def check_ok(mask: np.ndarray, limit_ok_vals: int) -> bool:
            return (np.count_nonzero(mask)>limit_ok_vals and np.count_nonzero( ~np.isnan(vals[mask]) )>limit_ok_vals)

        if np.all(np.isnan(vals)) or vals.size==0: #Check if group has some valid values.
           
            return False
        
        depths = x
        assert depths.shape==vals.shape, "The provided values are of different shape. Function 'detect_flat' cannot proceed."

        mask_shallow = depths<=5.
        mask_mid = (~mask_shallow) & (depths<15.)
        mask_deep = (depths>15.) & (depths<30.)
        mask_deeep = depths>30.

        #if check_ok(mask_shallow, 10) and check_ok(mask_mid, 40) and check_ok(mask_deep, 40) and check_ok(mask_deeep, 10):
        if check_ok(mask_shallow, 1) and check_ok(mask_mid, 0) and check_ok(mask_deep, 0) and check_ok(mask_deeep, -1):
            return True
        else:
            # If there are no valid numbers before 5 meters, or
            # If there are no valid numbers between 5m and 25m, or
            # If there are no valid numbers after 15m, we can't analyze it.
            return False

    
    def _detect_flat(self, group: pd.DataFrame.groupby, col: str) -> float:
        """A profile will be flagged as having no peak if at least one of the following holds true:
        - The max of the values before 35 meters is less than 1.5 times the mean before 35 m (max(Chla|_{<=35m}))<1.5mean(Chla|_{<=35m}))
        - The 97th percentile of values before 30 meters is less than 2 (np.percentile(vals[depths<30.], 97.)<lower_limit)
        - The 97th percentile and 4th percentile before 15m are less than .5 apart and the 97th percentile is greater than
        the 98th percentile between 15 and 30 meters.

        If there are not enough values in either of the following intervals [0, 5], (5, 15), (15, 30), (30, +infty),
        the function will return np.nan.
        If there are enough values, the function will return the max value if the profile was determined as flat, and -1 otherwise.
        """

        vals = group[col].values
        depths = group[self.depth].values

        if not self._flag_sparse_profiles(x=depths, y=vals):
            return np.nan
        
        # We are guaranteed to have at leat 10 values in [0, 5m], at least 40 values in (5m, 25m] and at least 
        # 40 values in (15m, ...)
        try:
            mask_35 = depths<=35.
            mask_after_15 = depths>15.
            vals_before_35 = vals[mask_35]
            vals_for_flat = vals[~mask_after_15]
            vals_15_30 = vals[(depths<30.) & mask_after_15]
            lower_limit = 2. # Threshold to analyse data. If too much of the data is below this number, the profile will be deemed flat.

            
            my_max = np.nanmax(vals_before_35)
            mean_35 = np.nanmean(vals_before_35) 

            if my_max<1.5*mean_35 or my_max<0.5+mean_35:
                return my_max

            if not np.any(depths<30.):
                too_low=np.nanmax(vals_before_35)<lower_limit
            else:
                too_low = np.percentile(vals[depths<30.], 97.)<lower_limit # Restrict to 30 meters, because the values after that bias the estimate.
            if too_low:
                return my_max
            
            if not np.any(~mask_after_15):
                vals_for_flat=vals_before_35
            else:
                #97% of values until 15m are under this value
                shallow_high_percentile = np.percentile(vals_for_flat, 97.) 
                # Checks if values 94% of values are less than .5 apart in the first 15m
                is_flat_shallow = (shallow_high_percentile-np.percentile(vals_for_flat, 3.))<.5 
                # Checks if 94% of values are less than 1 apart in the first 15m and if there are not many higher values after that until 35m.
                is_flat = is_flat_shallow and (shallow_high_percentile > np.percentile(vals_15_30, 98.))
            
            if is_flat : # or ( percentile_95-np.percentile(vals_before_35, 5) ) < 1.55:
                return my_max
            else:
                return -1       
        except (IndexError):
            print(IndexError)
            return np.nan


    def analyse_profiles(self, df: pd.DataFrame, col: str, groupby: str, gaussian=True) -> pd.DataFrame:
        """
            Analyze profiles in a DataFrame to detect flat profiles, single-peak profiles, and double-peak profiles.

            This function processes the input DataFrame `df` to identify and analyze different types of profiles
            based on the specified column `col` and grouping criteria `groupby`. It detects flat profiles,
            fits generalized Gaussian models `p(x; a, b, p, mu, sigma)` to non-flat profiles. <br>
            Flat profiles will have `np.nan` as peak depths, and the maximum of the values before 35m as maximum. <br>
            One peak profiles will have `mu` from the generalized gaussian as peak depths, and `p(mu; a, b, p, mu, sigma)` as maximum.

            A profile will be flagged as having no peak if at least one of the following holds true:
            - The max of the values before 35 meters is less than 1.5 times the mean before 35 m (max(Chla|_{<=35m}))<1.5mean(Chla|_{<=35m}))
            - The 97th percentile of values before 30 meters is less than 2 (np.percentile(vals[depths<30.], 97.)<lower_limit)
            - The 97th percentile and 4th percentile before 15m are less than .5 apart and the 97th percentile is greater than
            the 98th percentile between 15 and 30 meters.

            For every profiles determined as having a peak, an additional test will be carried out. If the third max value of the 
            derivative of the gaussian before 15m is less than 0.1 and is non-positive after 15m, the profile will be 
            re-labeled as flat.

            Parameters
            --------------
            df : pandas.DataFrame
                The input DataFrame containing the profiles to be analyzed.
            col : str
                The column name in `df` that contains the profile values to be analyzed.
            groupby : str or list of str
                The column name(s) in `df` to group the data by for analysis.

            Returns
            -----------
            pandas.DataFrame
                A DataFrame containing the analyzed profiles with additional columns for peak properties:
                - 'peaks': Indicates whether the profile is flat (0), has one peak (1), or has two peaks (2).
                - 'G_N': The Gaussian fit parameter.
                - 'param_r_squared': The R-squared value of the Gaussian fit.
                - 'max1': The value of the first peak.
                - 'param_mu': The depth of the first peak (NaN if not applicable).

            Notes:
            ------
            - The function first detects flat profiles and assigns a median value to 'max1' for these profiles.
            - It then fits a generalized normal distribution to profiles that might have one peak and discards
            profiles with poor fit quality (R-squared value below 0.1). This is to ignore profiles whose fitting failed.
            - For profiles that might have two peaks, it uses peak detection to identify and process the peaks.
            - The final DataFrame is a concatenation of flat profiles, single-peak profiles, and double-peak profiles,
            ensuring all pieces have the same columns before stacking.
            - The function sorts the final DataFrame by the grouping criteria and depth for a clean output.
        """

        df_copy = df.copy()

        # Detect if profile is flat. A new column is appended to the dataframe named 'peaks' with its max value if the 
        # profile is flat, and -1 otherwise.
        peaks_map = df_copy.groupby(groupby).apply(self._detect_flat, col=col, include_groups=False)
        df_copy['peaks'] = df_copy[groupby].map(peaks_map)
        peaks_dict = peaks_map.to_dict()   # keys are tuples: (Date, Meas Tool)

        # ensure Date types match the keys in peaks_dict. If peaks_dict keys have strings, convert df_copy['Date'] to str:
        # df_copy['key'] = list(zip(df_copy['Date'].astype(str), df_copy['Meas Tool'].str.strip()))

        # assuming you converted Date to datetime in both sides (recommended):
        #df_copy['peaks'] = df_copy[['Date','Meas Tool']].apply(lambda r: peaks_dict.get((r['Date'], r['Meas Tool'])), axis=1)


        # Remove profiles that did not pass the sparse check.
        df_copy.dropna(subset=['peaks'], inplace=True)

         # --- 1. Process FLAT profiles ---
        flat_profiles = df_copy[df_copy['peaks']>0].copy()
        
        flat_profiles['max_chla'] = df_copy['peaks'] 
        flat_profiles['depth_of_max_chla'] = np.nan
        flat_profiles['peaks']=0
        #flat_profiles['max2'] = np.nan
        #flat_profiles['param_mu2'] = np.nan

        # --- 2. Process profiles that might have ONE peak ---
        profiles_to_fit = df_copy[df_copy['peaks']<-0.1]

        if not gaussian:
            one_peak_profiles = profiles_to_fit.copy()
            one_peak_group = profiles_to_fit.groupby(self.groupby)[col]
            one_peak_profiles['max_chla'] = one_peak_group.transform('max')
            idx = one_peak_group.idxmax()
            max_depth_by_group = profiles_to_fit.loc[idx.values].set_index(idx.index)[self.depth]
            one_peak_profiles['depth_of_max_chla'] = profiles_to_fit[self.groupby].map(max_depth_by_group)
            one_peak_profiles['peaks']=1
            final_cols = df.columns.tolist() + ['peaks', 'max_chla', 'depth_of_max_chla']
            pass
        else:

            profiles_with_gaussian = generalized_normal(profiles_to_fit, groupby, "G_N", col, self.depth)

            # Discard profiles with very bad fit. Usually the generalized_normal function did not converge in this case.
            poor_r2_mask = profiles_with_gaussian['param_r_squared']<0.1
            profiles_with_gaussian = profiles_with_gaussian[~poor_r2_mask]

            # Profiles with a good single-peak fit
            good_fit_mask = profiles_with_gaussian['param_r_squared']>=0.1
            one_peak_profiles = profiles_with_gaussian[good_fit_mask].copy()
            one_peak_profiles['peaks'] = 1
            #one_peak_map = one_peak_profiles.groupby(groupby).apply(self._detect_flat_with_derivative, include_groups=False)
            #one_peak_profiles['peaks'] = one_peak_profiles[groupby].map(one_peak_map)
            #one_peak_profiles.drop(columns = ['param_a', 'param_b', 'param_p', 'param_sigma'], axis = 1, inplace=True)

            #one_peak_profiles['max2'] = np.nan
            #one_peak_profiles['param_mu2'] = np.nan
            
            # --- 3. Process profiles that might have TWO peaks ---
            """ two_peaks_profiles_initial = profiles_with_gaussian[ ~ good_fit_mask].copy()
            two_peaks_profiles_initial['peaks'] = 2
            peak_properties = two_peaks_profiles_initial.groupby(self.groupby).apply(lambda g: self._find_and_process_peaks(g, col), include_groups=False)
            # We drop the columns from the poor single-gaussian fit and use our new ones
            cols_to_drop = ['max1', 'param_mu', 'param_r_squared'] # Drop old fit results
            two_peaks_profiles = two_peaks_profiles_initial.drop(columns=cols_to_drop, errors='ignore')
            two_peaks_profiles = pd.merge(
                two_peaks_profiles, 
                peak_properties, 
                left_on=self.groupby, 
                right_index=True, 
                how='left'
            ) """

            # --- 4. Concatenate all results ---
            # Ensure all pieces have the same columns before stacking
            final_cols = df.columns.tolist() + ['peaks', 'G_N', 'param_r_squared', 'max_chla', 'depth_of_max_chla']#, 'max2', 'param_mu2']
        
        # Reindex to ensure column consistency, filling missing with NaN
        flat_profiles = flat_profiles.reindex(columns=final_cols)
        one_peak_profiles = one_peak_profiles.reindex(columns=final_cols)
        #two_peaks_profiles = two_peaks_profiles.reindex(columns=final_cols)
        
        final_df = pd.concat([flat_profiles, one_peak_profiles], #two_peaks_profiles], 
                             ignore_index=True)
        
        final_df.sort_values(by=self._append_element(self.groupby, self.depth), inplace=True)

        return final_df

    """ def flag_suspect_intensity(self, df, col, depth_limit_for_max=25.):
        return super().flag_suspect_intensity(df=df, col=col, 
                                              depth_limit_for_max=depth_limit_for_max) """

    def keep_max_chla_and_depth(self, df: pd.DataFrame, col: str, gaussian=True)-> pd.DataFrame:
            """Returns a df with only one row per measurement and three columns:
            whether there is a peak or not, the value of the maximum chla for this measurement
            , its depth if it exists and a NaN otherwise.
            
            Parameters
            --------------------
            - `df`: pd.DataFrame
                The DataFrame to analyse
            -`col`: str
                column of `df` that will be analyzed, i.e determined whether there is a peak, its intensity and depth.
            """
            labeled_df = self.analyse_profiles(df=df, col=col, groupby=self.groupby, gaussian=gaussian)
            #cols = labeled_df.columns
            df_for_ml = labeled_df.drop(columns = [self.depth, self.chla, "measurement_id"])
            return df_for_ml.groupby(self.groupby).nth(0)
    

class ChlaAlhTimeSeries(ChlaTimeSeries):
    """
    This data class is meant to have the following columns:
    - `depth`: depth measurements.
    - `time`: time measurements
    - `Chla`: Chla measurements
    - `aLH676`: aLH measurements
    - `PAR`: par measurements

    Expected attributes
    -------------------
    - `self.df`: pd.DataFrame 
        The pandas DataFrame holding the above information
    - `self.depth`: str
        The name of the column in `self.df` containing depth measurements
    - `self.time`: str
        The name of the column in `self.df` containing time measurements
    - `self.chla`: str
        The name of the column in `self.df` containing Chla measurements
     - `self.alh`: str
        The name of the column in `self.df` containing aLH measurements
    - `self.par`: str
        The name of the column in `self.df` containing par measurements
    - `self.groupby`: str
        The name of the column with which the _groupby_ operations will be applied. Is usually the same as `self.time`.

    Methods
    --------------------
    - `csv_to_df`: reads data to a csv file, stores it in `self.df` and assigns names to the other attributes.
    - `clean_data`: removes profiles with many NaNs or few values.
    - `correct_chlf`: Applies correction to ChlF measurements using aLH measures. See the documentation of the function
                    for more details.
    - All the methods in the superclass `ChlaTimeSeries`.
    """
    def csv_to_df(self, file_pattern: str='../../../netcdf/lexplore_thetis_alh_csv/L2_THETIS_GRID_20*_20*.csv',
                   time_format: str='%Y-%m-%d %H:%M:%S', sep = ',', encoding = 'ISO-8859-1',
                   cols = ['depth', 'time', 'chla (μg/L)', 'aLH676 (m-1)', 'par (μmol/m²/s)']):
        
        df_combined = super().csv_to_df(file_pattern, sep, encoding, time_format, cols)
        self.df = df_combined.sort_values(by=[cols[1], cols[0]])
        self.df['measurement_id'] = self.df.groupby(cols[1]).ngroup()
        self.depth, self.time, self.chla, self.alh, self.par = cols
        self.groupby = self.time

    def transo_df_time(self, df: pd.DataFrame, time_format: str, cols: list) -> pd.DataFrame:
    
        try:
            # Convert date column to datetime
            date_col = cols[1]
            df[date_col] = pd.to_datetime(df[date_col], format=time_format)
            
            # Columns to convert (using column indices)
            comma_cols_indices = [0, 2, 3, 4]
            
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
        
    def clean_data(self, df, col, my_groupby='time', 
                   filter_values=False, depth_limit=None, 
                   remove_nans=True, max_nbr_nans=100, 
                   remove_unique_values=False, limit_unique=6, 
                   remove_high_low=False, lim_min=None, lim_max=None, 
                   remove_few_values=True, limit_few=40):
        
        self.cleaned_df = super().clean_data(df, col, my_groupby, 
                                  filter_values, depth_limit, 
                                  remove_nans, max_nbr_nans, 
                                  remove_unique_values, limit_unique, 
                                  remove_high_low, lim_min, lim_max, 
                                  remove_few_values, limit_few)

    def correct_chlf(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the corrected chla from aLH measurements and returns a df with
        two added columns: the Chla measurements corrected for all the measurements, and a column with the
        corrected chla values for the daytime measurements and the measured ChlF values for night measurements.

        The data must have been cleaned in order for this method to work,
        i.e profiles with too few ChlF measurements and too few aLH676 measurements should have been removed. Otherwise,
        a column of NaNs will be returned.

        To correct the measurements taken on day `t`, the method computes the mean of chla values and aLH values of
        night profiles binned into intervals of one meter, i.e for two profiles n_1 and n_2 taken during nighttime,

        n_1: depth chla alH bin

               0.5  1.    0.2  0

               1.   0.9  0.19 1

               1.5 0.91 0.19  1

               2.1 0.89  0.17 2

        n_2: depth chla alH bin

               0.5  1.1 0.21  0

               1.   NaN  NaN  1

               1.5 0.8  0.22  1

               2.4 0.9  0.2   2

        the means will be taken across all bins with the same value for night measurements taken on the same day.

        After this, a linear regression will be taken to find the parameters `m_{night mean, t}`, `p_{night mean, t}`
        of the following approximation:

        `ChlF_{night mean, t} = m_{night mean, t}*aLH(676)_{night mean, t} + p_{night mean, t}`

        Then, the correction for a measurement taken on day `t` at time `h` will be:

        `ChlA_{t, h} = m_{night mean, t}*aLH(676)_{t, h}+p_{night mean, t}`. 

        """

        def lin_regression_for_group(group):
            # group is a DataFrame for one day (all meters for that day)
            x = group[self.alh].to_numpy()
            y = group[self.chla].to_numpy()

            # remove NaNs
            mask = (~np.isnan(x)) & (~np.isnan(y))
            x = x[mask]; y = y[mask]

            # need at least three points
            if x.size < 3 or np.allclose(x, x[0]):
                return pd.Series({'slope': np.nan, 'intercept': np.nan, 'r_value': np.nan, 'x_size': x.size, 'x_std': np.nan})
            """ if np.all(np.isclose(x, x[0])):
                print('alh = ', x) """
            """ if np.nanstd(x)<0.001:
                return pd.Series({'slope': np.nan, 'intercept': np.nan, 'r_value': np.nan, 'x_size': x.size, 'x_std': np.nanstd(x)})
            There seems to be only tiny values so this test does not work
            count    1.818173e+06
            mean     1.850523e-02
            std      3.680984e-02
            min      2.276103e-04
            25%      5.584981e-03
            50%      1.287136e-02
            75%      2.023570e-02
            max      3.933139e-01
            Name: x_std, dtype: float64
 """
            ordered_idx = np.argsort(x)
            try:
                slope, intercept, r, _, _ = linregress(x[ordered_idx], y[ordered_idx])
            except ValueError:
                slope, intercept, r = np.nan, np.nan, np.nan
            return pd.Series({'slope': slope, 'intercept': intercept, 'r_value': r, 'x_size': x.size, 'x_std': np.nanstd(x)})

        time_col = self.time

        (df, dates_series, sunrise_map, sunset_map) = self.get_sunrise_sunset(df, self.time, get_sunset=True, get_sunrise=True)

        sunrise_datetimes = dates_series.map(sunrise_map)
        sunset_datetimes = dates_series.map(sunset_map)

        par_mask = (df[self.par]<50.) | (df[self.par].isna()) 
        # low_par_mask = df[self.par]<1.
        # shallow_mask = df[self.depth]<30.
        morning_mask = (df[time_col] <= sunrise_datetimes) & par_mask 
        #Filter high Par values to be sure, keep measurements for which there are none.
        night_mask = morning_mask | (df[time_col]>= sunset_datetimes)

        day_grouper = pd.Grouper(freq='1D', origin = 'start_day', offset='-90min')
        # Latest sunset in Lausanne is 21:33, so starting to group from 22:30 should be fine.

        #To group measurements by 0.5 meter intervals.
        df['meter'] = pd.cut(df[self.depth], bins=np.linspace(0., 51, 103), labels=np.linspace(0., 50.5, 102), right=False)
        half_past_ten = ( (df[time_col].dt.hour == 22) & (df[time_col].dt.minute >= 30) ) | (df[time_col].dt.hour >= 23)
        morning_profiles = df[morning_mask | (half_past_ten & par_mask)]
        morning_group = morning_profiles.set_index(time_col).sort_index().groupby([day_grouper, 'meter'], observed=True) 
        # `observed=True` ignores empty groups
        morning_chlf_mean = morning_group[self.chla].mean(numeric_only=True) #skip nans for average
        morning_alh_mean = morning_group[self.alh].mean(numeric_only=True)

        #Skip measurement if there is no depth equivalent in alh/chla and merge 
        means = pd.concat([morning_alh_mean, morning_chlf_mean], axis=1, join='inner')
        means.columns = [self.alh, self.chla]
        # reset_index -> columns: time_col (name from grouper), 'meter', alh, chla
        morning_means = means.dropna().reset_index()
        # Compute slope and intercept based on previous values
        # NaNs will be returned for the slope and intercept if they could not be computed.
        params = (morning_means
                .groupby(pd.Grouper(key=time_col, freq='1D', origin='start_day', offset='-90min'))
                .apply(lin_regression_for_group, include_groups=False)
                )        
        params = params.reset_index().rename(columns={time_col: 'day'})
        # Apply them to the correct day. slope and intercept are labelled: day n-1, 22:30.
        params['day'] = ( params['day']+pd.Timedelta(days=1) ).dt.normalize()

        df = df.copy()
        df['day'] = pd.to_datetime(df[time_col]).dt.normalize()  # normalize -> midnight (same as floor('D'))

        # Append slope and intercept
        df = df.merge(params, on='day', how='left')

        # Only compute correction for days with valid slope and intercept.
        have_params = np.isfinite(df['slope']) & np.isfinite(df['intercept'])

        # Compute correction for all the profiles
        df['corrected_chla'] = np.where(
            have_params,
            df['slope'] * df[self.alh] + df['intercept'],
            np.nan
        )

        # Column with no correction of night time profiles
        df['corrected_chla_no_night'] = np.where(
            night_mask,
            df[self.chla],
            df['corrected_chla']
        )      

        # Keep maximum as NPQ underestimates real value
        depth_mask = df[self.depth]<25.
        # Be careful to keep NaNs if the NPQ correction could not be done.
        df['corrected_chla_keep_max'] = np.where(depth_mask,
                                                 df[['corrected_chla_no_night', self.chla]].max(axis = 1, skipna=False),
                                                 df[self.chla]
        )
                                                   
        #df.drop(columns=['meter', 'slope', 'intercept', 'day'], inplace=True)
        return df



class LexpTimeSeries(ChlaTimeSeries):
    """
    Class members are:
    - `df` : holds the data frame of one series of measurements, specified by file_pattern in the constructor.
    Columns will be |Time|Depth|Chla|Date|
    - `cleaned_df`: if the method `clean_data` has been used. Columns will be |Time|Depth|Chla|Date|
    - If the function `interpolate` from interpolation.py has been used, an additional column will be added with the interpolated values.
    """

    def csv_to_df(self, file_pattern: str='../Data/load_lexp_data_v1/data/lexp_D2_*.csv',
                   time_format: str = '%Y-%m-%d %H:%M:%S', sep = ';', encoding = 'ISO-8859-1',
                   cols = ['Time', 'Depth (m)', 'Chla (μg/l)']):
        """
    Retrieves the data in the specified file, and transforms it into a grouped DataFrame, sorted by time and then by depth.
    
    Parameters
    ---------
    - `file_pattern` : str, where the data is located, and is expected to be a .csv file. Be sure to replace the number of the file by * .
                        For exampe '../Data/load_lexp_data_v1/lexp_D2_*.csv' in our case. lexp_D1 sensor was unreliable.
    - `time_format` : str
                    The time format of the csv file, for example '%Y-%m-%d %H:%M:%S'
    - `sep` : How the data is separated in the csv file. Defaults to ';'
    - `encoding` : defaults to 'ISO-8859-1'

    Examples
    --------
    
        Original DataFrame:
        Time  Depth  Chla  Day
    0     1     10   0.5     1
    1     2     20   0.6     2
    2     1     15   0.7     3
    3     3     30   0.8     4
    4     2     25   0.9     5
    5     1      5   1.0     6

    Sorted DataFrame:
        Time  Depth  Chla  Day
    5     1      5   1.0     6
    0     1     10   0.5     1
    2     1     15   0.7     3
    1     2     20   0.6     2
    4     2     25   0.9     5
    3     3     30   0.8     4

    

    """
        df_combined = super().csv_to_df(file_pattern, sep, encoding, time_format, cols)

        self.df = df_combined.sort_values(by=cols[:2])
        #Give same label to measures taken at the same time.
        self.df['measurement_id'] = self.df.groupby(cols[0]).ngroup()
        self.time, self.depth, self.chla = cols[:3]
        self.groupby = self.time

    def transo_df_time(self, df: pd.DataFrame, time_format: str, cols: list) -> pd.DataFrame:
        
        time, depth, chla = cols
        #Ugly check to see whether we are reading the L2_Lexploreldronaut files
        if time_format == '%d/%m/%Y %H:%M:%S':
            df[depth]=df[depth].str.replace(',', '.')

        df=df.astype({depth: float})

        df[time] = pd.to_datetime(df[time], format=time_format)
        
        #debug if the chloro data are empty
        df[chla] = df[chla].astype('str')

        df[chla]=df[chla].str.replace(',', '.')
        df=df.astype({chla: float})
        
        return df
    
    def clean_data(self, df, col: str = 'Chla (μg/l)',
                   filter_values=False, depth_limit=61.,
                    remove_nans: bool = True, max_nbr_nans: int=105,
                    remove_unique_values: bool = False, limit_unique: int=3,
                    remove_few_values: bool = True, limit_few: int=6,
                    remove_high_low: bool = False, lim_min: float=0., lim_max:float = 40.):
        
        self.cleaned_df = super().clean_data(df, col=col, my_groupby=self.time,
                    filter_values=filter_values, depth_limit=depth_limit,
                    remove_nans=remove_nans, max_nbr_nans=max_nbr_nans,
                    remove_unique_values=remove_unique_values , limit_unique=limit_unique,
                    remove_high_low=remove_high_low, lim_min=lim_min, lim_max=lim_max,
                    remove_few_values=remove_few_values, limit_few=limit_few)
        

    def filter_sunrise(self, df: pd.DataFrame, time_col: str) -> pd.DataFrame:
        """
        Only keeps measurements taken between sunset and sunrise assuming UTC timezone. This function creates a new
        dataframe with the filtered rows, sorts the values by time and depth and overwrites the 
        column 'measurement_id' since some measurements and their associated id were droppped in the process.

        Parameters
        -------------
        - `df`: pd.DataFrame
            DataFrame to be filtered
        - `time_col`: str
            The name of the column with the time measurements.
        """
        my_df = super().filter_sunrise(df, time_col).copy()
        if 'measurement_id' in my_df.columns:
            my_df.drop(columns=['measurement_id'], inplace=True)
        my_df.sort_values(by=[self.time, self.depth])
        my_df.loc[:, 'measurement_id'] = my_df.groupby(time_col).ngroup()
        return my_df
    

class LexpTimeSeriesCorrected(ChlaTimeSeries):

    # Remika Gupana's corrections from the paper "Remote sensing of sun-induced fluorescence in a deep lake: 
    # Disentangling quenching mechanisms improves relationship with chlorophyll-a concentration estimates"

    def csv_to_df(self, file_pattern: str = '../Data/CHL_lexp_profiles_corrected_2018-2022/CHL_profiles_2018-2022.csv',
                   time_format: str='%Y-%m-%d %H:%M:%S', sep = ',', encoding = 'ISO-8859-1',
                   cols = ['id', 'Time', 'depth', 'PAR' , 'aLH676', 'CHL' , 'chla_corr']):
        """
    Retrieves the data in the specified file, and transforms it into a grouped DataFrame, sorted by time and then by depth.
    
    Parameters
    ---------
    - `file_pattern` : str, where the data is located, and is expected to be a .csv file. Be sure to replace the number of the file by * .
                        For exampe '../Data/load_lexp_data_v1/lexp_D*_*.csv' in our case.
    - `time_format` : str
                    The time format of the csv file, for example '%Y-%m-%d %H:%M:%S'
    - `sep` : How the data is separated in the csv file. Defaults to ';'
    - `encoding` : defaults to 'ISO-8859-1'

    """
        df_combined = super().csv_to_df(file_pattern, sep, encoding, time_format, cols)
        df_combined.drop(columns=['id'], inplace=True)

        self.time, self.depth =  cols[1:3]
        self.chla, self.chla_corr = cols[-2:]

        df_combined = df_combined.sort_values(by=[self.time, self.depth]).reset_index(drop=True)
        time_threshold = pd.Timedelta(seconds=30)
        df_combined['measurement_id'] = (df_combined[self.time].diff() > time_threshold).cumsum()

        self.df = df_combined
        

        #Give same label to measures taken at the same time.
        self.groupby = 'measurement_id'
        #self.df['measurement_id'] = self.df.groupby(self.groupby).ngroup()
        
        

    def transo_df_time(self, df: pd.DataFrame, time_format: str, cols: list) -> pd.DataFrame:
    
        time, depth =  cols[1:3]
        chla, chla_corr = cols[-2:]

        df=df.astype({depth: float})

        df[time] = pd.to_datetime(df[time], format=time_format)
        
        df=df.astype({chla: float})
        df=df.astype({chla_corr: float})
        
        return df
    
    def clean_data(self, df, col: str = 'Chla (μg/l)',
                   filter_values=False, depth_limit=61.,
                    remove_nans: bool = True, max_nbr_nans: int=105,
                    remove_unique_values: bool = False, limit_unique: int=3,
                    remove_few_values: bool = True, limit_few: int=6,
                    remove_high_low: bool = False, lim_min: float=0., lim_max:float = 40.):
        
        self.cleaned_df = super().clean_data(df, col=col, my_groupby=self.time,
                    filter_values=filter_values, depth_limit=depth_limit,
                    remove_nans=remove_nans, max_nbr_nans=max_nbr_nans,
                    remove_unique_values=remove_unique_values , limit_unique=limit_unique,
                    remove_high_low=remove_high_low, lim_min=lim_min, lim_max=lim_max,
                    remove_few_values=remove_few_values, limit_few=limit_few)
        

    def filter_sunrise(self, df: pd.DataFrame, time_col: str) -> pd.DataFrame:
        my_df = super().filter_sunrise(df, time_col).copy()
        if 'measurement_id' in my_df.columns:
            my_df.drop(columns=['measurement_id'], inplace=True)
        my_df.sort_values(by=[self.time, self.depth])
        my_df.loc[:, 'measurement_id'] = my_df.groupby(time_col).ngroup()
        return my_df
    
class IdronautTimeSeries(ChlaTimeSeries):
    """
    Holds the measurements made by the idronaut station of LéXPLORE hosted on Datalakes https://www.datalakes-eawag.ch/datadetail/667
    This data class is meant to have the following columns:
    - `depth`: depth measurements.
    - `time`: time measurements
    - `Chl`: Chla measurements (are deemed unreliale)
    - `Chl2`: Chla measurements (are deemed reliable)
    - `mixed_layer_depth`:
    - `thermocline_depth`

   The mixed layer depth and thermocline depth values were not the one used for machine learning applications. They were instead computed 
   with the package RLakeAnalyzer from the temperature measurements at LéXPLORE. The way these quantities were computed on Datalakes seemed
   strange which is why they were computed again.

    Expected attributes
    -------------------
    - `self.df`: pd.DataFrame 
        The pandas DataFrame holding the above information
    - `self.depth`: str
        The name of the column in `self.df` containing depth measurements
    - `self.time`: str
        The name of the column in `self.df` containing time measurements
    - `self.chla2`: str
        The name of the column in `self.df` containing Chla measurements
    - `self.chla`: str
        The name of the column in `self.df` containing Chla2 measurements
     - `self.mld`: str
        The name of the column in `self.df` containing MLD measurements
    - `self.td`: str
        The name of the column in `self.df` containing thermocline depth measurements
    - `self.groupby`: str
        The name of the column with which the _groupby_ operations will be applied. Is usually the same as `self.time`.

    Methods
    --------------------
    - `csv_to_df`: reads data to a csv file, stores it in `self.df` and assigns names to the other attributes.
    - `clean_data`: removes profiles with many NaNs or few values.
    - All the methods in the superclass `ChlaTimeSeries`.
    """
    def csv_to_df(self, file_pattern='../../netcdf/lexplore_idronaut_thermocline_csv/L2_LexploreIdronaut_D*_20*_000000.csv', 
                  sep=',', encoding='ISO-8859-1', time_format='%Y-%m-%d %H:%M:%S', 
                  cols=['depth', 'time', 'Chl', 'Chl2', 'mixed_layer_depth', 'thermocline_depth']):
        
        df_combined = super().csv_to_df(file_pattern, sep, encoding, time_format, cols)

        self.depth, self.time =  cols[:2]
        self.chla2, self.chla, self.mld, self.td = cols[2:]

        df_combined = df_combined.sort_values(by=[self.time, self.depth]).reset_index(drop=True)
        self.df = df_combined
        self.groupby = self.time

    def transo_df_time(self, df: pd.DataFrame, time_format: str, cols: list) -> pd.DataFrame:
    
        depth, time =  cols[:2]
        chla, chla2, mld, td = cols[2:]

        df=df.astype({depth: float})

        df[time] = pd.to_datetime(df[time], format=time_format)
        
        df=df.astype({chla: float})
        df=df.astype({chla2: float})
        df=df.astype({mld: float})
        df=df.astype({td: float})
        
        return df
    
    def clean_data(self, df, col: str = 'Chla (μg/l)',
                   filter_values=False, depth_limit=61.,
                    remove_nans: bool = True, max_nbr_nans: int=105,
                    remove_unique_values: bool = False, limit_unique: int=3,
                    remove_few_values: bool = True, limit_few: int=6,
                    remove_high_low: bool = False, lim_min: float=0., lim_max:float = 40.):
        
        self.cleaned_df = super().clean_data(df, col=col, my_groupby=self.time,
                    filter_values=filter_values, depth_limit=depth_limit,
                    remove_nans=remove_nans, max_nbr_nans=max_nbr_nans,
                    remove_unique_values=remove_unique_values , limit_unique=limit_unique,
                    remove_high_low=remove_high_low, lim_min=lim_min, lim_max=lim_max,
                    remove_few_values=remove_few_values, limit_few=limit_few)
        

if __name__=='__main__':
    
    from interpolation import moving_median

    my_chl = ChlaAlhTimeSeries()
    file_path = '../../../netcdf/lexplore_thetis_alh_csv/*.csv'
    print('Loading csv files into a DataFrame...')
    my_chl.csv_to_df(file_path, time_format = '%Y-%m-%d %H:%M:%S')

    print('Basic profiles cleanup underway.')
    my_chl.clean_data(df=my_chl.df, col=my_chl.chla, filter_values=False, remove_nans=True, max_nbr_nans=40,
                       remove_few_values=True, limit_few=40)
    df_corr_NPQ = my_chl.correct_chlf(my_chl.cleaned_df)
    print('Chla profiles have been corrected for quenching.')

    df_corr_NPQ_MM = moving_median(df=df_corr_NPQ, groupby='time', new_col_name='MM_night', column='corrected_chla_keep_max',window_size= 9)
    print('Chla profiles have been interpolated.')

    my_chl.clean_data(df_corr_NPQ_MM, 'MM_night', 'time', remove_nans=True, max_nbr_nans=30, remove_few_values=True, limit_few=40)
    reliable_df = my_chl.flag_suspect_intensity(my_chl.cleaned_df, 'MM_night', depth_limit_for_max=25.)
    print('Reliable profiles have been identified.')
    print('Content of the DataFrame: \n', reliable_df.info())
