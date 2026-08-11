import pandas as pd
from src.data_classes.chla_time_series import ChlaTimeSeries

class Shl2TimeSeriesChla(ChlaTimeSeries):
    """
    Holds the chemical Chla measurements taken at SHL2. 

    Attributes
    ---------------
    - `self.df`: pd.DataFrame
        DataFrame containing the chla measurements taken at different times and depths.
    - `self.date`: str
        name of the column containing time measurements
    - `self.chla`: str
        name of the column containing chla measurements.
    - `self.groupby`: str
        name of the column on which _groupby_ operations should be apply, e.g `self.date`.
    - `self.min_depth`: str
        name of the column containing min_depths measurements. This attribute is removed if the method `clean_data()` is called.
    - `self.max_depth`: str
        name of the column containing max_depths measurements. This attribute is removed if the method `clean_data()` is called.
    - `self.depth`: str
        name of the column containing depths measurements. This attribute is created if the method `clean_data()` is called.

    Methods
    -----------------
    - `csv_to_df()`: Reads data from a csv file and stores it in `self.df`. Also creates the mentioned attributes.
    - `clean_data()`: Performs some cleaning operations on the chla measurements, removes the attributes `self.max_depth` and
    `self.min_depth` and creates the attribute `self.depth`.
    """
    def csv_to_df(self, file_pattern: str='../Data/load_shl2_prof_and_mod/load_shl2_prod_and_mod/leman_chlorophylle_*-*.csv',
                   time_format: str='%d/%m/%Y', sep = ';', encoding = 'ISO-8859-1',
                   cols = ['Project Name', 'Site Name', 'Platform Name', 'Date', 'Min Depth (m)', 'Max Depth (m)', 'Chla (μg/l)']):
        
        """
        Reads data from the specified csv file, and stores it in the attribute `self.df`. Creates the attributes `self.date`, `self.chla`,
        `self.min_depth`, `self.max_depth` and `self.groupby` mentioned in the class's documentation.
        """
        
        df_combined = super().csv_to_df(file_pattern, sep, encoding, time_format, cols)
        df_combined.drop(cols[:3], axis = 1, inplace=True)
        self.date, self.min_depth, self.max_depth, self.chla = cols[3:]
        self.df = df_combined
        self.groupby = 'Date'

    def transo_df_time(self, df, time_format: str, cols: list):
        date_col = cols[3]
        df[date_col] = pd.to_datetime(df[date_col], format=time_format)
        last_cols = cols[-3:]
        last_col = last_cols[-1]

        #Change the separation for the chla values.
        df[last_col]=df[last_col].str.replace(',', '.')

        #convert max depth, min depth and chla to floats
        convert_dict = {last_cols[0]: float, last_cols[1]: float, last_cols[2]: float}
        df = df.astype(convert_dict)

        return df
    
    def clean_data(self, df,
                    filter_values=False, depth_limit=30.,
                    remove_nans=True, max_nbr_nans=10,
                    remove_unique_values=True, limit_unique=3,
                    remove_high_low=False, lim_min=0., lim_max=50.,
                    remove_few_values=True, limit_few=4):
        
        """Creates a new attribute named cleaned_df. 
        Calls method from superclass and merges the two depth rows into one named 'Depth'. """

        cleaning_df = super().clean_data(df, self.chla, self.date, 
                           filter_values=filter_values, depth_limit=depth_limit,
                           remove_nans=remove_nans, max_nbr_nans=max_nbr_nans,
                           remove_unique_values=remove_unique_values, limit_unique=limit_unique,
                           remove_high_low=remove_high_low, lim_min=lim_min, lim_max=lim_max,
                           remove_few_values=remove_few_values, limit_few = limit_few)
        
        cols = self.df.columns

        #Drop max depth column because it is the same as min depth
        cleaning_df.drop(cols[-2], axis = 1, inplace=True)

        #Rename min depth column as 'Depth'
        cleaning_df.rename(columns={cols[-3] : 'Depth'}, inplace=True)
        self.depth = 'Depth'
        self.min_depth = None
        self.max_depth = None

        cleaning_df.sort_values(by=[self.date, self.depth])
        cleaning_df.loc[:, 'measurement_id'] = cleaning_df.groupby(self.date).ngroup()

        self.cleaned_df = cleaning_df
        self.cleaned_df.reset_index(drop=True, inplace=True)



class Shl2TimeSeriesProbe(ChlaTimeSeries):
    """
    Holds the Chla measurements measured by probes at SHL2. 

    Attributes
    ---------------
    - `self.df`: pd.DataFrame
        DataFrame containing the chla measurements taken at different times and depths.
    - `self.date`: str
        name of the column containing time measurements
    - `self.chla`: str
        name of the column containing chla measurements.
    - `self.tool`: str
        name of the column indicating which tool was used for the chla measurements.
    - `self.prob_comment`: str
        name of the column containing comments.
    - `self.hour`: str
        name of the column containing hour measurements.
    - `self.oxygen`: str
        name of the column containing oxygen measurements.
    - `self.winkler`: str
        name of the column containing winkler measurements.
    - `self.temperature`: str
        name of the column containing temperature measurements.
    - `self.oxygen_saturation`: str
        name of the column containing oxygen saturation measurements.
    - `self.groupby`: list
        name of the columns on which _groupby_ operations should be apply, e.g [`self.date`, self.tool].
    - `self.depth`: str
        name of the column containing depths measurements. This attribute is created if the method `clean_data()` is called.

    Methods
    -----------------
    - `csv_to_df()`: Reads data from a csv file and stores it in `self.df`. Also creates the mentioned attributes.
    - `clean_data()`: Performs some cleaning operations on the chla measurements, removes the attributes `self.max_depth` and
    `self.min_depth` and creates the attribute `self.depth`.
    - `remove_below_depth()`: removes all measurements taken deeper than specified depth
    - `plot_chla_measurements()`: calls the function from the superclass with adapted default arguments.
    
    """
    #This measurements are done every couple of days, for a depth from 0 to 300m. The time of the measurement on the same day are not the same,
    #Probably because the probe has to go down the column of water so it takes some time.
    #One could therefore probably remove the hour column? All measurements seem to have been taken between 9am-5pm.

    # There are also some profiles for which two probes were used, for example on the 20-10-2014, or index 402 after cleaning with the parameters
    #  probe.clean_data(filter_values=True, remove_nans=True, max_nbr_nans=100, remove_unique_values=True, limit_few=6, remove_few_values=False).
    #  One should find a way to filtrate such values.

    def csv_to_df(self, file_pattern: str='../Data/load_shl2_prof_and_mod/load_shl2_prod_and_mod/leman__Sonde_*-*.csv',
                   time_format: str='%d/%m/%Y', sep = ';', encoding = 'ISO-8859-1',
                   cols = ['Project Name', 'Site Name', 'Platform Name', 'Meas Tool', 'Probe Commentary',
                           'Date', 'Hour',
                            'Depth (m)', 'Chla (µg/l)',
                            'O (mg/l)', 'O saturation (%)', 'Winkler corrected O saturation (%)', 
                            'Temperature (°C)', 'Transparency (%)']):
        
        df_combined = super().csv_to_df(file_pattern, sep, encoding, time_format, cols)
        #Remove project name, site name, platform name, measurement tool 
        df_combined.drop(cols[:3], axis = 1, inplace=True)
        # After discusion with INRAE, we decided to remove the "transparency"
        df_combined.drop(cols[-1], axis = 1, inplace = True)

        self.tool, self.prob_comment, self.date, self.hour, self.depth, self.chla, self.oxygen, self.oxygen_saturation, self.winkler, self.temperature = cols[3:-1]
        self.groupby = [self.date, self.tool]
        self.df = df_combined.sort_values(by=[self.date, self.tool, self.depth])
        #Give same label to measures taken at the same time with the same probe.
        self.df['measurement_id'] = self.df.groupby(self.groupby).ngroup()
        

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
            date_col = cols[5]
            time_col = cols[6]
            df[date_col] = pd.to_datetime(df[date_col], format=time_format)
            df[time_col] = pd.to_datetime(df[time_col], format='%H:%M').dt.time
            
            return df
        
        except (IndexError, KeyError) as e:
            print(f"Error in column selection: {e}")
            return df
        
        except ValueError as e:
            print(f"Error in data conversion: {e}")
            return df

    
    def clean_data(self, df, col,
                   filter_values: bool=True, depth_limit: float=40.,
                    remove_nans: bool=True, max_nbr_nans: int=150,
                    remove_unique_values: bool=True, limit_unique: int=4,
                    remove_high_low: bool=False, lim_min: float=0., lim_max: float=40.,
                    remove_few_values: bool=True, limit_few: int=6):
        """
        Data cleaning as in the superclass, with one addition:
        Removes comment, and puts 0 if there was no comment to begin with, 1 otherwise.
        """
        
        #df = self.df.copy()
        new_df = super().clean_data(df, col=col, my_groupby=self.date,
                    filter_values=filter_values, depth_limit=depth_limit,
                    remove_nans=remove_nans, max_nbr_nans=max_nbr_nans,
                    remove_unique_values=remove_unique_values , limit_unique=limit_unique,
                    remove_high_low=remove_high_low, lim_min=lim_min, lim_max=lim_max,
                    remove_few_values=remove_few_values, limit_few=limit_few)
        
        prob_comment_col = self.prob_comment

        #Some measurements have several entries for the same depth. We keep the first value.
        # Run the code below the class to see which entries have duplicate entries. 
        #new_df = new_df.groupby([self.date, self.depth]).first().reset_index()

        
        #Put 1 if there is a probe commentary, 0 otherwise
        #new_df[prob_comment_col] = np.where(new_df[prob_comment_col].isna(), 0, 
        #            np.where(new_df[prob_comment_col].notna(), 1, new_df[prob_comment_col]))
        new_df[prob_comment_col] = new_df[prob_comment_col].fillna('.')


        sort_by_list = [self.date, self.tool, self.depth]
        self.cleaned_df = new_df.sort_values(by=sort_by_list)
        self.cleaned_df['measurement_id'] = self.cleaned_df.groupby(self.groupby).ngroup()
        self.cleaned_df.reset_index(drop=True, inplace=True)

    def remove_below_depth(self, df, max_depth=60.):
        return super().remove_below_depth(df, max_depth)
    
    def plot_chla_measurements(self, df, measurement_ids, cols_to_plot, date, depth_limit=75, vertical=True):
        super().plot_chla_measurements(df=df, measurement_ids=measurement_ids, cols_to_plot=cols_to_plot,
                                 date=date[0], depth_limit=depth_limit, comment_col=[], vertical=vertical)
        
    def plot_DCM_at_depth(self, df, col, depths, plot_range, additional_cols = [], vertical=True):
        return super().plot_DCM_at_depth(df=df, col=col, depths=depths, plot_range=plot_range,
                                         additional_cols=additional_cols, vertical=vertical)
    

# --------------------------------------------------------------------------------
"""Duplicate entries issue
The first entries are
	            Date	Unique Depth Count	Group Size
    349	2012-03-08	        670	            674
    350	2012-03-19	        762	             770
    352	2012-05-24          676	             685
    353	2012-06-18	        340	             344
    354	2012-06-27	        359         	363
    355	2012-07-09	        517	            526
    356	2012-07-25	        488	            502
    366	2013-01-28	        1710	        1722
 df = probe.cleaned_df
 unique_depth_counts = df.groupby(probe.date)[probe.depth].nunique().reset_index()
 group_sizes = df.groupby('Date').size().reset_index(name='Group Size')
# Merge the two DataFrames on the 'Date' column
 result = pd.merge(unique_depth_counts, group_sizes, on='Date')
 result.columns = ['Date', 'Unique Depth Count', 'Group Size']
 filtered_result = result[result['Unique Depth Count'] != result['Group Size']]
 """
