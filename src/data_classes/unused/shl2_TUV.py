import pandas as pd
import numpy as np
from src.data_classes.TUV_time_series import TUVTimeSeries

class Shl2TimeSeriesTUV(TUVTimeSeries):
    """
    At initialization, creates an empty class. One should use the method `csv_to_df` to have a 
    pandas df. 
    This class is intended to be used for the values of the platform SHL2 containing the depth, temperature, and U,V speed measurements.
    """

    def csv_to_df(self, file_pattern: str='../../Data/load_shl2_prof_and_mod/load_shl2_prod_and_mod/shl2_mod_pr_imp_*.csv',
                   time_format: str='%d/%m/%Y %H:%M:%S', sep = ';', encoding = 'ISO-8859-1',
                   cols = ['Time', 'Depth (m)', 'Temperature (°C)', 'u (m/s)', 'v (m/s)']):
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
        self.df = df_combined.sort_values(by=cols[:2])
        #Give same label to measures taken at the same time.
        self.df['measurement_id'] = self.df.groupby(cols[0]).ngroup()
        self.time, self.depth, self.temperature, self.u, self.v = cols
        self.groupby = self.time
        self.df['speed'] = np.sqrt(self.df[self.u]**2+self.df[self.v]**2)


    def transo_df_time(self, df: pd.DataFrame, time_format, cols: list) -> pd.DataFrame:

        date_col = cols[0]
        df[date_col] = pd.to_datetime(df[date_col], format=time_format)

        last_cols = cols[1:]

        convert_dict = {last_cols[0]: float, last_cols[1]: float,
                        last_cols[2]: float, last_cols[3]: float}
        df = df.astype(convert_dict)
        
        return df

    def clean_data(self, df, col, my_groupby = 'Time',
                    filter_values = False, depth_limit = 90.,
                    remove_nans=True, max_nbr_nans=40., 
                    remove_unique_values=True, limit_unique=2, 
                    remove_high_low=False, lim_min=-2., lim_max=2., 
                    remove_few_values=True, limit_few=7):
        
        """This dataset seems to be super clean, and there is nothing to do. 
        If you still wish to do something, this method calls the `clean_data` method from the
        superclass."""
        
        self.cleaned_df = super().clean_data(df, col, my_groupby, 
                                            filter_values, depth_limit, 
                                            remove_nans, max_nbr_nans, 
                                            remove_unique_values, limit_unique, 
                                            remove_high_low, lim_min, lim_max, 
                                            remove_few_values, limit_few)
        
    