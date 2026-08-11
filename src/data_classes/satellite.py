import pandas as pd
from data_classes.time_series_class import TimeSeries
import re

class SatelliteTimeSeries(TimeSeries):
    """
    Holds satellite observations of Chla, Secchi depth and eventually turbidity, with unique measurements per day.

    Attributes
    --------------
    - `self.df`: pd.DataFrame
        DataFrame containing time stamps, chla, secchi and optionally turbidity measurements.
    - `self.date`: str
        The name of the column with time stamps.
    - `self.chla`: str
        The name of the column with chla measurements.
    - `self.secchi`: str
        The name of the column with secchi measurements.
    - `self.fnu`: str
        The name of the column with turbidity measurements.
    - `self.window_turbid`: str
        The name of the column with the window size used for turbidity measurements.
    - `self.sat_name_turbid`: str
        The name of the column with the name of the satellite that measured the lake's turbidity.

    Methods
    ----------------
    - `csv_to_df()`: reads a csv file and converts it to a pd.DataFrame with the relevant attributes
    - `rolling_stats()`: augments measurements by computing aggregations over past days such as means, etc.
    """
    def csv_to_df(self,
                 file_pattern = '../Data/satellite_images/lexplore_sat_chla_secchi_2016_2025.csv',
                   sep=',', encoding='ISO-8859-1', time_format = '%d/%m/%Y',
                     cols = ['Date' ,'Chla (µg/L)' , 'Secchi (m)' ]):
        """
        Reads a csv file with a date column, a chla column and a secchi column and creates the attributes `self.df`, `self.chla`, `self.secchi`.
        If the provided columns have a length of 6, the functions assumes that turbidity measurements were alos passed and creates the attributes 
        `self.fnu`, `self.window_turbid`, `self.sat_name_turbid`.
        """
        
        df_combined = super().csv_to_df(file_pattern=file_pattern, sep=sep, encoding=encoding,
                                time_format=time_format, cols=cols)
    
        self.date, self.chla, self.secchi = cols[:3]
        self.groupby = self.date
        if len(cols)==6:
            self.fnu, self.window_turbid, self.sat_name_turbid=cols[3:]

        self.df = df_combined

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
            date_col = cols[0]
            df[date_col] = pd.to_datetime(df[date_col], format=time_format)

            convert_dict = {cols[1]: float, cols[2]: float}
            df = df.astype(convert_dict)
            
            return df
        
        except (IndexError, KeyError) as e:
            print(f"Error in column selection: {e}")
            return df
        
        except ValueError as e:
            print(f"Error in data conversion: {e}")
            return df
        
    def rolling_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes aggregations on Chla, Secchi and turbidity columns if the latter is present and puts those aggregations in a new DataFrame.
        The added columns are mean values over the past 4 and 20 days, and skew values over the past 4 and 20 days for turbidity and the past 4 days
        for Chla.
        
        """
        turbid = df.shape[1]==6
        chla_col, secchi_col = "sat_Chla", "Secchi"
        time_col = self.date

        features_df = df.copy()
        features_df.rename(columns={self.secchi: secchi_col}, inplace=True)
        features_df.rename(columns = {self.chla: chla_col}, inplace=True)
        features_df.sort_values(by=time_col)
        features_df[time_col] = pd.to_datetime(features_df[time_col])
        features_df = features_df.set_index(time_col).sort_index()
        # Input missing days to compute aggregations on those anyway
        features_df = features_df.reindex(pd.date_range(features_df.index.min(), features_df.index.max(), freq='D'))

        time_windows = ['4D', '10D', '20D']
        # funcs = ["mean", "skew"]
        measurement_cols = [secchi_col, chla_col] if not turbid else [secchi_col, chla_col, self.fnu]
        rolling_interval = 'left'

        add_features = []

        for col in measurement_cols:

            for window in time_windows:
                    minp = int(re.findall(r'\d+', window)[0]) //2 

                    rolling_mean = (
                        features_df[col]
                        .rolling(window=window, closed=rolling_interval, min_periods=minp-1)
                        .mean()
                        .rename(f"{col}_{window}_mean")
                    )
                    add_features.append(rolling_mean)

                    pass
            pass

        new_features = pd.concat([features_df] + add_features, axis=1)
        new_features['Chla_Trend_Ratio_4_10'] = new_features[chla_col+'_4D_mean'] / new_features[chla_col+'_10D_mean']
        new_features.drop(columns=[chla_col, secchi_col], 
                                     inplace=True)
        new_features.drop(columns=[col for col in new_features.columns if '10D' in col], inplace=True)
        new_features.dropna(axis='index', how='all', inplace=True)
        
        return new_features



        