import pandas as pd
from src.data_classes.time_series_class import TimeSeries

class Shl2TimeSeriesNutrients(TimeSeries):
    def csv_to_df(self, file_pattern: str='../Data/load_shl2_prof_and_mod/load_shl2_prod_and_mod/leman__Nutriments_*-*.csv',
                   time_format: str='%d/%m/%Y', sep = ';', encoding = 'ISO-8859-1',
                   cols = ['Project Name', 'Site Name', 'Platform Name', 'Date', 'Sample Tool', 'Meas Tool',
                            'Min Depth (m)', 'Max Depth (m)', 'Measured Depth (m)',
                            'Total N (mg/l)', 'N Nitrate (mg/l)', 'NO3 (mg/l)', 
                            'Ammonium N (mg/l)', 'NH4 (mg(/l)', 'N Nitrite (mg/l)', 'NO2 (mg/l)',
                            'Reactive Silica (mg/l)', 'Total Phosphorus (mg/l)',
                            'Phorphorus Orthophosphates (mg/l)', 'PO4 (mg/l)']):
        
        df_combined = super().csv_to_df(file_pattern, sep, encoding, time_format, cols)
        #Remove project name, site name and platform name
        df_combined.drop(cols[:3], axis = 1, inplace=True)
        #Remove tools
        df_combined.drop(cols[4:6], axis = 1, inplace = True)
        self.date = cols[3]
        self.groupby = self.date
        self.min_depth, self.max_depth, self.measured_depth, self.total_N, self.N_nitrate, self.NO3 = cols [6:12]
        self.ammonium_N, self.NH4, self.N_nitrite, self.NO2, self.reactive_silica, self.total_phosphorus = cols[12:-2]
        self.phorphorus_ortho, self.PO4 = cols[-2:] 

        self.df = df_combined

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
            date_col = cols[3]
            df[date_col] = pd.to_datetime(df[date_col], format=time_format)
            
            # Columns to convert (using column indices)
            comma_cols_indices = [11, 13, 15, -1]
            
            # Convert comma-separated columns to float
            for idx in comma_cols_indices:
                col = cols[idx]
                # Replace comma with dot and convert to float
                df[col] = df[col].str.replace(',', '.', regex=False).astype(float)
            
            return df
        
        except (IndexError, KeyError) as e:
            print(f"Error in column selection: {e}")
            return df
        
        except ValueError as e:
            print(f"Error in data conversion: {e}")
            return df

    
    def clean_data(self):
        cols = self.df.columns

        cleaning_df = self.df.copy()

        #Remove max depth as it is the same as min depth
        cleaning_df.drop(cols[7], axis = 1, inplace = True)

        self.cleaned_df = cleaning_df        