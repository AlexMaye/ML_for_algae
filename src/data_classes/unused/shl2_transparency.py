import pandas as pd
from src.data_classes.time_series_class import TimeSeries

class Shl2TimeSeriesTransparency(TimeSeries):
    def csv_to_df(self, file_pattern: str='../Data/load_shl2_prof_and_mod/load_shl2_prod_and_mod/leman_transparence_*-*.csv',
                   time_format: str='%H:%M', sep = ';', encoding = 'ISO-8859-1',
                   cols = ['Project Name', 'Site Name', 'Platform Name', 'Date', 'Time',  'Inra disk (m)', 'Secchi disk (m)']):
        
        self.date, self.time, self.inra, self.secchi = cols[3:]
        df_combined = super().csv_to_df(file_pattern, sep, encoding, time_format, cols)
        df_combined.drop(cols[:3], axis=1, inplace=True)
        df_combined[cols[3]] = pd.to_datetime(df_combined[cols[3]], format='%d/%m/%Y')
        #Sort with respect to Date and Time
        self.df = df_combined.sort_values(by=cols[3:5])

        self.groupby = self.date
        

    def transo_df_time(self, df, time_format, cols: list):

        time = self.time
        df[time] = pd.to_datetime(df[time], format=time_format)
        
        convert_dict = {self.inra: float, self.secchi: float}

        df = df.astype(convert_dict)
        
        return df
    
    def clean_data():
        pass
        