import pandas as pd
import numpy as np
import sys
import os

# Get the current working directory
current_dir = os.getcwd()

# Navigate to the parent directory of the current directory
parent_dir = os.path.dirname(current_dir)
upper_parent_dir = os.path.dirname(parent_dir)

# Add the parent directory to the Python path
sys.path.append(upper_parent_dir)

from data_classes.chla_time_series import ChlaAlhTimeSeries
from data_classes.weather_time_series import WeatherTimeSeries
from data_classes.TUV_time_series import LexploreTimeSeriesTUV
from data_classes.satellite import SatelliteTimeSeries
from data_classes.lake_characteristics import LakeCharacteristicsTimeSeries

def load_chla(load, save, date_limit, file='../saved_datasets/labeled_df.pkl'):
    my_chl = ChlaAlhTimeSeries()
    my_chl.cleaned_df=pd.read_pickle(file)
    titles = list(my_chl.cleaned_df.columns)
    my_chl.chla = titles[2]
    my_chl.depth = titles[0]
    my_chl.groupby = titles[1]

    my_chl.cleaned_df.drop(columns=['comment_col'], inplace=True)

    truncated_chla_df = None
    if not load:
        truncated_chla_df = my_chl.keep_max_chla_and_depth(my_chl.cleaned_df, "MM_night")
        truncated_chla_df.drop(columns=["G_N", "MM_night"], inplace = True)
        if save:
            truncated_chla_df.to_pickle('../saved_datasets/df_for_ML.pkl')
    else:
        
        truncated_chla_df = pd.read_pickle('../saved_datasets/df_for_ml2.pkl')

   # truncated_chla_df.drop(columns=['param_r_squared'], inplace=True)

    chla_prepared = truncated_chla_df.loc[truncated_chla_df['time']<date_limit].copy()
    chla_prepared['time'] = pd.to_datetime(chla_prepared['time'])
    chla_prepared = chla_prepared.set_index('time')
    # Convert to UTC for standardization
    chla_prepared.index = chla_prepared.index.tz_convert('UTC')

    return chla_prepared

def load_tuv(load, save, load_name='../saved_datasets/tuv_augmented_shear.pkl'):
    tuv = LexploreTimeSeriesTUV()
    tuv_augmented = None
    if not load:
        tuv.csv_to_df()

        #Remove all NaNs and measurements with less than 3 available values
        tuv.clean_data(tuv.df, tuv.temperature, tuv.time)
        tuv.clean_data(tuv.df, tuv.u, tuv.time)
        tuv.clean_data(tuv.df, tuv.v, tuv.time)
        # Keep only one row per measurement, its aggregated values and past statistics
        tuv_augmented = tuv.rolling_stats(tuv.cleaned_df)
        if save:
            tuv_augmented.to_pickle('../saved_datasets/tuv_augmented.pkl')
    else:
        tuv_augmented=pd.read_pickle(load_name)

    tuv_prepared = tuv_augmented.copy()
    tuv_prepared.index = tuv_prepared.index.tz_localize('UTC', ambiguous='NaT', nonexistent='NaT')
    tuv_prepared_cleaned = tuv_prepared[tuv_prepared.index.notna()]
    tuv_prepared_cleaned.index = tuv_prepared_cleaned.index.tz_convert('UTC')

    return tuv_prepared_cleaned

def load_satellite(load, save, load_name: str = '../saved_datasets/sat_augmented.pkl'):
    sat = SatelliteTimeSeries()
    sat_augmented = None
    if not load:
        sat.csv_to_df(file_pattern = '../../Data/satellite_images/lexplore_sat_chla_secchi_2016_2025.csv')
        sat_augmented = sat.rolling_stats(sat.df)
        if save:
            sat_augmented.to_pickle('../saved_datasets/sat_augmented.pkl')
    else:
        sat_augmented = pd.read_pickle(load_name)

    return sat_augmented

def load_weather(load, save, load_name='../saved_datasets/weather_wind_energy.pkl'):
    weather = WeatherTimeSeries()
    weather_augmented = None
    if not load:
        weather.csv_to_df(file_pattern='../../../netcdf/ogd-smn_puy_h_historical_2010-2019.csv')
        weather.clean_data(weather.df)
        weather_df_18_19 = weather.cleaned_df[weather.cleaned_df.index>'2018-09-18 00:00:00']

        weather.csv_to_df(file_pattern='../../../netcdf/ogd-smn_puy_h_historical_2020-2029.csv')
        weather.clean_data(weather.df)
        weather_df_20_24 = weather.cleaned_df

        weather.csv_to_df(file_pattern='../../../netcdf/ogd-smn_puy_h_recent.csv')
        weather.clean_data(weather.df)
        weather_df_25 = weather.cleaned_df

        weather_df = pd.concat([weather_df_18_19, weather_df_20_24, weather_df_25])

        weather_augmented = weather.rolling_stats_MeteoSuisse(weather_df)
        if save:
            weather_augmented.to_pickle('saved_datasets/weather_augmented.pkl')
    else:
        weather_augmented = pd.read_pickle(load_name)

    weather_prepared = weather_augmented.copy()
    weather_prepared.index = weather_augmented.index.tz_localize('Europe/Zurich', ambiguous='NaT', nonexistent='NaT')
    weather_augmented_cleaned = weather_prepared[weather_prepared.index.notna()]
    weather_augmented_cleaned.index = weather_augmented_cleaned.index.tz_convert('UTC')
    
    return weather_augmented_cleaned

def load_tcd(load, save):
    lake_char = LakeCharacteristicsTimeSeries()
    lake_char_augmented = None
    if not load:

        lake_char.csv_to_df(file_pattern = '../../../netcdf/lexplore_MLD_TcD_csv/interpolated_temp/combined_profile_summary.csv',
)
        
        lake_char_augmented = lake_char.aggregate_stats()
        
        if save:
            lake_char_augmented.to_pickle('../saved_datasets/lake_char_augmented.pkl')
    else:
        lake_char_augmented = pd.read_pickle('../saved_datasets/lake_char_augmented.pkl')

    lake_char_prepared = lake_char_augmented.copy()
    try:
        lake_char_prepared.index = lake_char_prepared.index.tz_localize('UTC', ambiguous='NaT', nonexistent='NaT')
    except TypeError:
        lake_char_prepared.index = lake_char_prepared.index.tz_convert('UTC')
    lake_char_prepared_cleaned = lake_char_prepared[lake_char_prepared.index.notna()]
    lake_char_prepared_cleaned.index = lake_char_prepared_cleaned.index.tz_convert('UTC')

    return lake_char_prepared_cleaned

def load_and_merge(reload_chla, save_chla, date_limit,
          reload_tuv, save_tuv, load_tuv_name,
          reload_sat, save_sat, load_name_sat,
          reload_weather, save_weather, load_weather_name,
          reload_tcd, save_tcd, chla_file = '../saved_datasets/labeled_df.pkl'):

    chla_prepared = load_chla(reload_chla, save_chla, date_limit, chla_file)
    tuv_prepared = load_tuv(reload_tuv, save_tuv, load_tuv_name)
    sat_prepared = load_satellite(reload_sat, save_sat, load_name_sat)
    weather_prepared = load_weather(reload_weather, save_weather, load_weather_name)
    lake_char_prepared = load_tcd(reload_tcd, save_tcd)

    merged_df = pd.merge_asof(
    left=chla_prepared.sort_index(),   # Left DF must be sorted
    right=tuv_prepared.sort_index(),  # Right DF must be sorted
    left_index=True,
    right_index=True,
    direction='backward',              # Find the closest match in the past
    tolerance=pd.Timedelta('3 hour')  # Optional: only match if within 3 hours
    )

    merged_df = pd.merge_asof(
        left=merged_df.sort_index(),
        right=weather_prepared.sort_index(),
        left_index=True,
        right_index=True,
        direction='backward',
        tolerance=pd.Timedelta('3 hour')
    )

    merged_df = pd.merge_asof(
        left=merged_df.sort_index(),
        right=lake_char_prepared.sort_index(),
        left_index=True,
        right_index=True,
        direction='backward',
        tolerance=pd.Timedelta('3 hour')
    )

    merged_df['merge_date'] = merged_df.index.date
    merged_df['merge_date'] = pd.to_datetime(merged_df['merge_date'])

    final_df = pd.merge(
    left=merged_df,
    right=sat_prepared,
    left_on='merge_date', # Merge using the date column from the left DF
    right_index=True,     # Merge using the index from the right DF
    how='left'            # Keep all rows from the left (chla) DF
    )

    final_df = create_cyclic_features(final_df, 'time')
    final_df.drop(columns=['merge_date'], inplace=True)

    return final_df

def create_cyclic_features(df, datetime_col_name):
        """
        Creates sine and cosine features for daily and yearly cycles from a datetime column.
        
        Args:
            df (pd.DataFrame): The DataFrame to add features to.
            datetime_col_name (str): The name of the datetime index or column.
            
        Returns:
            pd.DataFrame: The DataFrame with new cyclic features.
        """
        # Ensure the column is in datetime format
        if isinstance(df.index, pd.DatetimeIndex):
            dt_series = df.index
        else:
            dt_series = pd.to_datetime(df[datetime_col_name])

        # --- Daily Cycle ---
        #hour = dt_series.hour
        #df['hour_sin'] = np.sin(2. * np.pi * hour / 24.)
        #df['hour_cos'] = np.cos(2. * np.pi * hour / 24.)

        # --- Annual Cycle ---
        # Use 366 to handle leap years gracefully.
        # The cycle length is consistent.
        dayofyear = dt_series.dayofyear
        df['dayofyear_sin'] = np.sin(2. * np.pi * dayofyear / 366.)
        df['dayofyear_cos'] = np.cos(2. * np.pi * dayofyear / 366.)
        # Too correlated to other values

        return df