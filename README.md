# Objective
The goal of the project was to forecast the occurences and observability of Deep Chlorophyll Maxima in Lake Geneva using satellite images and environmental factors, to assess the reliability of Chlorophyll-a spectral measurements when toxic algae blooms developed below the observable surface.
A Machine Learning approach was taken to take advantage of the time series provided by the high frequency sampling done by the LéXPLORE scientific station since 2019 and the samples collected at the SHL2 station since 1976.
These measurements provided the ground truth to measure the performances of the Machine Learning models trained exclusively on external data (weather conditions and imaging satellites).

The main challenges were the scarcity of the data, non-uniform sampling and the underlying complexity of the phenomenon at play.
The project was done at the INRAE site at Thonon-les-Bains in 2025.

## Structure

The code is currently divised into classes as follows, found in the folder `src/data_classes`:

    └── TimeSeries  
        ├── ChlaTimeSeries
            ├── ChlaAlhTimeSeries
            ├── LexpTimeSeries
            ├── IdronautTimeSeries

            ├── Shl2TimeSeriesChla
            ├── Shl2TimeSeriesProbe

            └── LexpTimeSeriesCorrected (Only to test NPQ correction)
        ├── SatelliteTimeSeries 
        ├── WeatherTimeSeries 
        ├── LakeCharacteristicsTimeSeries
        └── TUVTimeSeries
            ├── Shl2TimeSeriesTUV
            └── LexploreTimeSeriesTUV

Unused classes are not mentioned here.
Each class overrides a function to deal with the specific data structure in the relevant csv file.
Examples can be found in the folder `tests/test_data_classes`, but some jupyter cells might be broken due to changed file paths and function names.

The folder `src/interpolation` contains interpolating functions such as `generalized_normal()`, `moving_average()` and `moving_median()`. 

## Machine Learning

The Machine learning part can be found in the folder `src/ml_project`, where the best models for each task are already selected.
More models can be found in `tests` in the Jupyter Notebooks.
Ensemble models such as Random Forest and Histogram Gradient Boosting were found to perform best in this scenario.

## Data

The data is not provided on this GitHub but was fetched from [Datalakes](https://www.datalakes-eawag.ch/data), [Alplakes](https://www.alplakes.eawag.ch/downloads) and [MétéoSuisse](https://www.meteosuisse.admin.ch/services-et-publications/service/open-data.html#ogd-q=&ogd-cat=&ogd-fmt=&ogd-kw=).
    
## Installation
Necessary libraries can be found in the `environment.yml` file and installed via conda.
