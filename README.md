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

The Machine learning part is still under construction and relevant functions are scattered in the `test/ML` folders. A unification is under way in the folder `src/ml_project`, but does not contain all the functionalities yet.

The data is not provided on this github. Please ask the current maintainer for it.
    
## Installation
Necessary libraries can be found in the `environment.yml` file and installed via conda.
