from whittaker_eilers import WhittakerSmoother
from scipy.optimize import curve_fit
from scipy.stats import gennorm
import pandas as pd
import numpy as np

def calculate_r_squared(y_true, y_pred):
    """Calculates the R-squared value for a fit."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:  # Avoid division by zero if the true data is a flat line
        return 1.0 if ss_res == 0 else 0.0
    return 1 - (ss_res / ss_tot)

def generalized_normal(df: pd.DataFrame, groupby,
                                   new_col_name: str, column: str,
                                   x_coords_name: str,
                                   R2_threshold=0.2) -> pd.DataFrame:
    """
    Fits a generalized normal curve a+bexp(|(x-mu)/sigma|^p) to data for each group and adds the fitted
    values as a new column to the DataFrame, along with the computed parameters a, b, p, mu sigma and R2.

    Args
    -----------
    - `df` (pd.DataFrame): The input DataFrame <br>
    - `new_col_name` (str): The name for the new column with fitted values. <br>
    - `column` (str): The name of the column containing the y-values to fit. <br>

    Returns
    ------------
    - pd.DataFrame: The DataFrame with the new column added.
    """
    if df.empty:
        print('The provided df in generalized_normal is empty.')
        return df
    
    df_copy = df.copy()
    groups = df_copy.groupby(groupby)

    param_names = ['a', 'b', 'p', 'mu', 'sigma']
    new_param_cols = [f'param_{p}' for p in param_names]
    all_new_cols = [new_col_name] + new_param_cols

    def peak_and_error_from_popt(popt, pcov, x_data, y_data, eps_rel=1e-6):
        info = {}
        a, b, p_shape, mu, sigma = popt

        # compute fitted peak value (model evaluated at x=mu)
        peak = a + b * gennorm.pdf(mu, beta=p_shape, loc=mu, scale=sigma)

        # if we have no pcov, bail out early
        if pcov is None:
            info['fallback'] = 'no_pcov'
            return peak, np.inf, info
        
        # --- scale pcov by reduced chi2 (safe when didn't provide measurement sigma) ---
        # residuals and reduced chi2:
        y_fit = a + b * gennorm.pdf(x_data, beta=p_shape, loc=mu, scale=sigma)
        residuals = y_data - y_fit
        dof = max(1, len(x_data) - len(popt))
        rss = np.nansum(residuals**2)
        chi2_red = rss / dof
        # Residual sum-of-squares
        # \chi^2_{squared} = (1/dof)\sum_i (y_i-y(x_i;\hat{p}))^2
        # where \hat{p} is the estimate of the parameters
        info['chi2_red'] = chi2_red
        # scale the covariance \hat{Cov}(\hat{p}) <- pcov x χ^2_{red}
        # Interpretation: this assumes the (unknown) observation noise variance σ^2_{obs}
        # can be estimated from the residuals; scaling pcov by χ^2_{red}
        # gives parameter variances in the same units as the data.
        pcov_scaled = pcov #* chi2_red 
        # Scipy already scales the error if absolute_sigma=False in curve_fit (default)
        info['pcov_scaled'] = pcov_scaled

        # basic pcov sanity check
        if not np.isfinite(pcov_scaled).all():
            info['fallback'] = 'pcov_not_finite'
            return peak, np.inf, info
        
        # Var(\hat{g})≈J\hat{Cov}(\hat{p})J^T (first order Taylor)
        # \hat{g} is the fitted values
        # compute numerical Jacobian J = d(peak)/dparams
        # param order: [a, b, p, mu, sigma]
        p_vec = np.array(popt, dtype=float)
        J = np.zeros_like(p_vec, dtype=float)
        # J_i ≈ (g(\hat{p}+he_i)-g(\hat{p}-hei))/(2h) (Central finite difference)

        for i in range(len(p_vec)):
            # relative perturbation (handles scales)
            h = eps_rel * max(1.0, abs(p_vec[i]))
            dp = np.zeros_like(p_vec)
            dp[i] = h

            # plus
            a_p, b_p, p_p, mu_p, sigma_p = (p_vec + dp)
            f_plus = a_p + b_p * gennorm.pdf(mu_p, beta=p_p, loc=mu_p, scale=sigma_p)

            # minus
            a_m, b_m, p_m, mu_m, sigma_m = (p_vec - dp)
            f_minus = a_m + b_m * gennorm.pdf(mu_m, beta=p_m, loc=mu_m, scale=sigma_m)

            J[i] = (f_plus - f_minus) / (2. * h)

        # propagate variance
        # \hat{Var}(\hat{g})≈J\hat{Cov}(\hat{p})J^T (first order Taylor)
        var_peak = float(J @ pcov_scaled @ J.T)

        # numerical issues: variance must be >= 0
        if var_peak < 0:
            # tiny negatives from rounding -> clip; large negative -> treat as invalid
            if var_peak > -1e-12:
                var_peak = 0.0
            else:
                info['fallback'] = 'pcov_negative_var'
                return peak, np.inf, info

        peak_err = np.sqrt(var_peak)

        # correlation matrix for diagnostics
        perr = np.sqrt(np.abs(np.diag(pcov_scaled)))
        with np.errstate(divide='ignore', invalid='ignore'):
            corr = pcov_scaled / np.outer(perr, perr)
        corr[np.isnan(corr)] = 0.0
        np.fill_diagonal(corr, 1.0)
        info['corr'] = corr
        info['perr'] = perr
        info['fallback'] = None

        return peak, peak_err, info

    def gennorm_model(x, a, b, p, mu, sigma):
            return a+b*gennorm.pdf(x, beta=p, loc=mu, scale=sigma)
    
    def _get_fit_params(x_data, y_data):
        """Helper to find optimal parameters (popt) for a given dataset."""
        if len(x_data) < len(param_names):
            return None, None
        try:
            mask25 = x_data < 25. #Assume that maximum is above 25m.
            if np.any(mask25):
                sub_indices = np.where(mask25)[0]
                

                # --- DEBUGGING WRAPPER AROUND THE FAILING LINE ---
                try:
                    local_idx_val = np.nanargmax(y_data[mask25])
                    local_idx = local_idx_val.item()
                    mu_guess_idx = sub_indices[local_idx]
                except TypeError:
                    print("\n--- DEBUG INFO: Caught TypeError ---")
                    print(f"Type of sub_indices: {type(sub_indices)}, Value: {sub_indices}")
                    print(f"Type of local_idx_val: {type(local_idx_val)}, Value: {local_idx_val}")
                    print(f"y_data[mask20]: {y_data[mask25]}")
                    print("-------------------------------------\n")
                    return None, None # Fail gracefully
                # --- END OF DEBUGGING WRAPPER ---
            else:
                mu_guess_idx = np.nanargmax(y_data)

            initial_guesses = [np.nanmin(y_data), #a: baseline
                        np.nanmax(y_data)-np.nanmin(y_data), #b: amplitude
                        2., #p: shape
                        x_data[mu_guess_idx], #mu: location of max value
                        np.std(y_data)] #sigma: width
            
            # Bounds should match the parameter order: [a, b, p, mu, sigma]
            bounds = ([-3., 1e-9,  1e-4, 0.,  1e-4], 
                      [15., np.inf, 30., 35., np.inf])
            
            popt, pcov = curve_fit(
            f=gennorm_model,
            xdata=x_data,
            ydata=y_data,
            p0=initial_guesses,
            bounds=bounds,
            method='trf'
            )
            return popt, pcov

        except (RuntimeError, ValueError):
            return None, None


    def fit_exp(group):
        if len(group) <= 5 or group[column].isna().all():
            return pd.DataFrame(np.nan, index=group.index, columns=all_new_cols+['param_r_squared'])

        x_vals = group[x_coords_name].values
        y_vals_original = group[column].values

        assert len(x_vals) == len(y_vals_original), \
        f"CRITICAL ERROR: X and Y data have different lengths! " \
        f"len(X)={len(x_vals)}, len(Y)={len(y_vals_original)}. " \
        f"This is likely due to dropping NaNs on Y but not realigning X."
        
        best_popt = None
        mask_for_best_popt = None

        for x_cutoff in [50., 45., 40., 35., 30., 25.]:

            use_fallback = True
            mask = x_vals < x_cutoff

            # Skip if not enough data points in the masked region
            if np.sum(mask) <= len(param_names):
                continue

            truncated_x = x_vals[mask]
            truncated_y_original = y_vals_original[mask]

            assert len(truncated_x) == len(truncated_y_original), \
                f"CRITICAL ERROR: X and Y data have different lengths! " \
                f"len(X)={len(x_vals)}, len(Y)={len(y_vals_original)}. " \
                f"This is likely due to dropping NaNs on Y but not realigning X."

            current_popt, pcov = _get_fit_params(truncated_x, truncated_y_original)

            if current_popt is None and use_fallback:
                try:
                    whittaker_smoother = WhittakerSmoother(lmbda=400., order = 3, data_length=len(truncated_x), x_input = truncated_x)
                except Exception as e:
                    msg = str(e).lower()
                    if 'monoton' in msg or 'needs to be monotonically' in msg:
                        # same behaviour as before: skip this profile
                        continue
                truncated_y_original = whittaker_smoother.smooth(truncated_y_original)
                
                current_popt, pcov = _get_fit_params( truncated_x, np.array(truncated_y_original) ) 
                use_fallback = False

            if current_popt is None and not use_fallback:
                continue #Fit failed, try with another window

            result = peak_and_error_from_popt(current_popt, pcov, truncated_x, truncated_y_original)
            peak, peak_err, info = result

            true_max = np.nanmax(y_vals_original)
            k = 3.0  # number of sigma for rejection

            if info.get('fallback') is None and np.isfinite(peak_err) and peak_err > 0:
                # principled statistical check
                if abs(peak - true_max) > k * peak_err:
                    # reject fit
                    rejected = True
                else:
                    rejected = False
            else:
                # fallback: pcov unreliable -> use relative/capped rule
                rel_tol = 0.20
                abs_cap = 1.5
                threshold = min(rel_tol * true_max, abs_cap)
                rejected = (abs(peak - true_max) > threshold)

            if rejected:
                #Fit is considered bad because it undershoots
                continue
            else:
                best_popt = current_popt
                mask_for_best_popt = mask

        if best_popt is not None:
            full_fitted_y = gennorm_model(x_vals, *best_popt)

            max_gennorm = gennorm_model(best_popt[3], *best_popt)

            r2 = calculate_r_squared(y_vals_original[mask_for_best_popt],
                                     full_fitted_y[mask_for_best_popt])

            # Build the final successful DataFrame
            results = {new_col_name: full_fitted_y, 'param_r_squared': r2, 'max1': max_gennorm}
            for i, name in enumerate(param_names):
                results[f'param_{name}'] = best_popt[i]
            return pd.DataFrame(results, index=group.index)
        else:
            # If everything fails (initial attempts and fallback), return NaNs
            return pd.DataFrame(np.nan, index=group.index, columns=all_new_cols + ['param_r_squared'])

    fitted_results_df = groups.apply(fit_exp, include_groups=False)
    
    # Handle cases where apply might return a Series of DataFrames
    if isinstance(fitted_results_df, pd.Series):
        fitted_results_df = pd.concat(fitted_results_df.values)
        
    realigned_results = fitted_results_df.reset_index(level=groupby, drop=True)
    df_with_fit = df_copy.join(realigned_results)
    
    return df_with_fit

    
def moving_average(df: pd.DataFrame, groupby: str, new_col_name: str,
                                column: str, window_size: int) -> pd.DataFrame:
    """Interpolates the values using a moving average of specified window size. 
    A new column is added to `df`, and the column whose values should be interpolated is kept.
    The window is centered, meaning for a given row `i` and an odd window size `w`,
    the mean is calculated over the range [i - w//2, i + w//2].

    Parameters
    --------------
    - `df`: The pandas DataFrame with the column to interpolate
    - `groupby`: the name of the column along which the values should be grouped (time stamps, unique ids, etc)
    - `new_col_name`: The name that the column with the interpolated values will be given
    - `column`: The column's name with the values to interpolate. 
    - `window_size`: size of the padding window
    """
    df_copy = df.copy()
    rolling_mean_values = df_copy.groupby(groupby)[column].rolling(window=window_size, min_periods=1, center=True, closed='both').mean().values
    df_copy[new_col_name] = rolling_mean_values
    return df_copy

def moving_median(df: pd.DataFrame, groupby: str, new_col_name: str,
                                column: str, window_size: int) -> pd.DataFrame:
    """Calculates a centered moving median for a column within specified groups.

    This function is useful for smoothing time-series data or other sequential
    data while respecting group boundaries (e.g., smoothing sensor data for
    different devices independently).

    The window is centered, meaning for a given row `i` and an odd window size `w`,
    the median is calculated over the range [i - w//2, i + w//2].

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame.
    groupby : str
        The name of the column to group the data by. The rolling window
        calculation will be performed independently for each group.
    new_col_name : str
        The name of the new column to be created, which will store the
        moving median values.
    column : str
        The name of the existing column on which to calculate the moving median.
    window_size : int
        The size of the rolling window. Should be an integer. An odd number
        is recommended for a symmetric centered window.

    Returns
    -------
    pd.DataFrame
        A new DataFrame (a copy of the input) with the added column containing
        the calculated moving median values.
    """
    df_copy = df.copy()
    rolling_median_values = df_copy.groupby(groupby)[column].rolling(
        window=window_size,
        min_periods=3,
        center=True
    ).median().values

    df_copy[new_col_name] = rolling_median_values

    return df_copy

def Whittakers_Eilers(df: pd.DataFrame, groupby: str, new_col_name: str, column: str,
                                    x_values_name: str, order: int=2, find_optimal: bool=True, lmbda=None):
    """
    Applies the Whittaker-Eilers smoother of specified order, as explained in [this article](https://towardsdatascience.com/the-perfect-way-to-smooth-your-noisy-data-4f3fe6b44440/) .
    Have a look at https://pypi.org/project/whittaker-eilers/ for some examples.

    Parameters
    ---------------------
    - `df` : pd.DataFrame
        The input DataFrame.
    - `groupby`: str 
        the name of the column along which the values should be grouped (time stamps, unique ids, etc)
    - `new_col_name`: str
         The name that the column with the interpolated values will be given
    - `column`: str
         The column's name with the values to interpolate. 
    - `x_values_name`: str
        The column's name with the x coordinates (for example depth).
    - `order`: int 
         order of the method. Defaults to `2`
    - `find_optimal`: bool
         specify whether the algorithm should look for the best lambda through cross-validation. Defaults to `True`
    - `lmbda`: int
        One should provide a value only if `find_optimal` is equal to `False`. This is a hyperparameter to scale the interpolation's smoothness.
    """

    if not find_optimal:
        assert lmbda is not None, 'Please provide a value for lmbda when find_optimal is equal to False'
    
    df_copy = df.copy()
    title = new_col_name + ", order = " + str(order) + ", lambda = " + str(lmbda)
        
    groups = df_copy.groupby(groupby)

    fitted_results_df = groups.apply(lambda group: _fit_w_e(group, column, x_values_name, order, find_optimal, lmbda, title),
                                    include_groups=False)

    realigned_results = fitted_results_df.reset_index(level=groupby, drop=True)
    
    df_with_fit = df_copy.join(realigned_results)

    return df_with_fit

def _fit_w_e(group, column, x_values_name, order, find_optimal, lmbda, title):
        if len(group)<order:
            return pd.Series(np.nan, index=group.index)
        
        y = group[column].values
        x = group[x_values_name].values

        whittaker_smoother = WhittakerSmoother(lmbda=lmbda, order = order, data_length=len(y), x_input = x)
        
        if find_optimal:
            vals = whittaker_smoother.smooth_optimal(y).get_optimal().get_smoothed()
        else:
            vals = whittaker_smoother.smooth(y)

        return pd.Series(vals, index=group.index, name=title)
        