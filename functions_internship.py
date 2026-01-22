# -*- coding: utf-8 -*-
"""
Created on Fri Sep 26 14:33:45 2025

@author: KienzJ01

This script  contains functions. 


Preprocessing: 
- sanitize file names 
- Pivot to wide 

Exploration: 
- Cumulative missings 
- Histograms 
- Boxplots 
- Correlations 

Modelling: 
- PCA impute 
- Validation 

- PCA visualization 
- Ladings 
- Scoreplot 
- Biplots 

- Train test split 
- validate PLS 

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import os 
import missingno as msno #for vis of missings

from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold , cross_val_score, cross_val_predict, LeaveOneOut
from sklearn.linear_model import LinearRegression


# from sys import stdout
# from scipy.signal import savgol_filter

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

import seaborn as sns
import re

import shap




import offermanspcapls as tim

#%% Sanitize filename 
           
def sanitize_filename(  s):
    # Replace all characters except letters, digits, underscore, and dash
    return re.sub(r'[^\w\-]', '_', s)

#%% Pivot   
def pivot_to_wide2(df):
    df = df.copy() 
    df = (
        df.pivot_table(
            index=["Project", "Stage", "Batch"],
            columns=["Analyte", "Time"],
            values="Relative"))
    
    # Sort columns: first by Analyte, then by numeric time
    df = df.sort_index(axis=1, level=[0, 1], sort_remaining=True)
    
    # Flatten column names
    df.columns = [
        f"{str(analyte)}_{int(time) if pd.notna(time) else 'NA'}"
        for analyte, time in df.columns]
    
    # Reset index to get rows back as columns 
    #df = df.reset_index()
    
    print(df.head())
    return df

#%% Cumulative missings 
import inspect

def plot_cumulative_missing(df,  output_folder, cutoff=0.8, axis='columns'):
    """
    Plots the normalized cumulative missing fraction for columns or rows.
    
    Parameters:
    - df: pandas DataFrame
    - cutoff: float (e.g., 0.8 for 80%)
    - axis: 'columns' or 'rows' to indicate the direction of analysis
    """
    # Try to infer the DataFrame name
    try:
        callers_local_vars = inspect.currentframe().f_back.f_locals.items()
        df_name = [name for name, val in callers_local_vars if val is df][0]
    except:
        df_name = "DataFrame"

    # Set axis-specific labels
    if axis == 'columns':
        label = 'Columns'
        missing_fraction = df.isnull().mean()  # per column
    elif axis == 'rows':
        label = 'Rows'
        missing_fraction = df.isnull().mean(axis=1)  # per row
    else:
        raise ValueError("Axis must be 'columns' or 'rows'.")

    # Sort and compute cumulative sum
    missing_fraction_sorted = missing_fraction.sort_values(ascending=False)
    cumulative_fraction = missing_fraction_sorted.cumsum()
    cumulative_fraction_normalized = cumulative_fraction / cumulative_fraction.max()

    # Find cutoff index
    cutoff_index = (cumulative_fraction_normalized < cutoff).sum()

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(cumulative_fraction_normalized)), cumulative_fraction_normalized, marker='o', label="Cumulative Missing Fraction")
    plt.axhline(cutoff, color='r', linestyle='--', label=f'{int(cutoff*100)}% cutoff')
    plt.axvline(cutoff_index, color='g', linestyle='--', label=f'{cutoff_index} {label.lower()}')

    # Formatting
    plt.title(f"Cumulative Missing Fraction by {label} {df_name}")
    plt.xlabel(f"Number of {label} (sorted by missingness)")
    plt.ylabel("Cumulative Missing Fraction (Normalized)")
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
   # plt.show()
    
    # save fig 
    filename = os.path.join(output_folder, f"{df_name}_cumulativemissing_{axis}.png")
    print(filename)
    plt.savefig(filename, dpi=300)
    plt.close()

#%% Histograms 
def save_histograms(df, output_folder="output_histograms"):
    """
    Save histograms for each numeric column in the dataframe as PNG files.

    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with numeric columns.
    output_folder : str, optional
        Folder path to save histogram images. Default: "output_histograms"
    """

    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Loop through numeric columns
    for col in df.select_dtypes(include="number").columns:
        plt.figure(figsize=(10, 8))
        #df[col].hist(bins=30)  
        sns.histplot(df[col], bins=30, kde=True, color='blue')
        plt.title(col)
        plt.xlabel("Relative concentration")
        plt.ylabel("Frequency")

        # Save the histogram as PNG
        safe_name = sanitize_filename(col)
        filepath = os.path.join(output_folder, f"{safe_name}.png")
        
        #filepath = os.path.join(output_folder, f"{col}.png")
        plt.savefig(filepath)
        plt.close()  # Close the figure to save memory

    print(f"Histograms saved in: {output_folder}")
#%% Boxplot in one graph 

def save_combined_boxplot(df, output_folder="output_boxplots", filename="all_boxplots.png"):
    """
    Save a single figure with boxplots for all numeric columns in the dataframe.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame with numeric columns.
    output_folder : str, optional
        Folder path to save the plot. Default: "output_boxplots"
    filename : str, optional
        Name of the saved PNG file. Default: "all_boxplots.png"
    """
    os.makedirs(output_folder, exist_ok=True)

    numeric_df = df.select_dtypes(include="number")

    plt.figure(figsize=(20, 8))  # Wider figure for many columns
    numeric_df.boxplot(rot=45)   # Rot=90 for readable labels
    plt.xticks(rotation=45, ha="right")   # rotate 45° and right-align
    plt.ylabel("Values")
    plt.tight_layout()

    filepath = os.path.join(output_folder, filename)
    plt.savefig(filepath, bbox_inches="tight")
    plt.close()

    print(f"Combined boxplot saved as: {filepath}")
    
#%% Correlation 
def plot_cor(df, path):
    co_mtx = df.corr()
    plt.figure(figsize=(25, 20))
    sns.set(font_scale=1.3)
    sns.heatmap(co_mtx, 
                #annot = True, annot_kws={'size': 10},
                cmap="PiYG")
    plt.yticks(rotation=0, fontsize=16)  # rotation + smaller font
    plt.xticks(rotation=45, fontsize=16, ha = 'right')   # x-axis: no rotation, small font
    plt.savefig(path, dpi = 600)
    plt.tight_layout()
    plt.show()


#%% Boxplots 
def save_boxplots(df, output_folder="output_boxplots"):
    """
    Save histograms for each numeric column in the dataframe as PNG files.

    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with numeric columns.
    output_folder : str, optional
        Folder path to save boxplots images. Default: "output_boxplots"
    """

    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Loop through numeric columns
    for col in df.select_dtypes(include="number").columns:
        plt.figure(figsize=(10, 8))
        #df[col].hist(bins=30)  
        plt.boxplot(df[col])
        plt.title(col)
        plt.ylabel("values")

        # Save the histogram as PNG
        safe_name = sanitize_filename(col)
        filepath = os.path.join(output_folder, f"{safe_name}.png")
        
        #filepath = os.path.join(output_folder, f"{col}.png")
        plt.savefig(filepath)
        plt.close()  # Close the figure to save memory

    print(f"Histograms saved in: {output_folder}")
    



#%% Mean validation 


def mean_validation(df_clean, fraction_missing, n_iter=30, random_state=18):
    """
    Randomly mask a fraction of entries per column, impute by column means,
    and compute average RMSE and R² across iterations.
    Reproducible across runs when using the same random_state.
    """
    df = df_clean.copy()
    rmse_vals = []
    r2_vals = []

    rng = np.random.default_rng(random_state)

    for i in range(n_iter):
        mask = np.zeros(df.shape, dtype=bool)

        # per-column masking
        for j in range(df.shape[1]):
            n_rows = df.shape[0]
            n_to_mask = int(np.floor(fraction_missing * n_rows))
            chosen_rows = rng.choice(n_rows, size=n_to_mask, replace=False)
            mask[chosen_rows, j] = True

        df_missing = df.mask(mask)
        df_imputed = df_missing.fillna(df_missing.mean())

        true_vals = df.values[mask]
        imputed_vals = df_imputed.values[mask]

        rmse_vals.append(root_mean_squared_error(true_vals, imputed_vals))
        r2_vals.append(r2_score(true_vals, imputed_vals))

    avg_rmse = np.mean(rmse_vals)
    avg_r2 = np.mean(r2_vals)

    print("Average RMSE:", round(avg_rmse, 3))
    print("Average R²:", round(avg_r2, 3))

    # Return the averages and last iteration’s data for plotting
    return {
        "RMSE": avg_rmse,
        "R2": avg_r2,
        "true": true_vals,
        "pred": imputed_vals
    }


#%% PCA imputer 
def pca_impute(
    df: pd.DataFrame,
    variance_threshold: float = 0.8,
    max_iter: int = 100,
    tol: float = 0.010,          # relative change tolerance (e.g., 0.10 = 10%)
    eps: float = 1e-8,          # safety for division by zero
    random_state: int | None = 0,
    verbose: bool = False,      # print iteration info
    return_history: bool = False,
    plot_r2: bool = False,      # plot R² progress over iterations
):
    """
    Iterative PCA-based imputation (EM-style).

    - Standardizes each variable (z-score).
    - Uses PCA to reconstruct missing values iteratively.
    - Stops when relative change < tol or max_iter reached.
    - Tracks R² over iterations for diagnostics.

    Parameters
    ----------
    df : pd.DataFrame
        Input data with NaNs.
    variance_threshold : float
        Keep enough PCs to explain at least this proportion of variance.
    max_iter : int
        Maximum iterations.
    tol : float
        Convergence tolerance (relative change, e.g., 0.10 = 10%).
    eps : float
        Small constant to avoid division by zero in relative change.
    random_state : int | None
        Reproducibility.
    verbose : bool
        Print per-iteration info.
    return_history : bool
        Return histories (relative change, R² observed, R² imputed).
    plot_r2 : bool or str
        If True, show R² curves. If str, save to file.

    Returns
    -------
    imputed_df : pd.DataFrame
        Imputed dataset.
    histories (optional): tuple of lists
        - relative_changes
        - r2_observed
        - r2_imputed
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    # --- prepare data
    X = df.to_numpy(dtype=float, copy=True)
    n_samples, n_features = X.shape
    missing_mask = np.isnan(X)
    observed_mask = ~missing_mask

    if missing_mask.sum() == 0:
        return (df.copy(), [], [], []) if return_history else df.copy()

    # --- initialize missing with column means
    col_means = np.nanmean(X, axis=0)
    all_nan_cols = np.isnan(col_means)
    if np.any(all_nan_cols):
        warnings.warn(
            f"{np.sum(all_nan_cols)} column(s) are all-NaN; initializing with zeros."
        )
        col_means[all_nan_cols] = 0.0

    X_filled = X.copy()
    rows_miss, cols_miss = np.where(missing_mask)
    X_filled[rows_miss, cols_miss] = col_means[cols_miss]

    # --- helper: z-score
    def _zscore(M):
        means = M.mean(axis=0)
        stds = M.std(axis=0, ddof=0)
        stds[stds == 0] = 1.0
        Z = (M - means) / stds
        return Z, means, stds

    # --- histories
    relative_changes = []
    r2_observed_hist = []
    r2_imputed_hist = []

    prev_vals = X_filled[missing_mask].copy()
    final_pca = None

    # --- PCA loop
    for it in range(1, max_iter + 1):
        # standardize
        Z, means, stds = _zscore(X_filled)

        # fit PCA
        pca = PCA(n_components=variance_threshold, svd_solver="full", random_state=random_state)
        pca.fit(Z)
        final_pca = pca

        # reconstruct
        scores = pca.transform(Z)
        Z_recon = pca.inverse_transform(scores)
        X_recon = Z_recon * stds + means

        # update only missing
        X_new = X_filled.copy()
        X_new[missing_mask] = X_recon[missing_mask]

        # --- convergence: relative change
        curr_vals = X_new[missing_mask]
        rel_change = np.abs(curr_vals - prev_vals) / (np.abs(prev_vals) + eps)
        max_rel_change = np.max(rel_change)
        relative_changes.append(float(max_rel_change))
        prev_vals = curr_vals

        # --- R² metrics
        r2_obs = r2_score(X[observed_mask], X_recon[observed_mask]) # Between true observed values and PCA predicted values at the same entry 
        r2_imp = r2_score(curr_vals, X_recon[missing_mask])
        r2_observed_hist.append(r2_obs)
        r2_imputed_hist.append(r2_imp)

        if verbose:
            print(f"Iter {it:3d}: max_rel_change={max_rel_change:.6f}, "
                  f"PCs={pca.components_.shape[0]}, R2_obs={r2_obs:.3f}, R2_imp={r2_imp:.3f}")

        # check stopping
        if max_rel_change < tol:
            if verbose:
                print(f"Converged at iter {it} (max_rel_change={max_rel_change:.6f} < tol={tol})")
            break

        X_filled = X_new

    imputed_df = pd.DataFrame(X_filled, index=df.index, columns=df.columns)

    # --- R² plot
    if plot_r2:
        plt.figure(figsize=(12, 5))
        plt.plot(r2_observed_hist)
        #plt.plot(r2_imputed_hist, marker='s', label="R² imputed values")
        plt.xlabel("Iteration")
        plt.ylabel("R²")
        plt.legend()
        plt.grid(False)

        if isinstance(plot_r2, str):
            plt.savefig(plot_r2, dpi=300, bbox_inches="tight")
            plt.close()
            if verbose: print(f"R² plot saved to {plot_r2}")
        else:
            plt.show()

    if return_history:
        return imputed_df, relative_changes, r2_observed_hist, r2_imputed_hist
    else:
        return imputed_df


#%% Validation PCA imputation

def validate_imputer(df, imputer_func, mask_fraction=0.1, random_state=0):
    """
    Validate imputer by masking a fraction of observed values and comparing imputations.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input with NaNs allowed.
    imputer_func : function
        Function that takes df and returns imputed df.
    mask_fraction : float
        Fraction of non-missing entries to mask for validation.
    random_state : int
        For reproducibility.
        
    Returns
    -------
    metrics : dict
        RMSE, MAE, R², and arrays of true vs predicted values.
    """
    rng = np.random.default_rng(random_state)
    df = df.copy()
    
    # Find observed entries
    observed = np.where(~df.isna().to_numpy())
    n_obs = len(observed[0])
    n_mask = int(mask_fraction * n_obs)
    
    # Choose random subset to mask
    idx = rng.choice(n_obs, size=n_mask, replace=False)
    rows, cols = observed[0][idx], observed[1][idx]
    
    # Save true values
    true_vals = df.to_numpy()[rows, cols]
    
    # Mask them
    df_masked = df.copy()
    df_masked.values[rows, cols] = np.nan
    
    # Impute
    imputed_df = imputer_func(df_masked)
    pred_vals = imputed_df.to_numpy()[rows, cols]
    
    # Metrics
    rmse = mean_squared_error(true_vals, pred_vals, squared=False)
    mae = mean_absolute_error(true_vals, pred_vals)
    r2 = r2_score(true_vals, pred_vals)
    
    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "true": true_vals,
        "pred": pred_vals
    }

#%% TRue vs predicted of pca impute 

def plot_imputer_validation(results, title="Imputation Validation", savepath=None):
    """
    Plot true vs predicted (imputed) values with metrics and regression line.
    
    Parameters
    ----------
    results : dict
        Output dictionary from validate_imputer(), containing
        keys 'true', 'pred', 'R2', and 'RMSE'.
    title : str, optional
        Title of the plot. Default is 'Imputation Validation'.
    savepath : str, optional
        File path to save the plot (e.g., 'normal/pca_imp_validation.png').
        If None, the plot is not saved.
    """
    true = np.asarray(results["true"])
    pred = np.asarray(results["pred"])
    r2 = results["R2"]
    rmse = results["RMSE"]

    # Fit regression line
    model = LinearRegression().fit(true.reshape(-1, 1), pred)
    pred_line = model.predict(true.reshape(-1, 1))

    # Scatter + lines
    plt.figure(figsize=(6, 6))
    plt.scatter(true, pred, alpha=0.8, color="darkgreen")
    lims = [min(true), max(true)]
    plt.plot(lims, lims, "k--")
    plt.plot(true, pred_line, color="k", lw=1)

    # Formatting
    plt.xlabel("True values")
    plt.ylabel("Imputed values")
    plt.title(title)
    plt.legend(title=f"R² = {r2:.3f}\nRMSE = {rmse:.3f}", loc="upper left")
    plt.axis("equal")  # equal scaling for 1:1 visual accuracy
    plt.tight_layout()
    plt.grid(False)

    if savepath:
        plt.savefig(savepath, dpi=600)
    plt.show()




#%% PCA vis scree, cumsum
import os
import numpy as np
import matplotlib.pyplot as plt

def pca_vis(pca_version, df_version, output_folder, n_toplot=20):
    """
    Make line, bar, and cumulative explained-variance plots for a fitted sklearn PCA.
    Handles off-by-one issues and cases with fewer components than n_toplot.
    """
    os.makedirs(output_folder, exist_ok=True)

    var_exp = np.asarray(pca_version.explained_variance_ratio_)
    k = int(min(n_toplot, len(var_exp)))  # number of components to show

    # --- scree (line) ---
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, k + 1), var_exp[:k], marker='o')
    plt.xticks(np.arange(1, k + 1))
    plt.xlim(0.5, k + 0.5)
    plt.title(f"Scree Plot {df_version}")
    plt.xlabel("Principal Component")
    plt.ylabel("Variance Explained")
    plt.grid(False)
    filepath = os.path.join(output_folder, "var.png")
    plt.tight_layout()
    plt.savefig(filepath, dpi=600)
    plt.show()

    # --- bar plot of variance explained ---
    plt.figure(figsize=(10, 6))
    plt.bar(range(1, k + 1), var_exp[:k], alpha=0.7, color="steelblue", edgecolor="black")
    plt.xticks(np.arange(1, k + 1))
    plt.xlim(0.5, k + 0.5)
    plt.title(f"Scree Plot {df_version}")
    plt.xlabel("Principal Component")
    plt.ylabel("Variance Explained")
    plt.grid(False)
    filepath = os.path.join(output_folder, "var_barplot.png")
    plt.tight_layout()
    plt.savefig(filepath, dpi=600)
    plt.show()

    # --- cumulative variance plot ---
    plt.figure(figsize=(10, 6))
    cum_var = var_exp.cumsum()[:k]
    plt.plot(range(1, k + 1), cum_var, marker='o')
    plt.xticks(np.arange(1, k + 1, step=2 if k >= 6 else 1))
    plt.xlim(0.5, k + 0.5)
    plt.axhline(0.8, color="red", linestyle="--", label="80%")
    plt.title(f"Cumulative Explained Variance {df_version}")
    plt.xlabel("Principal Component")
    plt.ylabel("Cumulative Variance Explained")
    plt.legend(loc="lower right")
    plt.grid(False)
    filepath = os.path.join(output_folder, "cumsum.png")
    plt.tight_layout()
    plt.savefig(filepath, dpi=600)
    plt.show()


#%% #%% Loading plot 
def pca_loadings(pca_version, df_version, output_folder):
    # Get loadings
    loadings = pca_version.components_.T * np.sqrt(pca_version.explained_variance_)
    
    short_labels = [c[:-3] for c in df_version.columns] #this cuts the label name for better readbility 
    
    plt.figure(figsize=(14,14))
    #plt.scatter(loadings[:,0], loadings[:,1]) add scatter point
    
    for i, var in enumerate (short_labels): #(df_version.columns):
        plt.arrow(0, 0, loadings[i,0] *0.85, loadings[i,1] *0.85, #0, 0, loadings[i,0]*0.8, loadings[i,1]*0.8, #to make arrows shorter 
                  color="b", alpha=0.7, #thickness arrow
                  head_width=0.01, length_includes_head=True)
        #label text 
        plt.text(loadings[i,0]*0.9, loadings[i,1]*0.9, var, color="k",
                 fontsize = 9, ha ="center", va = "bottom")
        #values for ha center, right, left 
    
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA Loadings Plot")
    plt.axhline(0, color="gray", linestyle="--") #reference line
    plt.axvline(0, color="gray", linestyle="--")
    plt.grid(False)
    filepath = os.path.join(output_folder, "loadingplot.png")
    plt.savefig(filepath)
    plt.show()
    

#%% PCA loadings varying PCS

import os
import numpy as np
import matplotlib.pyplot as plt

def pca_loadings2(pca_version, df_version, output_folder, pc_x=1, pc_y=2, scale_arrows=0.85):
    """
    Create and save a PCA loadings plot for specified PC axes.

    Parameters
    ----------
    pca_version : sklearn.decomposition.PCA object
        Fitted PCA object.
    df_version : pandas.DataFrame
        Original dataframe used for PCA (for column labels).
    output_folder : str
        Path to folder where plot will be saved.
    pc_x : int
        Principal component for x-axis (1-based index).
    pc_y : int
        Principal component for y-axis (1-based index).
    scale_arrows : float
        Factor to shorten arrows for readability (default=0.85).
    """
    
    # Compute loadings
    loadings = pca_version.components_.T * np.sqrt(pca_version.explained_variance_)
    

    
    # Convert PCs to 0-based indices
    i, j = pc_x - 1, pc_y - 1
    
    # Check bounds
    if i >= loadings.shape[1] or j >= loadings.shape[1]:
        raise ValueError(f"PCA only has {loadings.shape[1]} components, "
                         f"cannot plot PC{pc_x} vs PC{pc_y}")
    
    plt.figure(figsize=(14, 14))
    
    for k, var in enumerate(df_version.columns):
        plt.arrow(0, 0,
                  loadings[k, i] * scale_arrows,
                  loadings[k, j] * scale_arrows,
                  color="k", alpha=0.7,
                  head_width=0.01, length_includes_head=True)
        plt.text(loadings[k, i] * (scale_arrows + 0.05),
                 loadings[k, j] * (scale_arrows + 0.05),
                 var, color="k", fontsize=9, ha="center", va="bottom")
    
    # Axis labels with explained variance
    evr = pca_version.explained_variance_ratio_
    plt.xlabel(f"PC{pc_x} ({evr[i]*100:.1f}%)")
    plt.ylabel(f"PC{pc_y} ({evr[j]*100:.1f}%)")
    plt.title(f"PCA Loadings Plot (PC{pc_x} vs PC{pc_y})")
    plt.axhline(0, color="gray", linestyle="--")
    plt.axvline(0, color="gray", linestyle="--")
    plt.grid(False)
    
    # Save
    os.makedirs(output_folder, exist_ok=True)
    filepath = os.path.join(output_folder, f"loadingplot_PC{pc_x}_vs_PC{pc_y}.png")
    plt.savefig(filepath, dpi=600, bbox_inches="tight")
    plt.show()
    
    print(f"Saved: {filepath}")

 
#%% score plot coloured project and Stage, varying pcs Dataset B

def pca_scores_plot_with_groups(X_pca, pca, df, output_folder, pcx=1, pcy=2, figsize=(9,8)):
    """
    PCA scores plot for arbitrary PCs with different colors for batches
    and different marker shapes for stages.

    Parameters
    ----------
    X_pca : array-like, shape (n_samples, n_components)
        PCA scores (output of pca.fit_transform()).
    pca : fitted sklearn PCA object
        PCA object used to compute the scores.
    index : pandas.Index
        Index with info encoded (e.g. "batch_stage").
    pcx, pcy : int
        Principal components to plot (1-based indices).
    figsize : tuple, optional
        Figure size. Default: (7,6).
    """
    # --- split index into batch and stage ---
   

    # --- build plotting DataFrame ---
    df_plot = pd.DataFrame({
        f"PC{pcx}": X_pca[:, pcx-1],
        f"PC{pcy}": X_pca[:, pcy-1],
        "Project": df.index.get_level_values("Project"),
        "Stage": df.index.get_level_values("Stage"),
    })

    # --- scatterplot ---
    plt.figure(figsize=figsize)
    sns.scatterplot(
        data=df_plot,
        x=f"PC{pcx}", y=f"PC{pcy}",
        style="Stage",   # marker shape by stage
        hue="Project",     # color by batch
        s=80, alpha=0.8
    )

    # --- axis labels with explained variance ---
    plt.xlabel(f"PC{pcx} ({pca.explained_variance_ratio_[pcx-1]*100:.1f}%)")
    plt.ylabel(f"PC{pcy} ({pca.explained_variance_ratio_[pcy-1]*100:.1f}%)")
    plt.title(f"PCA Scores(PC{pcx} vs PC{pcy})")

    plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)

    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    filepath = os.path.join(output_folder, f"scoreplot_PCA{pcx}_PCA{pcy}.png")
    plt.savefig(filepath, dpi = 600)
    plt.show()
    


#%% Biplot varying PC 

def pca_biplot(df,output_folder, pcx=1, pcy=2, scale_loadings=1.5):
    """
    PCA biplot for arbitrary PCs (scores + loadings).
    
    Parameters
    ----------
    df : pandas.DataFrame
        Data (rows = samples, cols = variables).
    pcx, pcy : int
        Which principal components to plot (1-based index).
    scale_loadings : float
        Factor to scale loading arrows.
    """

    # --- scale + PCA ---
    X_scaled = StandardScaler().fit_transform(df)
    pca = PCA()
    scores = pca.fit_transform(X_scaled)
    loadings = pca.components_.T

    # --- scores plot ---
    plt.figure(figsize=(15,13))
    sns.scatterplot(x=scores[:,pcx-1], y=scores[:,pcy-1], alpha=0.7)

    # --- loadings arrows ---
    for i, (x, y) in enumerate(loadings[:, [pcx-1, pcy-1]]):
        plt.arrow(0, 0, x*scale_loadings, y*scale_loadings,
                  color="black", alpha=0.7, head_width=0.05, length_includes_head=True)
        plt.text(x*scale_loadings*1.1, y*scale_loadings*1.1,
                 df.columns[i], fontsize=10, ha="center", va="center_baseline")

    # --- axis labels ---
    plt.xlabel(f"PC{pcx} ({pca.explained_variance_ratio_[pcx-1]*100:.1f}%)")
    plt.ylabel(f"PC{pcy} ({pca.explained_variance_ratio_[pcy-1]*100:.1f}%)")
    plt.title(f"PCA Biplot (PC{pcx} vs PC{pcy})")

    plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)

    plt.tight_layout()
    filepath = os.path.join(output_folder, f"biplot_PCA{pcx}_PCA{pcy}.png")
    plt.savefig(filepath, dpi= 600)
    plt.show()


#%% biplot not varing but coloured 

def pca_biplot_batches_stages(df, output_folder, n_components=2, scale_loadings=0.8):
    """
    PCA biplot with scores (colored by batch, shaped by stage)
    and loadings (arrows for variables).

    Parameters
    ----------
    df : pandas.DataFrame
        Data with MultiIndex or index in form 'batch_stage'.
    n_components : int
        Number of components to compute (default=2).
    scale_loadings : float
        Scaling factor for loading arrows.
    """

    # extract batches and stages from index 
    projects = df.index.get_level_values("Project")
    stages = df.index.get_level_values("Stage")
    

    # scale data & PCA
    X_scaled = StandardScaler().fit_transform(df)
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(X_scaled)
    loadings = pca.components_.T

    # put scores in DataFrame for plotting
    scores_df = pd.DataFrame({
        "PC1": scores[:,0],
        "PC2": scores[:,1],
        "Project": projects,
        "Stage": stages
    })

    plt.figure(figsize=(9,8))
    sns.scatterplot(
        data=scores_df,
        x="PC1", y="PC2",
        hue="Project", style="Stage",
        s=80, alpha=0.8
    )

    #add loading arrows 
    for i, (x, y) in enumerate(loadings[:, :2]):
        plt.arrow(0, 0, x*scale_loadings, y*scale_loadings,
                  color="black", alpha=0.7, head_width=0.05, length_includes_head=True)
        plt.text(x*scale_loadings*1.15, y*scale_loadings*1,
                 df.columns[i], color="black", fontsize=7, ha="center", va="bottom")

    # labels and formatting 
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.title("PCA Biplot")
    plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    filepath = os.path.join(output_folder, f"biplot.png")
    plt.savefig(filepath)
    plt.show()
    
#%% biplot varing and coloured

def pca_biplot_batches_stages2(df, output_folder, n_components=5, pcx=1, pcy=2, scale_loadings=0.8):
    """
    PCA biplot with scores (colored by batch, shaped by stage)
    and loadings (arrows for variables), allowing choice of PCs to plot.

    Parameters
    ----------
    df : pandas.DataFrame
        Data with MultiIndex or index containing 'Project' and 'Stage'.
    output_folder : str
        Folder to save the resulting plot.
    n_components : int
        Number of components to compute (default=5).
    pcx : int
        Principal component to plot on the x-axis (1-indexed).
    pcy : int
        Principal component to plot on the y-axis (1-indexed).
    scale_loadings : float
        Scaling factor for loading arrows.
    """

    # Extract batches and stages from MultiIndex
    projects = df.index.get_level_values("Project")
    stages = df.index.get_level_values("Stage")

    # Scale data & run PCA
    X_scaled = StandardScaler().fit_transform(df)
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(X_scaled)
    loadings = pca.components_.T

    # Adjust for 0-indexing
    x_idx, y_idx = pcx - 1, pcy - 1

    # Put scores in DataFrame for plotting
    scores_df = pd.DataFrame({
        f"PC{pcx}": scores[:, x_idx],
        f"PC{pcy}": scores[:, y_idx],
        "Project": projects,
        "Stage": stages
    })

    plt.figure(figsize=(9, 8))
    sns.scatterplot(
        data=scores_df,
        x=f"PC{pcx}", y=f"PC{pcy}",
        hue="Project", style="Stage",
        s=80, alpha=0.8
    )

    # Add loading arrows
    for i, (x, y) in enumerate(loadings[:, [x_idx, y_idx]]):
        plt.arrow(0, 0, x*scale_loadings, y*scale_loadings,
                  color="black", alpha=0.7, head_width=0.05, length_includes_head=True)
        plt.text(x*scale_loadings*1.15, y*scale_loadings*1.0,
                 df.columns[i], color="black", fontsize=7, ha="center", va="bottom")

    # Axis labels and formatting
    plt.xlabel(f"PC{pcx} ({pca.explained_variance_ratio_[x_idx]*100:.1f}%)")
    plt.ylabel(f"PC{pcy} ({pca.explained_variance_ratio_[y_idx]*100:.1f}%)")
    plt.title(f"PCA Biplot: PC{pcx} vs PC{pcy}")
    plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()

    # Save and show plot
    filename = f"biplot_PC{pcx}_vs_PC{pcy}.png"
    filepath = os.path.join(output_folder, filename)
    plt.savefig(filepath, dpi=600)
    plt.show()

    print(f"Saved: {filepath}")

    
#%% Train test split, sampling every 5th obs of y  Version 1 and 2 
# Code from Tim 

# The data has to be manually split into a training and testing set. For this
# we will order the data on the response variable, and then sample 20% of the
# data as testing set
def tt_split(data, clmn):
    data = data.sort_values(clmn).reset_index(drop=True)
    test = np.tile(np.eye(5), [int(np.ceil(data.shape[0]/5)), 1])[0:data.shape[0], 0].astype(bool)
    Xtrain = data.loc[~test, (data.columns!=clmn)]
    Ytrain = data.loc[~test, clmn]
    Xtest = data.loc[test, (data.columns!=clmn)]
    Ytest = data.loc[test, clmn]
    return Xtrain, Ytrain, Xtest, Ytest # y is a series (n,)                                                                                        




def tt_split2(df: pd.DataFrame, clmn: str):
    """
    Sort df by column `clmn`, then take every 5th row as test set.
    Returns X_train, X_test, y_train, y_test as pandas objects.
    """
    # --- sort by target column
    df_sorted = df.sort_values(by=clmn) #.reset_index(drop=True)
    
    # --- split into X and y
    X = df_sorted.drop(columns=[clmn])
    y = df_sorted[[clmn]]  # stays a pandas Series
    
    # --- define indices
    test_idx = np.arange(0, len(df_sorted), 5)
    train_idx = np.setdiff1d(np.arange(len(df_sorted)), test_idx)
    
    # --- split into train/test
    X_train, X_test = X.iloc[train_idx, :], X.iloc[test_idx, :]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    
    return X_train, X_test, y_train, y_test



def tt_split2_multiindex(df: pd.DataFrame, clmn: str):
    """
    Sort df by column `clmn`, take every 5th row as test set.
    Works with a MultiIndex: automatically extracts 'Project' and 'Stage'
    from the index to create label strings like 'Project (SStage)'.
    
    Returns:
        X_train, X_test, y_train, y_test, labels_train, labels_test
    """
    # Sort by target column, keep original index
    df_sorted = df.sort_values(by=clmn)

    # Split into predictors (X) and target (y)
    X = df_sorted.drop(columns=[clmn])
    y = df_sorted[[clmn]]

    # Define test/train indices
    test_idx = np.arange(0, len(df_sorted), 5)
    train_idx = np.setdiff1d(np.arange(len(df_sorted)), test_idx)

    # --- Create labels from MultiIndex ---
    # assumes index levels named ['Project', 'Stage', ...]
    index_df = pd.DataFrame(df_sorted.index.to_list(), columns=df_sorted.index.names)
    labels = index_df.iloc[:, 0].astype(str) + " (S" + index_df.iloc[:, 1].astype(str) + ")"
    labels.index = df_sorted.index  # align indices

    # Split labels
    labels_train = labels.iloc[train_idx]
    labels_test = labels.iloc[test_idx]

    # --- Split data ---
    X_train, X_test = X.iloc[train_idx, :], X.iloc[test_idx, :]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    return X_train, X_test, y_train, y_test, labels_train, labels_test



#%% PLS  Functions 
#Code from: https://www.kaggle.com/code/phamvanvung/partial-least-squares-regression-in-python

# optimize 
def optimise_pls_cv(X, y, n_comp):
    # Define PLS object
    pls = PLSRegression(n_components = n_comp)

    # Cross-validation
    y_cv = cross_val_predict(pls, X, y, cv=5)

    # Calculate scores
    r2 = r2_score(y, y_cv)
    mse = mean_squared_error(y, y_cv)
    rpd = y.std()/np.sqrt(mse)
    
    return (y_cv, r2, mse, rpd)



# Plot the different metrics with marks at either minimum or maximum 
def plot_metrics(vals, ylabel, objective, outputfolder, vit):
    plt.figure(figsize=(10, 8))
    xticks_1  = np.arange(1, 21)
    with plt.style.context('ggplot'):
        plt.plot(xticks_1, np.array(vals), '-v', color='blue', mfc='blue')
        print(xticks_1)
        if objective=='min':
            idx = np.argmin(vals)
        else:
            idx = np.argmax(vals)
        
        plt.plot(xticks_1[idx], np.array(vals)[idx], 'P', ms=10, mfc='red')

        plt.xlabel('Number of PLS components')
        plt.xticks(xticks_1) #plt.xticks = xticks_1
        plt.ylabel(ylabel)
        print(ylabel)
        plt.title('PLS')
        filename = os.path.join(outputfolder, f"{vit}_PLS_{ylabel}",)
        print(filename)
        plt.savefig(filename, dpi=600)

    plt.show() 

# following code not from mentioned source 

def optimise_pls_loo(X, y, n_comp):
    pls = PLSRegression(n_components=n_comp)

    # Leave-One-Out Cross Validation
    loo = LeaveOneOut()
    y_cv = cross_val_predict(pls, X, y, cv=loo)

    # Calculate metrics
    r2 = r2_score(y, y_cv)
    mse = mean_squared_error(y, y_cv)
    rpd = y.std() / np.sqrt(mse)
    
    return y_cv, r2, mse, rpd



def pls_train_test(df, y_col, n_comp=2, step=5,  save_path=None):
    """
    Train/test evaluation of a PLS model.
    Sorts data by target ascending, selects every `step`-th observation as test set.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with predictors + target.
    y_col : str
        Column name of the dependent variable.
    n_comp : int
        Number of PLS components.
    step : int, default=5
        Interval for selecting test samples (every step-th observation).
    random_state : int, optional
        For reproducibility (applies a shuffle before sorting if set).
    save_path : str, optional
        If provided, saves the plot to this path.

    Returns
    -------
    dict
        Dictionary with R², RMSE, y_test, y_pred, model, scaler.
    """
    
    # Sort whole DataFrame
    df_sorted = df.sort_values(by=y_col).reset_index(drop=True)
    
    # Take every 5th row for test
    test_df = df_sorted.iloc[::step, :]
    train_df = df_sorted.drop(test_df.index)
    
    # Split into X, y
    X_train, y_train = train_df.drop(columns=[y_col]), train_df[y_col].to_numpy()
    X_test, y_test = test_df.drop(columns=[y_col]), test_df[y_col].to_numpy()
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Fit PLS
    pls = PLSRegression(n_components=n_comp)
    pls.fit(X_train_scaled, y_train)

    # Predictions
    y_pred = pls.predict(X_test_scaled).ravel()

    # Metrics
    r2_test = r2_score(y_test, y_pred)
    rmse_test = mean_squared_error(y_test, y_pred, squared=False)

    print(f"Test R²: {r2_test:.4f}")
    print(f"Test RMSE: {rmse_test:.4f}")

    #  Plot Actual vs Predicted 
    plt.figure(figsize=(6, 6))
    with plt.style.context('ggplot'):
        plt.scatter(y_test, y_pred, color='red', label='Predicted vs Actual')
        plt.plot(y_test, y_test, '-g', label='actual')

        # regression line (pred ~ actual)
        z = np.polyfit(y_test, y_pred, 1)
        plt.plot(y_test, np.polyval(z, y_test),
                 color='blue',
                 label=f'Predicted(R²={r2_test:.3f}, RMSE={rmse_test:.3f})')

        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.legend()
        plt.title(f"PLS (n_comp={n_comp})")

        if save_path:
            plt.savefig(save_path, dpi=600, bbox_inches="tight")

        plt.show()

    return {
        "R2_test": r2_test,
        "RMSE_test": rmse_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "model": pls,
        "scaler": scaler
    }

def pls_evaluate(X_train, y_train, X_test, y_test, n_components, output_folder, nutr):
    """
    Fit PLS regression with n_components, evaluate on test set,
    return metrics and plot true vs predicted.

    Returns dict with rounded R2, MSE, RPD.
    """

    # --- fit model ---
    pls = PLSRegression(n_components=n_components)
    pls.fit(X_train, y_train)

    # --- predict ---
    y_pred = pls.predict(X_test).ravel()

    # --- metrics ---
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    rpd = np.std(y_test, ddof=1) / rmse

    # Round values
    r2_r, mse_r, rpd_r, rmse_r = round(r2, 2), round(mse, 2), round(rpd, 2), round(rmse, 2)

    # --- plot ---
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.7, edgecolor="k")
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
             "r--", lw=2, label="Ideal fit")
    plt.xlabel("True values")
    plt.ylabel("Predicted values")

    # Legend with metrics
    plt.legend([f"R²={r2_r}, RMSE={rmse_r}"])
    plt.tight_layout()
    filepath = os.path.join(output_folder, f"{nutr}_truevspred_indtest")
    plt.savefig(filepath, dpi=600)
    plt.show()

    return {"R2": r2_r, "MSE": mse_r, "RPD": rpd_r}




#%% Plot regression coefficient 
def plot_regressionvector(model, ys=None, varnames=None, title=None,
                          bar=False, grid=False, figsize=(6.4, 4.8),
                          rotation=45, sort=False,
                          filename=None):
    """
    Plots the regression vector(s) for a PLS-model for given response variable(s).

    Parameters
    ----------
    model : pls
        The PLS model to plot the regression vector for.
    ys : list[int], optional
        Indices of response variables to plot. Defaults to all.
    varnames : list[str], optional
        Variable names for X. Defaults to numeric order.
    title : str, optional
        Plot title.
    bar : bool, optional
        Plot bars instead of a line.
    grid : bool, optional
        Whether to show a grid.
    figsize : tuple, optional
        Figure size.
    rotation : int, optional
        Rotation angle for x-axis labels (default = 45°).
    sort : bool or str, optional
        If True or 'descending', sort variables by absolute coefficient (largest first).
        If 'ascending', sort smallest to largest. Default = False.
    filename : str, optional
        If provided, save the figure to this filename.
    filetype : str, optional
        File format (default 'png').
    fileresolution : int, optional
        Resolution (DPI) for saved figure.
    """

    plt.figure(figsize=figsize)

    if ys is None:
        ys = range(model.Y.shape[1])

    if varnames is None:
        varnames = np.arange(1, model.B.shape[0]).astype(str)

    if title is None:
        title = 'Regression Vector'

    n_plots = len(ys)

    for i, y_idx in enumerate(ys):
        plt.subplot(n_plots, 1, i + 1)
        plt.grid(grid)

        # --- Extract coefficients and variable names
        x = np.arange(1, model.B.shape[0])
        y = model.B[1:, y_idx].copy()
        names = np.array(varnames)

        # --- Optional sorting
        if sort:
            if isinstance(sort, str) and sort.lower() == "ascending":
                order = np.argsort(np.abs(y))
            else:  # default descending
                order = np.argsort(-np.abs(y))
            y = y[order]
            names = names[order]

        # --- Plot bars or lines
        if bar:
            plt.bar(np.arange(1, len(y) + 1), y, color=f"C{i}")
        else:
            plt.plot(np.arange(1, len(y) + 1), y, color=f"C{i}")

        plt.ylabel(f"B (Y{y_idx + 1})" if n_plots > 1 else "B")

        if i == 0:
            plt.title(title)
        if i == n_plots - 1:
            plt.xlabel("X-variable")

        # --- Label the x-axis
        plt.xticks(ticks=np.arange(1, len(y) + 1), labels=names,
                   rotation=rotation, ha="right" if rotation > 0 else "center")

    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi= 600)

    plt.show()
  
#%% Score or loading or biplot plot coloured, using pls model from offermanspcapls 
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import numpy as np

def pls_plot_batches_stages(model, df, output_folder, target = "",
                            pcx=1, pcy=2, mode="biplot"):
    """
    Flexible PLS plot (score, loading, or biplot) with Project/Stage styling.
    Automatically scales loadings and keeps fixed-size arrowheads.

    Parameters
    ----------
    model : pls
        Fitted PLS model (instance of your pls class).
    df : pandas.DataFrame
        Original X data (must have MultiIndex or index with 'Project' and 'Stage').
    output_folder : str
        Folder to save the resulting plot.
    target: str
        Name of outcome variable to save file to 
    pcx : int
        Latent variable to plot on the x-axis (1-indexed).
    pcy : int
        Latent variable to plot on the y-axis (1-indexed).
    mode : str
        "scores" for score plot only,
        "loadings" for loadings only,
        "biplot" (default) for both together.
    """

    # --- Extract model info ---
    scores = model.T
    loadings = model.P
    x_idx, y_idx = pcx - 1, pcy - 1

    # --- Extract metadata from MultiIndex ---
    if isinstance(df.index, pd.MultiIndex):
        projects = df.index.get_level_values("Project")
        stages = df.index.get_level_values("Stage")
    else:
        raise ValueError("DataFrame index must contain 'Project' and 'Stage' levels.")

    # --- Prepare scores DataFrame ---
    scores_df = pd.DataFrame({
        f"LV{pcx}": scores[:, x_idx],
        f"LV{pcy}": scores[:, y_idx],
        "Project": projects,
        "Stage": stages
    })

    # --- Create figure ---
    plt.figure(figsize=(9, 8))
    ax = plt.gca()

    # --- SCORE plot ---
    if mode in ["scores", "biplot"]:
        sns.scatterplot(
            data=scores_df,
            x=f"LV{pcx}", y=f"LV{pcy}",
            hue="Project", style="Stage",
            s=80, alpha=0.85, ax=ax
        )

    # --- LOADING plot or BIPLOT ---
    if mode in ["loadings", "biplot"]:
        # Auto-scale loadings relative to score spread
        score_range = np.max(np.abs(scores[:, [x_idx, y_idx]]))
        loading_range = np.max(np.abs(loadings[:, [x_idx, y_idx]]))
        scale_loadings = 0.7 * (score_range / loading_range)

        # Fixed arrowhead size
        arrow_head_size = 0.02 * score_range

        # Plot arrows
        for i, (lx, ly) in enumerate(loadings[:, [x_idx, y_idx]]):
            ax.arrow(0, 0,
                     lx * scale_loadings, ly * scale_loadings,
                     color="black", alpha=0.6,
                     head_width=arrow_head_size,
                     head_length=arrow_head_size * 1,
                     length_includes_head=True)
            # Offset labels slightly further out
            label_x = lx * scale_loadings * 1.12
            label_y = ly * scale_loadings * 1.08
            plt.text(label_x, label_y, df.columns[i],
                     color="black", fontsize=7,
                     ha="center", va="bottom")

    # --- Axis labels with explained variance ---
    if hasattr(model, "V") and model.V is not None:
        xlabel = f"LV{pcx} ({model.V[0, x_idx]*100:.2f}%, {model.V[1, x_idx]*100:.2f}%)"
        ylabel = f"LV{pcy} ({model.V[0, y_idx]*100:.2f}%, {model.V[1, y_idx]*100:.2f}%)"
    else:
        xlabel = f"LV{pcx}"
        ylabel = f"LV{pcy}"

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f"PLS {mode.capitalize()} Plot: LV{pcx} vs LV{pcy}")

    # --- Common formatting ---
    plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()

    # --- Save and show ---
    filename = f"{target}_PLS_{mode}_LV{pcx}_vs_LV{pcy}.png"
    filepath = os.path.join(output_folder, filename)
    plt.savefig(filepath, dpi=600)
    plt.show()

    print(f"Saved: {filepath}")


#%% PLS scores 1 latent variable 

def pls_plot_lv1_scores(model, df, target,output_folder=None, ):
    """
    Plot PLS scores for models with only one latent variable (LV1).
    Samples are plotted along LV1, colored by Project and shaped by Stage.

    Parameters
    ----------
    model : pls
        Fitted PLS model (instance of your pls class) with one latent variable.
    df : pandas.DataFrame
        Original X data (must have MultiIndex or index with 'Project' and 'Stage').
    target: string
        name of nutrient and type of shelf life this is for 
    output_folder : str, optional
        Folder to save the plot. If None, the plot is only displayed.
    """

    # --- Check ---
    if model.T.shape[1] != 1:
        raise ValueError("This function is only for models with one latent variable (LV1).")

    # --- Extract LV1 scores ---
    scores = model.T[:, 0]

    # --- Extract metadata from MultiIndex ---
    if isinstance(df.index, pd.MultiIndex):
        projects = df.index.get_level_values("Project")
        stages = df.index.get_level_values("Stage")
    else:
        projects = pd.Series(["All"] * len(df))
        stages = pd.Series(["All"] * len(df))

    # --- Create plot ---
    plt.figure(figsize=(8, 4))
    ax = plt.gca()

    sns.scatterplot(
        x=scores,
        y=np.zeros_like(scores),   # 1D axis
        hue=projects,
        style=stages,
        s=70, alpha=0.85,
        ax=ax
    )

    # --- Styling ---
    if hasattr(model, "V"):
        xlabel = f"LV1 ({model.V[0, 0]*100:.2f}%, {model.V[1, 0]*100:.2f}%)"
    else:
        xlabel = "LV1"

    ax.set_xlabel(xlabel)
    ax.set_yticks([])
    ax.set_ylabel("")
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title("PLS Scores (LV1)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()

    # --- Save and show ---
    if output_folder is not None:
        os.makedirs(output_folder, exist_ok=True)
        filepath = os.path.join(output_folder, "PLS_LV1_scores_{target}.png")
        plt.savefig(filepath, dpi=600)
        print(f"Saved: {filepath}")

    plt.show()




#%% Random Forest Funtions
import os
import numpy as np
import matplotlib.pyplot as plt
import shap

def rf_results(ytrain, ytest, xtrain, xtest, cur_model, folder, nutr, top_features=None):
    """
    Evaluate a Random Forest model and save:
    1. True vs Predicted plots for training and testing.
    2. SHAP beeswarm plot for variable importance (training data).

    Parameters
    ----------
    ytrain, ytest : pandas.Series or np.ndarray
        True response values for training and testing sets.
    xtrain, xtest : pandas.DataFrame or np.ndarray
        Feature matrices for training and testing sets.
    cur_model : fitted RandomForest model
        Trained model to evaluate.
    folder : str
        Folder where plots will be saved.
    nutr : str
        Label (e.g., nutrient name) used for filenames.
    top_features : int, optional
        Number of most influential variables to display in SHAP plot.
        If None, show all features.
    """

    # Ensure output folder exists
    os.makedirs(folder, exist_ok=True)

    # --- Predictions ---
    ytrain_hat = cur_model.predict(xtrain)
    ytest_hat = cur_model.predict(xtest)

    # --- Metrics ---
    RMSE_train = np.mean((ytrain.to_numpy() - ytrain_hat) ** 2) ** 0.5
    R2_train = np.corrcoef(ytrain.to_numpy(), ytrain_hat)[0, 1] ** 2
    RMSE_test = np.mean((ytest.to_numpy() - ytest_hat) ** 2) ** 0.5
    R2_test = np.corrcoef(ytest.to_numpy(), ytest_hat)[0, 1] ** 2

    # --- 1️⃣ True vs Predicted Plot ---
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.scatter(ytrain, ytrain_hat, color="b", alpha=0.7)
    plt.plot([ytrain.min(), ytrain.max()], [ytrain.min(), ytrain.max()], "k--", lw=1)
    plt.xlabel("Reference")
    plt.ylabel("Prediction")
    plt.grid(False)
    plt.title(f"Training (R² = {R2_train:.2f}, RMSE = {RMSE_train:.2f})")

    plt.subplot(1, 2, 2)
    plt.scatter(ytest, ytest_hat, color="g", alpha=0.7)
    plt.plot([ytest.min(), ytest.max()], [ytest.min(), ytest.max()], "k--", lw=1)
    plt.xlabel("Reference")
    plt.ylabel("Prediction")
    plt.grid(False)
    plt.title(f"Testing (R² = {R2_test:.2f}, RMSE = {RMSE_test:.2f})")

    plt.tight_layout()
    ref_pred_path = os.path.join(folder, f"{nutr}_refvspred.png")
    plt.savefig(ref_pred_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()
    print(f" True versus predicted saved to: {ref_pred_path}")

    # SHAP Beeswarm Plot
    try:
        explainer = shap.Explainer(cur_model)
        shap_values = explainer(xtrain)

        # If top_features is set, filter the SHAP values
        if top_features is not None and top_features < xtrain.shape[1]:
            mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
            top_idx = np.argsort(mean_abs_shap)[::-1][:top_features]
            xtrain_top = xtrain.iloc[:, top_idx]
            shap_values_top = shap_values[:, top_idx]
        else:
            xtrain_top = xtrain
            shap_values_top = shap_values

        # Plot SHAP beeswarm
        shap.plots.beeswarm(shap_values_top, max_display=top_features or xtrain.shape[1], show=False)
        plt.title(
            f"Variable Importance (SHAP)\nTop {top_features if top_features else xtrain.shape[1]} features"
        )
        plt.tight_layout()

        shap_path = os.path.join(folder, f"{nutr}_shapvalues.png")
        plt.savefig(shap_path, dpi=300, bbox_inches="tight")
        plt.show()
        plt.close()
        print(f"Saved: {shap_path}")

    except Exception as e:
        print(f"SHAP plotting failed for {nutr}: {e}")

    # --- Print metrics ---
    print(f"\nResults for {nutr}")
    print(f"RMSE_train: {RMSE_train:.2f} RMSE_test: {RMSE_test:.2f}")
    print(f"R²_train:   {R2_train:.2f} R²_test:   {R2_test:.2f}\n")

#%% RF results 
import os
import numpy as np
import matplotlib.pyplot as plt
import shap

def rf_results(ytrain, ytest, xtrain, xtest, cur_model, folder, nutr, top_features=None):
    """
    Evaluate a Random Forest model and save:
    1. True vs Predicted plots for training and testing (R² and RMSE in legend).
    2. SHAP beeswarm plot for variable importance (training data).

    Parameters
    ----------
    ytrain, ytest : pandas.Series or np.ndarray
        True response values for training and testing sets.
    xtrain, xtest : pandas.DataFrame or np.ndarray
        Feature matrices for training and testing sets.
    cur_model : fitted RandomForest model
        Trained model to evaluate.
    folder : str
        Folder where plots will be saved.
    nutr : str
        Label (e.g., nutrient name) used for filenames.
    top_features : int, optional
        Number of most influential variables to display in SHAP plot.
        If None, show all features.
    """

    # Ensure output folder exists
    os.makedirs(folder, exist_ok=True)

    #  Predictions 
    ytrain_hat = cur_model.predict(xtrain)
    ytest_hat = cur_model.predict(xtest)

    #  Metrics 
    RMSE_train = np.mean((ytrain.to_numpy() - ytrain_hat) ** 2) ** 0.5
    R2_train = np.corrcoef(ytrain.to_numpy(), ytrain_hat)[0, 1] ** 2
    RMSE_test = np.mean((ytest.to_numpy() - ytest_hat) ** 2) ** 0.5
    R2_test = np.corrcoef(ytest.to_numpy(), ytest_hat)[0, 1] ** 2

    # True vs Predicted Plot ---
    plt.figure(figsize=(12, 5))

    # Training set
    plt.subplot(1, 2, 1)
    plt.scatter(ytrain, ytrain_hat, color="r", alpha=0.8, label=f"R²= {R2_train:.2f}\nRMSE= {RMSE_train:.2f}")
    plt.plot([ytrain.min(), ytrain.max()], [ytrain.min(), ytrain.max()], "k--", lw=1)
    plt.xlabel("Reference Y")
    plt.ylabel("Predicted Y")
    plt.title("Training")
    plt.grid(False)
    plt.legend(frameon=False, loc="upper left")

    # Testing set
    plt.subplot(1, 2, 2)
    plt.scatter(ytest, ytest_hat, color="darkgreen", alpha=0.8, label=f"R²= {R2_test:.2f}\nRMSE= {RMSE_test:.2f}")
    plt.plot([ytest.min(), ytest.max()], [ytest.min(), ytest.max()], "k--", lw=1)
    plt.xlabel("Reference Y")
    plt.ylabel("Predicted Y")
    plt.title("Testing")
    plt.grid(False)
    plt.legend(frameon=False, loc="upper left")

    plt.tight_layout()
    ref_pred_path = os.path.join(folder, f"{nutr}_refvspred.png")
    plt.savefig(ref_pred_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()
    print(f"Saved: {ref_pred_path}")

    # SHAP Beeswarm Plot 
    try:
        explainer = shap.Explainer(cur_model)
        shap_values = explainer(xtrain)

        # Filter top features if specified
        if top_features is not None and top_features < xtrain.shape[1]:
            mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
            top_idx = np.argsort(mean_abs_shap)[::-1][:top_features]
            shap_values_top = shap_values[:, top_idx]
        else:
            shap_values_top = shap_values

        shap.plots.beeswarm(shap_values_top, max_display=top_features or xtrain.shape[1], show=False)
        plt.title(
            f"Variable Importance (SHAP)\nTop {top_features if top_features else xtrain.shape[1]} features"
        )
        plt.tight_layout()

        shap_path = os.path.join(folder, f"{nutr}_shapvalues.png")
        plt.savefig(shap_path, dpi=300, bbox_inches="tight")
        plt.show()
        plt.close()
        print(f"Saved: {shap_path}")

    except Exception as e:
        print(f"SHAP plotting failed for {nutr}: {e}")

    # Print metrics 
    print(f"\nResults for {nutr}")
    print(f"Train: RMSE = {RMSE_train:.2f}  R²= {R2_train:.2f}")
    print(f"Test:  RMSE = {RMSE_test:.2f}  R² = {R2_test:.2f}\n")
    
#%% 