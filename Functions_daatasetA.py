# -*- coding: utf-8 -*-
"""
Created on Wed May 21 09:58:12 2025

@author: KienzJ01
MSc Internship Johanna Kienzle at FC

Functions for dataset A 
"""




#%% Strict extraction based on batch-temp-time format and valid times and temperatures 

def extract_and_filter_batches(
    df,
    external_id_col="External ID",
    valid_temps={"0", "5", "25", "30", "37", "40", "20"},
    valid_times={"0", "1", "2", "3", "4", "6", "12", "18", "24"}
):
    """
    Extracts entries where External ID adheres to batch - temp - time. 
    Of those. extracts norm_batch, temp, and time from External ID and filters based on valid temp and time values.
    Returns a cleaned DataFrame with added columns: norm_batch, temp, and time.
    """
    df = df.copy()
    df[external_id_col] = df[external_id_col].astype(str).str.strip() #strips of white spaces 

    # Extract pattern: <norm_batch>-<temp>-<time>. temp and time can only be one or two numbers 
    parts = df[external_id_col].str.extract(r'^([^-]+)-(\d{1,2})-(\d{1,2})$') 
    parts.columns = ["norm_batch", "temp", "time"]

    # Filter valid entries
    valid_mask = parts["temp"].isin(valid_temps) & parts["time"].isin(valid_times)
    df = df.loc[valid_mask].copy()

    # Assign and clean columns
    df["norm_batch"] = parts.loc[valid_mask, "norm_batch"].astype(str).str.strip().str.lower()
    df["temp"] = parts.loc[valid_mask, "temp"].astype(int)
    df["time"] = parts.loc[valid_mask, "time"].astype(int)

    return df

"""
Example usage 
prebiotic_22b = extract_and_filter_batches(prebiotic_22)
"""

#%% Average values 
def average_productbatch(df, value_col="Final"):
    """
    Parameters
    ----------
    df : dataframe, should have column Final (result of analysis), needs to be a numeric column 
    value_col : TYPE, optional
        DESCRIPTION. The default is "final_norm".

    Returns
    -------
    dataframe: where final and final_norm is averaged per product_batch 
    """
    return (
        df
        .dropna(subset=[value_col, "Final"])  #this is only with calumn final 
        .groupby(["product_batch", "Analyte", "time", "temp", "Units"], as_index=False)
        .agg({
            value_col: "mean",
            "Final": "mean"
        })
        .rename(columns={
            value_col: f"avg_{value_col}",
            "Final": "avg_Final"
        })
    )

# #%%
# def sanitize_filename(s):
#     # Replace all characters except letters, digits, underscore, and dash
#     return re.sub(r'[^\w\-]', '_', s)


#%%
def average_productbatchA(df):
    df = df.copy()
    df = (
        df
        .dropna(subset=["Final"])
        .groupby(["product_batch", "Analyte", "time", "temp", "Units", "stage"], as_index=False)
        .agg({"Final": "mean"})
        .rename(columns={"Final": "avg_final"})
    )
    return df 
#%%

# def normalize_by_time0A(df):
#     df = df.copy()
#     df["final_norm"] = (
#         df
#         .groupby(["product_batch", "Analyte", "Units", "stage"], group_keys=False)
#         .apply(lambda group: group.assign(
#             final_norm=group["avg_final"] / group.loc[group["time"] == 0, "avg_final"].iloc[0]
#             if not group.loc[group["time"] == 0, "avg_final"].empty else np.nan
#         ))
#         ["final_norm"]
#     )   
#     return df 

def normalize_by_time0A(df):
    df = df.copy()
    df["final_norm"] = (
        df
        .groupby(["product_batch", "Analyte", "Units", "stage"], group_keys=False)
        .apply(
            lambda group: group.assign(
                final_norm=(
                    group["avg_final"] / group.loc[group["time"] == 0, "avg_final"].iloc[0]
                    if not group.loc[group["time"] == 0, "avg_final"].empty
                    else np.nan
                )
            ),
            include_groups=False  
        )["final_norm"]
    )
    return df





#%% Pivot to wide 

def pivot_to_wide(df):
    df = df.copy() 
    df = df[df["temp"] != 8888]

    df = (
        df.pivot_table(
            index=["product_batch", "temp", 'stage'],
            columns=["Analyte", "time"],
            values="final_norm"))
    
    # Sort columns: first by Analyte, then by numeric time
    df = df.sort_index(axis=1, level=[0, 1], sort_remaining=True)
    
    # Flatten column names
    df.columns = [
        f"{str(analyte)}_{int(time)}"
        for analyte, time in df.columns]
    
    # Reset index if you want the row keys back as columns
    df = df.reset_index()
    
    print(df.head())
    return df 

# #%% Mean Validation 
# def mean_validation(df_clean, fraction_missing, n_iter=30): 
#     df = df_clean.copy()
#     rmse_vals = []
#     r2_vals = []

#     for _ in range(n_iter):
#         mask = np.zeros(df.shape, dtype=bool)

#         # per-column masking
#         for j in range(df.shape[1]):
#             n_rows = df.shape[0]
#             n_to_mask = int(np.floor(fraction_missing * n_rows))
#             chosen_rows = np.random.choice(n_rows, size=n_to_mask, replace=False)
#             mask[chosen_rows, j] = True

#         df_missing = df.mask(mask)
#         df_imputed = df_missing.fillna(df_missing.mean())

#         true_vals = df.values[mask]
#         imputed_vals = df_imputed.values[mask]

#         rmse_vals.append(root_mean_squared_error(true_vals, imputed_vals))
#         r2_vals.append(r2_score(true_vals, imputed_vals))

#     avg_rmse = np.mean(rmse_vals)
#     avg_r2 = np.mean(r2_vals)

#     print("Average RMSE:", round(avg_rmse, 3))
#     print("Average R²:", round(avg_r2, 3))
#     return avg_rmse, avg_r2

#%%
def pca_scores_plot_with_groupsA(X_pca, pca, df, output_folder, pcx=1, pcy=2, figsize=(10,9)):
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
        "Project": df.index.get_level_values("product_batch"),
        "Stage": df.index.get_level_values("stage"),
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
    filepath = os.path.join(output_folder, f"loadingplot_PCA{pcx}_PCA{pcy}.png")
    plt.savefig(filepath)
    plt.show()