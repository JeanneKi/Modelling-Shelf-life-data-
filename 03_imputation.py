# -*- coding: utf-8 -*-
"""
Created on Mon Oct  6 13:47:25 2025

@author: KienzJ01

Imputation of Dataset A 
- Mean imputation and validation  
- PCA Imputation and validation 

Run script functions_v5 first 
"""

# creating outputfolders for accelerated and normal shelf life 
folder = 'Normal'
os.makedirs(folder, exist_ok=True)  # Create folder if it doesn't exist

accelerated = 'Accelerated'
os.makedirs(accelerated, exist_ok=True)  # Create folder if it doesn't exist

# functions in functions_v5
#%% Mean and PCA Imputation and validation normal shelf life 
#creating folder 
folder_imp = 'Normal/Exploration'
os.makedirs(folder_imp, exist_ok=True)  # Create folder if it doesn't exist

#create daraframe witout missings 
df6b_3d_val = df6b_3d.copy() 
#remove more than 30% missing 
df6b_3d_val = df6b_3d_val.loc[:, df6b_3d_val.isnull().mean() <= 0.3] 
#drop all columns with missings 
df6b_3d_val = df6b_3d_val.dropna(axis = 1 )

# We validate with the same fraction of missing values as the real data.
fraction = df6b_3d.isna().sum().sum()/np.prod(df6b_3d.shape)


# ============= Mean 
df6b_3d_meanimp = df6b_3d.fillna(df6b_3d.mean()) # fill columns with mean 
results_mean = mean_validation(df6b_3d_val, fraction) #validate 
#plot true versus predicted 
plot_imputer_validation(results_mean, title="normal shelf life", savepath= "Normal/Exploration/mean_imputation_validation.png")

# ============= PCA
#run PCA imputation 
df6b_3d_pca, rel_changes, r2_obs, r2_imp = pca_impute(
    df6b_3d,
    variance_threshold=0.80,
    tol=0.1,          # 10% relative change
    max_iter=100,
    verbose=True,
    return_history=True,
    plot_r2="Normal/Exploration/r2_iterations_all.png"  # saves R² progress to file
)

# validate 
results_3dpca = validate_imputer(df6b_3d_val, lambda d: pca_impute(d, verbose=False), mask_fraction= fraction)
print( "RMSE:", results_3dpca["RMSE"].round(2), ",", "MAE:", results_3dpca["MAE"].round(2), ",","R2:",results_3dpca["R2"])
plot_imputer_validation(results_3dpca, title="normal shelf life", savepath= "Normal/Exploration/pca_imputation_validation.png")

#%% Imputation and validation accelerated shelf life 
# creating folder 
folder_imp_ac = 'Accelerated/Exploration'
os.makedirs(folder_imp_ac, exist_ok=True)  # Create folder if it doesn't exist

# create dataframe without missings 
df6b_ac4_val = df6b_ac4.copy()
df6b_ac4_val = df6b_ac4_val.loc[:, df6b_ac4_val.isnull().mean() <= 0.3] 
df6b_ac4_val =  df6b_ac4_val.dropna(axis = 1 )

# We validate with the same fraction of missing values as the real data.
fraction_ac = df6b_ac4.isna().sum().sum()/np.prod(df6b_ac4.shape)

# ============= Mean 
df6b_ac4_meanimp = df6b_ac4.fillna(df6b_ac4.mean()) # fill columns with mean 
mean_ac = mean_validation(df6b_ac4_val, fraction_ac) #validate 
plot_imputer_validation(mean_ac, title="accelerated shelf life", savepath= "Accelerated/Exploration/mean_imputation_validation.png")

# ============= PCA
# run the PCA
df6b_ac4_pca, rel_changes, r2_obs, r2_imp = pca_impute(
    df6b_ac4,
    variance_threshold=0.80,
    tol=0.01,          # 10% relative change
    max_iter=100,
    verbose=True,
    return_history=True,
    plot_r2="Accelerated/Exploration/r2_iteration.png"  # saves R² progress to file
)

# Validate 
results_ac4pca = validate_imputer(df6b_ac4_val, lambda d: pca_impute(d, verbose=False), mask_fraction= fraction_ac)
print( "RMSE:", results_ac4pca["RMSE"].round(2), ",", "MAE:", results_ac4pca["MAE"].round(2), ",","R2:",results_ac4pca["R2"])
plot_imputer_validation(results_ac4pca, title="acclerated shelf life", savepath= "Accelerated/Exploration/pca_imputation_validation.png")


#%% Export to excel 
df6b_3d_pca.to_excel("dataframes/df6b_3d_pca.xlsx", index = False )
df6b_ac4_meanimp.to_excel("dataframes/df6b_ac4_meanimp.xlsx", index = False)


