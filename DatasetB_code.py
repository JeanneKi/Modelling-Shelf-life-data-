# -*- coding: utf-8 -*-
"""
Created on Mon Sep 15 11:20:38 2025

@author: KienzJ01

Model implementation for clean shelf life dataset 

- Rename temperatures, split data based on temperature and then pivot to wide format 
For both temperatures: 
    - Visualize (missings, histograms, boxplots, correlations)
    - Imputation and Validation of Imputation 
    - PCA 
    - PLS (predicing Vitamin A and C)
    - Random Forest (predicing Vitamin A and C)
"""


#! Run script functions_v5 first! 
#clean_1 = pd.read_csv("C:/Users/KienzJ01/OneDrive - FrieslandCampina/Johanna's Internship/Data/Data/20250911 Clean shelflife data.csv")
clean_1 = pd.read_csv("20250911 Clean shelflife data.csv")
#%% Pivot  both temp
#average Relative over same Project, Stage, Temperature, Time and Analyte 
clean_2 = clean_1.copy()

# Replace 40 with 37 and 20 with 25 
clean_2["Temperature"] = clean_2["Temperature"].replace({20: 25, 40: 37})

print(clean_1["Analyte"].value_counts())
print(clean_1["Project"].value_counts())

# normal shelf life 
clean_4 = clean_2[clean_2["Temperature"] == 25]
# accelerated shelf life 
clean_5 = clean_2[clean_2["Temperature"] == 37]

# Function in script functions
clean_4a = pivot_to_wide2(clean_4) # normal 
clean_5a = pivot_to_wide2(clean_5) # accelerated 

#%%Correlation wtih missings 

plot_cor(clean_4a, "normal/heatmap_missings.png" )

#Correlation 
co_mtx_rawac = clean_5a.corr()
plt.figure(figsize=(25, 20))
sns.set(font_scale=1.3)
sns.heatmap(co_mtx_rawac, 
            #annot = True, annot_kws={'size': 10},
            cmap="PiYG")
plt.yticks(rotation=0, fontsize=16)  # rotation + smaller font
plt.xticks(rotation=45, fontsize=16, ha = 'right')   # x-axis: no rotation, small font
plt.savefig("accelerated/heatmap_missings.png")
plt.tight_layout()
plt.show()

#see the missings 
msno.matrix(clean_4a, sparkline=False, figsize=(16,10), fontsize=11)
plt.savefig("normal/missing.png", dpi = 600)
plt.show()


msno.matrix(clean_5a, sparkline=False, figsize=(16,10), fontsize=11)
plt.savefig("accelerated/missing.png", dpi = 600)
plt.show()


#%% Mean imputation and validation normal and accelerated 

# ========== normal shelf life 
#drop all columns with missing values for validation 
clean_4a_val = clean_4a.dropna(axis = 1)
# use the fraction of missing in orginal dataset 
fraction = clean_4a.isna().sum().sum()/np.prod(clean_4a.shape)
#validate the mean imputation 
results_mean = mean_validation(clean_4a_val, fraction) 
#plot true versus predicted 
plot_imputer_validation(results_mean, title="Mean Imputation Validation", savepath= "normal/mean_imputation_validation.png")

#fill missing with the column mean
clean_4b = clean_4a.fillna(clean_4a.mean()) # fill columns with mean 
clean_4b_difnames = clean_4b.copy() 
clean_4b_difnames.columns = clean_4b_difnames.columns.str[:-3]
# ======== accelerated shelf life 
clean_5a_val = clean_5a.dropna(axis = 1)
fraction_ac = clean_5a.isna().sum().sum()/np.prod(clean_5a.shape)

results_meanac = mean_validation(clean_5a_val, fraction_ac)
plot_imputer_validation(results_meanac, title="Mean Imputation Validation", savepath= "accelerated/mean_imputation_validation.png")

# Fill missing with the column mean 
clean_5b = clean_5a.fillna(clean_5a.mean()) # impute with columns mean 

clean_5b_difnames = clean_5b.copy() 
clean_5b_difnames.columns = clean_5b_difnames.columns.str[:-2]

#%% PCA imputation and Validation  normal and accelerated shelf life 

#code in dataimputation3_v4 

# =========== normal shelf life
# Imputation 
cleab_4a_pca = pca_impute(
    clean_4a,
    variance_threshold = 0.80,
    max_iter = 100,
    tol = 0.010,          # relative change tolerance (e.g., 0.10 = 10%)
    eps= 1e-8,          # safety for division by zero
    random_state = 0,
    verbose = True,      # print iteration info
    return_history = True,
    plot_r2 = "normal/pca_imputation_all",      # plot R² progress over iterations
)

# Validation 
# Need to change settings in the the PCA directly when finetuning 
results = validate_imputer(clean_4a_val, lambda d: pca_impute(d, verbose=False), mask_fraction= fraction)
print( "RMSE:", results["RMSE"].round(2), ",", "MAE:", results["MAE"].round(2), ",","R2:",results["R2"])

plot_imputer_validation(results, title="PCA Imputation Validation", savepath="normal/pca_imputation_validation.png")


# ============= accelerated shelf life 
# Imputation 
cleab_5a_pca = pca_impute(
    clean_5a,
    variance_threshold = 0.80,
    max_iter = 100,
    tol = 0.010,          # relative change tolerance (e.g., 0.10 = 10%)
    eps= 1e-8,          # safety for division by zero
    random_state = 0,
    verbose = True,      # print iteration info
    return_history = True,
    plot_r2 = "accelerated/pca_imputation_all",      # plot R² progress over iterations
)

# Need to change settings in the the PCA direclty when finetuning 
results_ac = validate_imputer(clean_5a_val, lambda d: pca_impute(d, verbose=False), mask_fraction= fraction_ac)
print( "RMSE:", results_ac["RMSE"], ",", "MAE:", results_ac["MAE"], ",","R2:", results_ac["R2"])


plot_imputer_validation(results_ac, title="PCA Imputation Validation", savepath="accelerated/pca_imputation_validation.png")

# Poor results with pca imputation. Also not clear why r2 drops after some iterations 
# Thus, continue with mean imputed value.

# del([fraction, fraction_ac, results, results_ac])
#%% Visualizations data exploration for both temperatures 

#create folders for normal and accelerated shelf life 
output_folder = "normal/data_exploration"
os.makedirs(output_folder, exist_ok=True)

output_folder_ac = "accelerated/data_exploration"
os.makedirs(output_folder_ac, exist_ok=True)


# =============== normal shelf life 
# Missings 
plot_cumulative_missing(clean_4a, "normal", cutoff=0.8, axis='columns')
plot_cumulative_missing(clean_4a, "normal", cutoff=0.8, axis='rows')

# distributions
save_boxplots(clean_4b_difnames, "normal/data_exploration")
save_histograms(clean_4b_difnames, "normal/data_exploration")
save_combined_boxplot(clean_4b_difnames, "normal/data_exploration", filename="all_boxplots.png")

#Correlation 
co_mtx = clean_4b.corr()
plt.figure(figsize=(25, 20))
sns.set(font_scale=1.3)
sns.heatmap(co_mtx, 
            #annot = True, annot_kws={'size': 10},
            cmap="PiYG")
plt.yticks(rotation=0, fontsize=16)  # rotation + smaller font
plt.xticks(rotation=45, fontsize=16, ha = 'right')   # x-axis: no rotation, small font
plt.savefig("normal/heatmap_imputed.png")
plt.tight_layout()
plt.show()


# =============== accelerated shelf life 
# Missings code in dataexploration_v4 
plot_cumulative_missing(clean_5a, "accelerated", cutoff=0.8, axis='columns')
plot_cumulative_missing(clean_5a, "accelerated", cutoff=0.8, axis='rows')

# Distributions 
save_boxplots(clean_5b, "accelerated/data_exploration")
save_histograms(clean_5b, "accelerated/data_exploration")
save_combined_boxplot(clean_5b, output_folder="accelerated/data_exploration", filename="all_boxplots.png")

#Correlation 
co_mtx2 = clean_5b.corr()
plt.figure(figsize=(25, 20))
sns.set(font_scale=1.3)
sns.heatmap(co_mtx2, 
            #annot = True, annot_kws={'size': 10},
            cmap="PiYG")
plt.yticks(rotation=0, fontsize=16)  # rotation + smaller font
plt.xticks(rotation=45, fontsize=16, ha = 'right')   # x-axis: no rotation, small font
plt.savefig("accelerated/heatmap_imputed.png")
plt.tight_layout()
plt.show()


#%% PCA both temperatures 

# ================= normal shelf life 
# Fitting PCA =====================
X_no = StandardScaler().fit_transform(clean_4b)
#Run PCA 
pca1 = PCA()
X_no2 = pca1.fit_transform(X_no)


# Visualization PCA ==================  
output_folder = "normal/PCA"
os.makedirs(output_folder, exist_ok=True)

pca_vis(pca1, 'normal after imputation', output_folder , n_toplot = 15)


# score plot coloured by batch and stage 
#drop level of temp
# clean_4c = clean_4b.droplevel("Batch")

#can only be run if PCA is run beforehand 
# Different pcs 
pca_scores_plot_with_groups(X_no2, pca1, clean_4b, output_folder,pcx=1, pcy=2, figsize= (7,6) )
pca_scores_plot_with_groups(X_no2, pca1, clean_4b, output_folder, pcx=3, pcy=4)
pca_scores_plot_with_groups(X_no2, pca1, clean_4b, output_folder, pcx=5, pcy=6)
pca_scores_plot_with_groups(X_no2, pca1, clean_4b, output_folder, pcx=7, pcy=8)
pca_scores_plot_with_groups(X_no2, pca1, clean_4b, output_folder, pcx=9, pcy=10)

#loading plot 
pca_loadings(pca1, clean_4b, output_folder)
pca_loadings2(pca1,clean_4b, output_folder, pc_x=1, pc_y=2, scale_arrows=0.85)

#Biplot 
pca_biplot_batches_stages(clean_4b, output_folder, scale_loadings= 15)
pca_biplot_batches_stages2(clean_4b, output_folder, n_components=5, pcx=1, pcy=2, scale_loadings=10)
pca_biplot_batches_stages2(clean_4b, output_folder, n_components=5, pcx=3, pcy=4, scale_loadings=10)
pca_biplot_batches_stages2(clean_4b, output_folder, n_components=6, pcx=5, pcy=6, scale_loadings=10)

# =============== accelerated shelf life 

X_ac = StandardScaler().fit_transform(clean_5b)
#Run PCA 
pca = PCA()
X_ac2 = pca.fit_transform(X_ac)


# Visualization PCA ==================  
output_folder_ac = "accelerated/PCA"
os.makedirs(output_folder_ac, exist_ok=True)

pca_vis(pca, 'ac after imputation', output_folder_ac )  


#can only be run if PCA is run beforehand 
pca_scores_plot_with_groups(X_ac2, pca, clean_5b, output_folder_ac)
 

# Plot for different pcs. Save results in folder. 
pca_scores_plot_with_groups(X_ac2, pca, clean_5b, output_folder_ac,pcx=1, pcy=2)
pca_scores_plot_with_groups(X_ac2, pca, clean_5b, output_folder_ac, pcx=3, pcy=4)
pca_scores_plot_with_groups(X_ac2, pca, clean_5b, output_folder_ac, pcx=5, pcy=6)
pca_scores_plot_with_groups(X_ac2, pca, clean_5b, output_folder_ac, pcx=7, pcy=8)
pca_scores_plot_with_groups(X_ac2, pca, clean_5b, output_folder_ac, pcx=9, pcy=10)

#loading plot 
pca_loadings(pca, clean_5b, output_folder_ac)
pca_loadings2(pca, clean_5b, output_folder_ac, pc_x=1, pc_y=2, scale_arrows=0.85)

#Biplot 
pca_biplot_batches_stages(clean_5b, output_folder_ac, scale_loadings= 15)


pca_biplot(clean_5b, output_folder_ac, pcx=3, pcy=4, scale_loadings = 17)
pca_biplot_batches_stages2(clean_5b, output_folder_ac, n_components=5, pcx=3, pcy=4, scale_loadings=17)
pca_biplot_batches_stages2(clean_5b, output_folder_ac, n_components=5, pcx=5, pcy=6, scale_loadings=17)

#%% Random Forest Vitamin C, A, Protein  normal shelf life

# Code from Tim, only slightly changed because code was combined in a function
#create output folder 
folder_rf = "normal/RandomForest"
os.makedirs(folder_rf, exist_ok=True) 


# Set op the grid(s) for the hyperparameters that we will optimize for the
# Random Forest regressor.
param_grid = {"n_estimators": [2, 5, 10, 20],
              "criterion": ["squared_error", "friedman_mse", "absolute_error", "poisson"],
              "max_depth": [3, 5, 8, 10 ],
              "min_samples_split": [3, 6, 8, 10],
              "min_samples_leaf": [3, 6, 10],
              "max_features": [None, "sqrt", "log2"]}
# ============ Vitamin C 
# Preparing data
# This is he same as for PLS 
X, Xtest, y, Ytest = tt_split2(clean_4b_difnames,"Vitamin C" )
y = y.squeeze()
Ytest = Ytest.squeeze()



# Initialize the model (and fixing the random seed to guarantee
# reproducibility).
model = RandomForestRegressor(random_state=42)

# Calibrate the model (including hyperparameter optimization) on the training
# data. Note that an inner 5-fold (random) cross-validation is used for this.
grid_search = GridSearchCV(estimator=model, param_grid=param_grid, scoring="neg_mean_squared_error", cv=5, n_jobs=-1, verbose=0)
grid_search.fit(X, y)
# saves rest RFR with optimal hyperparameters into model
model = grid_search.best_estimator_

print(grid_search.best_params_)    
# RMSE_train, R2_train, RMSE_test, R2_test =
rf_results(y, Ytest, X, Xtest, model, folder_rf, "VitC", top_features = 15)

# Clear workspace 
del([model,X, Xtest, y, Ytest ])

#% ======== Vitamin A 
Xtrain_vita, Xtest_vita,Ytrain_vita, Ytest_vita = tt_split2(clean_4b_difnames, "Vitamin A")
Ytrain_vita = Ytrain_vita.squeeze()  
Ytest_vita = Ytest_vita.squeeze()


model_vita = RandomForestRegressor(random_state=42)
grid_search_vita = GridSearchCV(estimator=model_vita, 
                                param_grid=param_grid, scoring="neg_mean_squared_error", cv=5, n_jobs=-1, verbose=0)
grid_search_vita.fit(Xtrain_vita, Ytrain_vita)
# saves rest RFR with optimal hyperparameters into model
model_vita = grid_search_vita.best_estimator_

print(grid_search_vita.best_params_)    
rf_results(Ytrain_vita, Ytest_vita, Xtrain_vita, Xtest_vita, model_vita, folder_rf, "VitA", top_features = 10)

del([model_vita, Ytrain_vita, Ytest_vita, Xtrain_vita, Xtest_vita, grid_search_vita ])

#% ======== Protein
X, Xtest,Y, Ytest = tt_split2(clean_4b_difnames, "Protein (N*6.25)")
Y = Y.squeeze()  
Ytest = Ytest.squeeze()

model = RandomForestRegressor(random_state=42)
grid_search = GridSearchCV(estimator=model, param_grid=param_grid, scoring="neg_mean_squared_error", cv=5, n_jobs=-1, verbose=0)
grid_search.fit(X, Y)
# saves rest RFR with optimal hyperparameters into model
model = grid_search.best_estimator_
print(grid_search.best_params_)    
rf_results(Y, Ytest, X, Xtest, model, folder_rf, "Protein", top_features = 5)

del([X, Xtest,Ytrain, Ytest,grid_search, model])
#%% Random Forest Vitamin C, A, Protein accelerated shelf life 

#create output folder 
folder_rf_ac = "accelerated/RandomForest"
os.makedirs(folder_rf_ac, exist_ok=True) 


# Set op the grid(s) for the hyperparameters that we will optimize for the
# Random Forest regressor.
param_grid_ac = {"n_estimators": [2, 5, 10, 20],
              "criterion": ["squared_error", "friedman_mse", "absolute_error", "poisson"],
              "max_depth": [3, 5, 8, 10 ],
              "min_samples_split": [3, 6, 8, 10],
              "min_samples_leaf": [3, 6, 10],
              "max_features": [None, "sqrt", "log2"]}

# ============ Vitamin C 
#split in 80,20
X_ac, Xtest_ac, y_ac, Ytest_ac= tt_split2(clean_5b_difnames,"Vitamin C" )

#this is just so it fits in the other function 
y_ac = y_ac.squeeze()
Ytest_ac = Ytest_ac.squeeze() 

#define the model
model_ac = RandomForestRegressor(random_state = 42)
#do the training with CV on the training set 
grid_search_ac = GridSearchCV(estimator=model_ac, param_grid=param_grid_ac, scoring="neg_mean_squared_error", cv=5, n_jobs=-1, verbose=0)
grid_search_ac.fit(X_ac, y_ac)
model_ac = grid_search_ac.best_estimator_
# print the best parameters (just for curisoty)
print(grid_search_ac.best_params_)    
rf_results(y_ac, Ytest_ac, X_ac, Xtest_ac, model_ac, folder_rf_ac, "VitC", top_features = 8)

del([X_ac, Xtest_ac, y_ac, Ytest_ac,model_ac, grid_search_ac])

#========= Vitamin A 
X_ac_vita, Xtest_ac_vita, y_ac_vita, Ytest_ac_vita = tt_split2(clean_5b_difnames,"Vitamin A" )
y_ac_vita =  y_ac_vita.squeeze()
Ytest_ac_vita = Ytest_ac_vita.squeeze()

model_acA = RandomForestRegressor(random_state = 42)
grid_search_acA = GridSearchCV(estimator=model_acA, param_grid=param_grid_ac, scoring="neg_mean_squared_error", cv=5, n_jobs=-1, verbose=0)
grid_search_acA.fit(X_ac_vita, y_ac_vita)
model_acA = grid_search_acA.best_estimator_
print(grid_search_acA.best_params_)    
rf_results(y_ac_vita, Ytest_ac_vita, X_ac_vita, Xtest_ac_vita, model_acA, folder_rf_ac, "VitA", top_features = 4)
del([y_ac_vita, Ytest_ac_vita, X_ac_vita, Xtest_ac_vita, model_acA,grid_search_acA ])

# ============== Protein 
X, Xtest, y, Ytest = tt_split2(clean_5b_difnames,"Protein (N*6.25)" )
y =  y.squeeze()
Ytest = Ytest.squeeze()

model = RandomForestRegressor(random_state = 42)
grid_search = GridSearchCV(estimator=model, param_grid=param_grid, scoring="neg_mean_squared_error", cv=5, n_jobs=-1, verbose=0)
grid_search.fit(X, y)
model= grid_search.best_estimator_
print(grid_search.best_params_)   
rf_results(y, Ytest, X, Xtest, model, folder_rf_ac, "Protein_top2", top_features = 2)

del([y, Ytest, X, Xtest, model, grid_search])



#%% PLS +VS Vitamin C normal shelf life using Tims code 

# Split the data  
# This is the same way it is split for my code. 
# This way we can use the same test set for the RF 
X, Xtest, y, Ytest = tt_split2(clean_4b_difnames,"Vitamin C" )

#  from Demo PCA PLS  file from Tim

# PLS ==================== 
# Initizlie model, using autoscaling on X and (only) mean-centering on Y.
# Considering 20 latent variables at maximum.
model = tim.pls(X.to_numpy(), y.to_numpy(), xscale=2, yscale=1, nlv=20)

# Optimze number of latent variables using a 5-fold Venetian Blinds cross-
# validation. Note that for this training set, the data is still sorted on
# increasing Y, so this internal resampling is essentially the cross-validation
# equivalent of what is used for the independent test set separation.
model = model.optimize(scheme='vblinds', k=5)

# Run the model on the training data to get the train accuracy.
model.calibration = tim.pls_prediction(model, X.to_numpy(), y.to_numpy())

# Run the model on the testing data to get the test accuracy.
model.validation = tim.pls_prediction(model, Xtest.to_numpy(), Ytest.to_numpy())

# Plot the accuracy of the model on the training and testing data.
tim.plot_predvsref(model.calibration, color="red")
tim.plot_predvsref(model.validation, color="green")
#plt.savefig("normal/PLS/VitC_validation_tim")

plot_regressionvector(model, varnames= X.columns,title = "Regression vector of Vitmain C for normal shelf life, datset B",filename =  "normal/PLS/regressionvector_normal_Vitamin C",bar=True, grid=True, figsize=(12, 10), rotation=45, sort = True)
print(model.nlv)
pls_plot_lv1_scores(model, X, target = "VitC_normal", output_folder= "normal/PLS")


#del(model)

# PLS with Variable selection =================
# Do the variable selection.
model = model.varselect(method=3)

# The following is mostly the same as above, but we only use the variables selected.
model.calibration = tim.pls_prediction(model, X.iloc[:, model.varselection.selection].to_numpy(), y.to_numpy())
model.validation = tim.pls_prediction(model, Xtest.iloc[:, model.varselection.selection].to_numpy(), Ytest.to_numpy())
tim.plot_predvsref(model.calibration, color="red")
tim.plot_predvsref(model.validation, color="green")

#how many latent variables are selected 
print(model.nlv)

#Associated plots 
plot_regressionvector(model, varnames= X.columns,title = "Regression vector of Vitmain C for normal shelf life, datset B",filename =  "normal/PLS/regressionvector_normal_Vitamin C_VS",bar=True, grid=True, figsize=(12, 10), rotation=45, sort = True)
pls_plot_batches_stages(model, X, "normal/PLS", target = "VitC_VS", pcx=1, pcy=2, mode="biplot")
pls_plot_batches_stages(model, X, "normal/PLS", target = "VitC_VS", pcx=1, pcy=2, mode= "scores")
pls_plot_batches_stages(model, X, "normal/PLS", target = "VitC_VS",pcx=1, pcy=2, mode= "loadings")



del([X, Xtest, y, Ytest, model])

#%% PLS + VS Vitamin C accelerated

# Split the data 
X_ac, Xtest_ac, y_ac, Ytest_ac= tt_split2(clean_5b_difnames,"Vitamin C" )
# PLS ==================== 
model = tim.pls(X_ac.to_numpy(), y_ac.to_numpy(), xscale=2, yscale=1, nlv=20)
model = model.optimize(scheme='vblinds', k=5)
model.calibration = tim.pls_prediction(model, X_ac.to_numpy(), y_ac.to_numpy())
model.validation = tim.pls_prediction(model, Xtest_ac.to_numpy(), Ytest_ac.to_numpy())

# Plot the accuracy of the model on the training and testing data.
# Saving the plots does not work 
tim.plot_predvsref(model.calibration, color="red")
tim.plot_predvsref(model.validation, color="green")

#How many latent variables are selected 
print(model.nlv) #1 is selected 

# Make some plots for the model
plot_regressionvector(model, varnames= X_ac.columns,title = "Regression vector of Vitmain C for accelerated shelf life, datset B",filename =  "accelerated/PLS/regressionvector_ac_Vitamin C",bar=True, grid=True, figsize=(12, 10), rotation=45, sort = True)
pls_plot_lv1_scores(model, X_ac, target = "VitC_ac", output_folder= "accelerated/PLS")

# PLS with Variable selection =================

model = model.varselect(method=3)
model.calibration = tim.pls_prediction(model, X_ac.iloc[:, model.varselection.selection].to_numpy(), y_ac.to_numpy())
model.validation = tim.pls_prediction(model, Xtest_ac.iloc[:, model.varselection.selection].to_numpy(), Ytest_ac.to_numpy())
tim.plot_predvsref(model.calibration, color="red")
tim.plot_predvsref(model.validation, color="green")
print(model.nlv)

#Plots 
plot_regressionvector(model, varnames= X_ac.columns,title = "Regression vector of Vitmain C for accelerated shelf life, datset B",filename =  "accelerated/PLS/regressionvector_accelerated_Vitamin C_VS",bar=True, grid=True, figsize=(12, 10), rotation=45, sort = True)
pls_plot_batches_stages(model, X_ac, "accelerated/PLS", target = "VitC_VS", pcx=1, pcy=2, mode="biplot")
pls_plot_batches_stages(model, X_ac, "accelerated/PLS", target = "VitC_VS", pcx=1, pcy=2, mode= "scores")
pls_plot_batches_stages(model, X_ac, "accelerated/PLS", target = "VitC_VS",pcx=1, pcy=2, mode= "loadings")

pls_plot_batches_stages(model, X_ac, "accelerated/PLS", target = "VitC_VS", pcx=3, pcy=4, mode="biplot")
pls_plot_batches_stages(model, X_ac, "accelerated/PLS", target = "VitC_VS", pcx=3, pcy=4, mode= "scores")
pls_plot_batches_stages(model, X_ac, "accelerated/PLS", target = "VitC_VS",pcx=3, pcy=4, mode= "loadings")

del([model, X_ac, Xtest_ac, y_ac, Ytest_ac])

#%% PLS + VS Vitamin A normal shelf life 

# Split the data 
clean_4b_difnames = clean_4b.copy() 
clean_4b_difnames.columns = clean_4b_difnames.columns.str[:-3]

#X_vita, Xtest_vita, y_vita, Ytest_vita = tt_split2(clean_4b_difnames,"Vitamin A_24" )
X_vita, Xtest_vita, y_vita, Ytest_vita, Ctr, Cte = tt_split2_multiindex(clean_4b_difnames, "Vitamin A")


# PLS ==================== 
model = tim.pls(X_vita.to_numpy(), y_vita.to_numpy(), xscale=2, yscale=1, nlv=20) #autoscale x, mean center y, extract 20 latent variables 
model = model.optimize(scheme='vblinds', k=5)

# Run the model on the training data to get the train accuracy.
model.calibration = tim.pls_prediction(model, X_vita.to_numpy(), y_vita.to_numpy())

# Run the model on the testing data to get the test accuracy.
model.validation = tim.pls_prediction(model, Xtest_vita.to_numpy(), Ytest_vita.to_numpy())

# Plot the accuracy of the model on the training and testing data.
tim.plot_predvsref(model.calibration, color="red")
#plt.savefig("normal/PLS/VitC_calibration_tim")
tim.plot_predvsref(model.validation, color="green")
#plt.savefig("normal/PLS/VitC_validation_tim")


# Make some plots for the model.
plot_regressionvector(model, varnames= X_vita.columns,title = "Regression vector of Vitmain A for normal shelf life, datset B",filename =  "normal/PLS/regressionvector_normal_Vitamin A",bar=True, grid=True, figsize=(12, 10), rotation=45, sort = True)
pls_plot_batches_stages(model, X_vita, "normal/PLS",  pcx=1, pcy=2, mode="biplot")
pls_plot_batches_stages(model, X_vita, "normal/PLS", pcx=1, pcy=2, mode= "scores")
pls_plot_batches_stages(model, X_vita, "normal/PLS", pcx=1, pcy=2, mode= "loadings")

print(model.nlv) #2 

# PLS with Variable selection =================
model = model.varselect(method=3)
print(model.nlv)#2 
model.calibration = tim.pls_prediction(model, X_vita.iloc[:, model.varselection.selection].to_numpy(), y_vita.to_numpy())
model.validation = tim.pls_prediction(model, Xtest_vita.iloc[:, model.varselection.selection].to_numpy(), Ytest_vita.to_numpy())
tim.plot_predvsref(model.calibration, color="red")
tim.plot_predvsref(model.validation, color="green")

# Which variables are selected 
var_selected = model.varselection.selection
print(clean_4b.columns[var_selected])
plot_regressionvector(model, varnames= X_vita.columns,title = "Regression vector of Vitmain A for normal shelf life, datset B",filename =  "normal/PLS/regressionvector_normal_Vitamin A_VS",bar=True, grid=True, figsize=(12, 10), rotation=45, sort = True)
pls_plot_batches_stages(model, X_vita, "normal/PLS", target = "VS_VitA", pcx=1, pcy=2, mode="biplot")
pls_plot_batches_stages(model, X_vita, "normal/PLS", target = "VS_VitA", pcx=1, pcy=2, mode= "scores")
pls_plot_batches_stages(model, X_vita, "normal/PLS", target = "VS_VitA",pcx=1, pcy=2, mode= "loadings", arrow_style = "head")

del([model,X_vita, Xtest_vita, y_vita, Ytest_vita])

#%% PLS + VS Vitamin A accelerated shelf life 

# Split the data 

X_ac_vita, Xtest_ac_vita, y_ac_vita, Ytest_ac_vita = tt_split2(clean_5b_difnames,"Vitamin A" )
# PLS ==================== 
model = tim.pls(X_ac_vita.to_numpy(), y_ac_vita.to_numpy(), xscale=2, yscale=1, nlv=20)
model = model.optimize(scheme='vblinds', k=5)

# Run the model on the training data to get the train accuracy.
model.calibration = tim.pls_prediction(model, X_ac_vita.to_numpy(), y_ac_vita.to_numpy())

# Run the model on the testing data to get the test accuracy.
model.validation = tim.pls_prediction(model, Xtest_ac_vita.to_numpy(), Ytest_ac_vita.to_numpy())

# Plot the accuracy of the model on the training and testing data.
tim.plot_predvsref(model.calibration, color="red")
tim.plot_predvsref(model.validation, color="green")

print(model.nlv) # 1 is selected

# Make some plots for the model
plot_regressionvector(model, varnames= X_ac_vita.columns,title = "Regression vector of Vitmain A for accelerated shelf life, datset B",filename =  "accelerated/PLS/regressionvector_ac_Vitamin A",bar=True, grid=True, figsize=(12, 10), rotation=45, sort = True)
pls_plot_lv1_scores(model, X_ac_vita, target = "VitA_ac", output_folder= "accelerated/PLS")

# PLS with Variable selection =================
model = model.varselect(method=3)
model.calibration = tim.pls_prediction(model, X_ac_vita.iloc[:, model.varselection.selection].to_numpy(), y_ac_vita.to_numpy())
model.validation = tim.pls_prediction(model, Xtest_ac_vita.iloc[:, model.varselection.selection].to_numpy(), Ytest_ac_vita.to_numpy())
tim.plot_predvsref(model.calibration, color="red")
#plt.savefig("accelerated/PLS/VitA_cali_tim_VS")
tim.plot_predvsref(model.validation, color="green")
print(model.nlv)

# Plotting 
plot_regressionvector(model, varnames= X_ac_vita.columns,title = "Regression vector of Vitmain A for accelerated shelf life, datset B",filename =  "accelerated/PLS/regressionvector_accelerated_Vitamin A_VS",bar=True, grid=True, figsize=(12, 10), rotation=45, sort = True)
pls_plot_batches_stages(model, X_ac_vita, "accelerated/PLS", target = "VitA_VS", pcx=1, pcy=2, mode="biplot")
pls_plot_batches_stages(model, X_ac_vita, "accelerated/PLS", target = "VitA_VS", pcx=1, pcy=2, mode= "scores")
pls_plot_batches_stages(model, X_ac_vita, "accelerated/PLS", target = "VitA_VS",pcx=1, pcy=2, mode= "loadings")

pls_plot_batches_stages(model, X_ac_vita, "accelerated/PLS", target = "VitA_VS", pcx=3, pcy=4, mode="biplot")
pls_plot_batches_stages(model, X_ac_vita, "accelerated/PLS", target = "VitA_VS", pcx=3, pcy=4, mode= "scores")
pls_plot_batches_stages(model, X_ac_vita, "accelerated/PLS", target = "VitA_VS",pcx=3, pcy=4, mode= "loadings")

del([model,X_ac_vita, Xtest_ac_vita, y_ac_vita, Ytest_ac_vita, var_selected])

#%% PLS + VS Protein normal and accelertated 

X, Xtest, y, Ytest = tt_split2(clean_4b_difnames,"Protein (N*6.25)" )

#  from Demo PCA PLS  file from Tim

# =================== normal shelf life 
# PLS ==================== 
model = tim.pls(X.to_numpy(), y.to_numpy(), xscale=2, yscale=1, nlv=20)
model = model.optimize(scheme='vblinds', k=5)
# Run the model on the training data to get the train accuracy.
model.calibration = tim.pls_prediction(model, X.to_numpy(), y.to_numpy())
# Run the model on the testing data to get the test accuracy.
model.validation = tim.pls_prediction(model, Xtest.to_numpy(), Ytest.to_numpy())
# Plot the accuracy of the model on the training and testing data.
tim.plot_predvsref(model.calibration, color="red")
tim.plot_predvsref(model.validation, color="green" )
print(model.nlv)
# Make some plots for the model.
plot_regressionvector(model, varnames= X.columns,title = "Regression vector of protein for normal shelf life, datset B",filename =  "normal/PLS/regressionvector_normal_protein",bar=True, grid=True, figsize=(12, 10), rotation=45, sort = True)
pls_plot_lv1_scores(model, X, target = "protein", output_folder= "normal/PLS")

# PLS with Variable selection =================
# Do the variable selection.
model = model.varselect(method=3)
model.calibration = tim.pls_prediction(model, X.iloc[:, model.varselection.selection].to_numpy(), y.to_numpy())
model.validation = tim.pls_prediction(model, Xtest.iloc[:, model.varselection.selection].to_numpy(), Ytest.to_numpy())
tim.plot_predvsref(model.calibration, color="red")
tim.plot_predvsref(model.validation, color="green")
print(model.nlv)
# Make some plots for the model.
plot_regressionvector(model, varnames= X.columns,title = "Regression vector of protein for normal shelf life, datset B",filename =  "normal/PLS/regressionvector_normal_proteinVS",bar=True, grid=True, figsize=(12, 10), rotation=45, sort = True)
pls_plot_batches_stages(model, X, "normal/PLS",  target = "proteinVS", pcx=1, pcy=2, mode="biplot")
pls_plot_batches_stages(model, X, "normal/PLS", target = "proteinVS", pcx=1, pcy=2, mode= "scores")
pls_plot_batches_stages(model, X, "normal/PLS", target = "proteinVS", pcx=1, pcy=2, mode= "loadings")


del([X, Xtest, y, Ytest])

# ============= accelerated shelf life 
X, Xtest, y, Ytest = tt_split2(clean_5b_difnames,"Protein (N*6.25)" )
# PLS 
model = tim.pls(X.to_numpy(), y.to_numpy(), xscale=2, yscale=1, nlv=20)
model = model.optimize(scheme='vblinds', k=5)
# Run the model on the training data to get the train accuracy.
model.calibration = tim.pls_prediction(model, X.to_numpy(), y.to_numpy())
# Run the model on the testing data to get the test accuracy.
model.validation = tim.pls_prediction(model, Xtest.to_numpy(), Ytest.to_numpy())
# Plot the accuracy of the model on the training and testing data.
tim.plot_predvsref(model.calibration, color="red")
tim.plot_predvsref(model.validation, color="green" )
print(model.nlv)
# Make some plots for the model.
plot_regressionvector(model, varnames= X.columns,title = "Regression vector of protein for accelerated shelf life, datset B",filename =  "accelerated/PLS/regressionvector_ac_protein",bar=True, grid=True, figsize=(12, 10), rotation=45, sort = True)
pls_plot_lv1_scores(model, X, target = "protein", output_folder= "normal/PLS")

# PLS with Variable selection =================
# Do the variable selection.
model = model.varselect(method=3)
model.calibration = tim.pls_prediction(model, X.iloc[:, model.varselection.selection].to_numpy(), y.to_numpy())
model.validation = tim.pls_prediction(model, Xtest.iloc[:, model.varselection.selection].to_numpy(), Ytest.to_numpy())
tim.plot_predvsref(model.calibration, color="red")
tim.plot_predvsref(model.validation, color="green")
print(model.nlv)
# Make some plots for the model.
plot_regressionvector(model, varnames= X.columns,title = "Regression vector of protein for accelerated shelf life, datset B",filename =  "normal/PLS/regressionvector_ac_proteinVS",bar=True, grid=True, figsize=(12, 10), rotation=45, sort = True)
pls_plot_batches_stages(model, X, "accelerated/PLS",  target = "proteinVS", pcx=1, pcy=2, mode="biplot")
pls_plot_batches_stages(model, X, "accelerated/PLS", target = "proteinVS", pcx=1, pcy=2, mode= "scores")
pls_plot_batches_stages(model, X, "accelerated/PLS", target = "proteinVS", pcx=1, pcy=2, mode= "loadings")


del([X, Xtest, y, Ytest])
