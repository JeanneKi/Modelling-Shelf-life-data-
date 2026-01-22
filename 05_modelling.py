# -*- coding: utf-8 -*-
"""
Created on Mon Oct  6 16:36:20 2025

@author: KienzJ01

Modelling Dataset A 
- PCA for both accelerated and normak shelf life 
- PLS (Vitamin A and C) 
    train and test split 
    training and validation 
- RF (Vitamin A and C)
    train and test splot 
    training and validation 

Run script functions_v5 first 

"""
#%% Normal shelf life PCA 

output_folder = 'Normal/PCA'
os.makedirs(output_folder, exist_ok=True)

# Fitting PCA =====================
#drop temp from index 
df6b_3d_meanimp = df6b_3d_meanimp.droplevel("temp")

X_no = StandardScaler().fit_transform(df6b_3d_meanimp)
#Run PCA 
pca1 = PCA()
X_no2 = pca1.fit_transform(X_no)

# Visualization PCA ==================  
pca_vis(pca1, "", output_folder, n_toplot = 14 )

# score plot coloured by batch and stage 
pca_scores_plot_with_groupsA(X_no2, pca1, df6b_3d_meanimp, output_folder, figsize = (9,8))
pca_scores_plot_with_groupsA(X_no2, pca1, df6b_3d_meanimp, output_folder,pcx=1, pcy=2, figsize = (9,8))
pca_scores_plot_with_groupsA(X_no2, pca1, df6b_3d_meanimp, output_folder, pcx=2, pcy=3,figsize = (9,8))
pca_scores_plot_with_groupsA(X_no2, pca1, df6b_3d_meanimp, output_folder, pcx=3, pcy=4, figsize = (9,8))
pca_scores_plot_with_groupsA(X_no2, pca1, df6b_3d_meanimp, output_folder, pcx=5, pcy=6, figsize = (9,8))

#loading plot 
pca_loadings(pca1, df6b_3d_meanimp, output_folder)

#Biplot 

# default (PC1 vs PC2)
pca_biplot(df6b_3d_meanimp,output_folder, pcx=2, pcy=3, scale_loadings = 17)

#%% PCA accelerated shelf life 
output_folder_ac = 'accelerated/PCA'
os.makedirs(output_folder_ac, exist_ok=True)
#scale the data  
X_ac = StandardScaler().fit_transform(df6b_ac4_meanimp)
#Run PCA 
pca = PCA()
X_ac2 = pca.fit_transform(X_ac) #sample coordinated in PC space 

print(abs(pca.components_)) #hape n_components, n_features 

# Visualization ================
output_folder_ac = "Accelerated/PCA"
os.makedirs(output_folder_ac, exist_ok=True)

pca_vis(pca, '', output_folder_ac,n_toplot = 14)


df6b_ac4_meanimp2 = df6b_ac4_meanimp.droplevel("temp")
print(df6b_ac4_meanimp2.index)

#can only be run if PCA is run beforehand 
pca_scores_plot_with_groupsA(X_ac2, pca, df6b_ac4_meanimp2, output_folder_ac, figsize = (9,8))
pca_scores_plot_with_groupsA(X_ac2, pca, df6b_ac4_meanimp2, output_folder_ac, pcx=2, pcy=3, figsize = (9,8))
pca_scores_plot_with_groupsA(X_ac2, pca, df6b_ac4_meanimp2, output_folder_ac, pcx=3, pcy=4, figsize = (9,8))
pca_scores_plot_with_groupsA(X_ac2, pca, df6b_ac4_meanimp2, output_folder_ac, pcx=4, pcy=5, figsize = (9,8))

#loading plot 
pca_loadings(pca, df6b_ac4_meanimp2, output_folder_ac)


#Biplot 
# df6b_5c has index like "batch1_stageA"
pca_biplot(df6b_ac4_meanimp2,output_folder_ac, scale_loadings= 10)

#%% Normal Shelf life PLS + VS Vitamin C
#create outputfolder for results 
folder_pls = "Normal/PLS"
os.makedirs(folder_pls, exist_ok=True)

# Split the data 
X, Xtest, y, Ytest = tt_split2(df6b_3d_meanimp,"Vitamin C mg/kg_24" )

# Prepare data, select outcome and scale 
# X = clean_4c.drop(columns=["Vitamin C_24"])
# y = clean_4c["Vitamin C_24"]
# print(y.std())
scaler = StandardScaler()
X2 = scaler.fit_transform(X)
Xtest2 = scaler.fit_transform(Xtest)

# Test this with number of components in the train set. 
# For this calculate the metrics for the range of components. 
r2s = []
mses = []
rpds = []
xticks  = np.arange(1, 21)
for n_comp in xticks :
    y_cv, r2, mse, rpd = optimise_pls_cv(X2, y, n_comp)
    r2s.append(r2)
    mses.append(mse)
    rpds.append(rpd)
    
# Plot the different metrics 
plot_metrics(mses, 'MSE', 'min', folder_pls, "vitC")
plot_metrics(rpds, 'RPD', 'max', folder_pls, "vitC")
plot_metrics(r2s, 'R2', 'max', folder_pls, "vitC")


# From the plots decide optimal number PC 

# Assess final model on the test set 
# Run this with optimal n_factors and plot true vs pred 
pls_evaluate(X2, y, Xtest2, Ytest, 1, folder_pls, "VitC")

# clear workspace 
del([X2, y, Xtest2, Ytest,r2s, mses,rpds, xticks])
#%% PLS +VS Vitamin C normal shelf life using Tims code 
import offermanspcapls as tim 
# Split the data  
# This is the same way it is split for my code. 
# This way we can use the same test set for the RF 
X, Xtest, y, Ytest = tt_split2(df6b_3d_meanimp,"Vitamin C mg/kg_24" )

#  from Demo PCA PLS  file from Tim

# PLS ==================== 
# Initizlie model, using autoscaling on X and (only) mean-centering on Y.
# Considering 20 latent variables at maximum.
model = tim.pls(X.to_numpy(), y.to_numpy(), xscale=2, yscale=1, nlv=20)

# Optimze number of latent variables using a 5-fold Venetian Blinds cross-
# validation. Note that for this training set, the data is still sorted on
# increasing Y, so this internal resampling is essentially the cross-validation
# equivalent of what is used for the independent test set separation.
model = model.optimize(scheme='vblinds', k=2)

# Run the model on the training data to get the train accuracy.
model.calibration = tim.pls_prediction(model, X.to_numpy(), y.to_numpy())

# Run the model on the testing data to get the test accuracy.
model.validation = tim.pls_prediction(model, Xtest.to_numpy(), Ytest.to_numpy())

# Plot the accuracy of the model on the training and testing data.
tim.plot_predvsref(model.calibration, color="red")

tim.plot_predvsref(model.validation, color="green")
#plt.savefig("normal/PLS/VitC_validation_tim")

# Make some plots for the model.
# This does not work. I guess this is because one component was selected 
# tim.plot_scores(model, components=[1, 2], groups=Ctrain, grid=True)
# tim.plot_biplot(model, components=[1, 2], groups=Ctrain, loadlines=False, varnames=Xtrain.columns, grid=True)
# tim.plot_regressionvector(model, varnames=Xtrain.columns)

#del(model)
# PLS with Variable selection =================
# Do the variable selection.
model = model.varselect(method=3)

# The following is mostly the same as above, but we only use the variables selected.
model.calibration = tim.pls_prediction(model, X.iloc[:, model.varselection.selection].to_numpy(), y.to_numpy())
model.validation = tim.pls_prediction(model, Xtest.iloc[:, model.varselection.selection].to_numpy(), Ytest.to_numpy())
tim.plot_predvsref(model.calibration, color="red")
tim.plot_predvsref(model.validation, color="green")

tim.plot_scores(model, components=[1, 2], grid=True)
tim.plot_biplot(model, components=[1, 2], loadlines=False, varnames=X.iloc[:, model.varselection.selection].columns, grid=True)
# Which variables are selected 
var_selected = model.varselection.selection

print(df6b_3d_meanimp.columns[var_selected])

#clear workspace 
#del([X, Xtest, y, Ytest, model])

#%% Random Forest Vitamin C normal shelf life 

# Fit a random forest on normal shelf life data to predict Vitamin C 
# Code from Tim, only slightly changed because code was combined in a function

#create output folder 
folder_rf = "Normal/RandomForest"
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
X, Xtest, y, Ytest = tt_split2(df6b_3d_meanimp,"Vitamin C mg/kg_24" )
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
rf_results(y, Ytest, X, Xtest, model, folder_rf, "VitC")

# Clear workspace 
#del([model,X, Xtest, y, Ytest ])
