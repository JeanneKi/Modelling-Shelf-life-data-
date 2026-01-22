# -*- coding: utf-8 -*-
"""
Created on Thu Aug 14 10:37:52 2025

@author: KienzJ01

Exploring Dataset  A 

Functions in script Functions_v5 
"""
# Make sure workind girectory is set

#%% Heatmaps before and after imputation 
# Normal 
plot_cor(df6b_3d_meanimp, "Normal/Exploration/heatmap_missing")
plot_cor(df6b_3d_pca, "Normal/Exploration/heatmap_mean")
plot_cor(df6b_3d, "Normal/Exploration/heatmap_pca")

# Accelerated 
plot_cor(df6b_ac4, "Accelerated/Exploration/heatmap_missing")
plot_cor(df6b_ac4_meanimp, "Accelerated/Exploration/heatmap_mean")
plot_cor(df6b_ac4_pca, "Accelerated/Exploration/heatmap_pca")
#%% Missings 
plot_cumulative_missing(df6b_3d,"Normal/Exploration", cutoff=0.8, axis='rows')
plot_cumulative_missing(df6b_3d,"Normal/Exploration" ,cutoff=0.8)

# easy visualization for missing values 
msno.matrix(df6b_3d, sparkline=False, figsize=(16,10), fontsize=11)
plt.savefig("Normal/Exploration/missing.png", dpi = 600)
plt.show()

# doing the same for accelerated shelf life 
plot_cumulative_missing(df6b_ac4, "accelerated/exploration", cutoff=0.8, axis='rows')
plot_cumulative_missing(dfb_ac4,"accelerated/exploration",  cutoff=0.8)

msno.matrix(df6b_ac4, sparkline=False, figsize=(16,10), fontsize=11)
plt.savefig("Accelerated/Exploration/missing.png", dpi = 600)
plt.show()

#%% Distributions 

# =========== Normal 
save_histograms(df6b_3d_meanimp, output_folder="Normal/Exploration/Histograms") 
save_combined_boxplot(df6b_3d_meanimp, output_folder="Normal/Exploration/Boxplots", filename="all_boxplots.png")
save_boxplots(df6b_3d_meanimp, output_folder="Normal/Exploration/Boxplots")


# =========== Accelerated 
save_histograms(df6b_ac4_meanimp, output_folder="Accelerated/Exploration/Histograms") 
save_combined_boxplot(df6b_ac4_meanimp, output_folder="Accelerated/Exploration/Boxplots", filename="all_boxplots.png")
save_boxplots(df6b_ac4_meanimp, output_folder="Accelerated/Exploration/Boxplots")

