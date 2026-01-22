# -*- coding: utf-8 -*-
"""
Created on Thu Aug  7 15:37:05 2025

@author: KienzJ01

MSc Internship Johanna Kienzle at FC

Loading data and filtering the dataset
"""




import os 
import pandas as pd 
import matplotlib.pyplot as plt
import re 
import seaborn as sns
import matplotlib.cm as cm  #For colouring the graphs 
import matplotlib.colors as mcolors #for coloring the graphs
import numpy as np 

# Stats libraries 
from scipy.stats import ttest_ind, mannwhitneyu
import scipy.stats as stats

#Working directory 
os.chdir("C:/Users/KienzJ01/OneDrive - FrieslandCampina/Johanna's Internship/Data/DatasetA")

# ! Run script Functions_v4 first 
#%% load data 
in21 = pd.read_excel("315 Wageningen auto-export Innovation data_2021.xlsx")
in22 = pd.read_excel("315 Wageningen auto-export Innovation data_2022.xlsx")
in23 = pd.read_excel("315 Wageningen auto-export Innovation data_2023.xlsx") 
in24 = pd.read_excel("315 Wageningen auto-export Innovation data_2024.xlsx")

bei21 = pd.read_excel("314 Wageningen auto-export Beilen LCL data_2021.xlsx") 
bei22 = pd.read_excel("314 Wageningen auto-export Beilen LCL data_2022.xlsx") 
bei23 = pd.read_excel("314 Wageningen auto-export Beilen LCL data_2023.xlsx") 
bei24 = pd.read_excel("314 Wageningen auto-export Beilen LCL data_2024.xlsx")


#%% Filter Plannames 
IFT_names = ["IFT-AC/HA", "China - IFT", "IFT - FOF",'IFT-FOF', 
             "IFT-GUM", "IFT-IF", "MICRO IFT", "Micro IFT liquid"] #"SGL ad-hoc", "SGL" ]

#different formatting for plan names and also potentially for plan names 

def clean_string(s):
    return re.sub(r'\W+', '', str(s)).lower()  # \W+ removes all non-alphanumeric characters

cleaned_IFT_names = set(clean_string(name) for name in IFT_names )

in21_1 = in21[in21["Plan Name"].apply(lambda x: clean_string(x) in cleaned_IFT_names) ]
in22_1 = in22[in22["Plan Name"].apply(lambda x: clean_string(x) in cleaned_IFT_names) ]
in23_1 = in23[in23["Plan Name"].apply(lambda x: clean_string(x) in cleaned_IFT_names) ]
in24_1 = in24[in24["Plan Name"].apply(lambda x: clean_string(x) in cleaned_IFT_names) ]

#%% Filter Innovation data with function, very strict 
# !Run script Functions_v4 first 
in21_2 = extract_and_filter_batches(in21_1)  #filters the dataframe coompling strictly with China methods 
in21_2["dataset"] = "innovation_data_2021" #add source so later tracking might be easier  

in22_2 = extract_and_filter_batches(in22_1)
in22_2["dataset"] = "innovation_data_2022"

in23_2 = extract_and_filter_batches(in23_1)
in23_2["dataset"] = "innovation_data_2023"

in24_2 = extract_and_filter_batches(in24_1)
in24_2["dataset"] = "innovation_data_2024"

in_1 = pd.concat([in21_2, in22_2, in23_2, in24_2]) #combine these 
batches_in1  = pd.DataFrame(in_1["norm_batch"].dropna().unique()) #extract distinct norm_batches so this can be used to filter Beilen data 
batches_in1.to_excel("batches_in1.xlsx", index = False)

# count 
count_25_24 = len(in_1[(in_1["temp"] == 25) & (in_1["time"] == 24)])
count_37_6  = len(in_1[(in_1["temp"] == 37) & (in_1["time"] == 6)])

#%% Clean norm_batches 
# manually created a column 'bclean' which contains the cleaned batchcode 
batches_in1_cleaned = pd.read_excel("batches_in1_cleaned.xlsx")

# Create mapping from batchcodes to cleaned values
mapping = dict(zip(batches_in1_cleaned["batchcodes"], batches_in1_cleaned["bclean"]))

# Replace norm_batch in in_1 with clean batchcodes 
in_2 = in_1.copy()
in_2["norm_batch"] = in_2["norm_batch"].map(mapping)

#check
in_2["norm_batch"].value_counts()

#%% Extract relevant data from Beilen LCL data, combine with innovation data 

#add the column dataset to add tracing 
bei21['dataset'] = "beilen_LCL_data_2021"
bei22['dataset'] = "beilen_LCL_data_2022"
bei23['dataset'] = "beilen_LCL_data_2023"
bei24['dataset'] = "beilen_LCL_data_2024"

bei_1 = pd.concat([bei21, bei22, bei23, bei24], ignore_index=True) #combine beilen data 
bei_1["norm_batch"] = bei_1["Batch"].str.lower() #convert to lowercase 
batches_in2 = in_2["norm_batch"].dropna().unique() #list of norm_batches 

bei_2 = bei_1[bei_1["norm_batch"].isin(batches_in2)] #filter the entries 

# add temp and time columns 
bei_3 = bei_2.copy()
bei_3['temp'] = 8888
bei_3['time'] = 0 

# combine Beilen and innovation data 
df1 = pd.concat([bei_3, in_2])

#change the sample date
df1["Sample Date"] = df1["Sample Date"].dt.strftime("%Y-%m-%d")

#change column types 
df1['temp'] = pd.to_numeric(df1['temp'])
df1['time'] = pd.to_numeric(df1['time'])

#%% Merge with descriptions 

beilen_batches_description = pd.read_csv("C:/Users/KienzJ01/OneDrive - FrieslandCampina/Johanna's Internship/Data/Data/Beilen_batches.csv")

#making double sure that columns are aligned 
beilen_batches_description["Batch_lower"] = beilen_batches_description["batch"].str.lower()
df1["norm_batch_lower"] = df1["norm_batch"].str.lower()

# Merge on the aligned lowercase columns
df2 = df1.copy()
df2 = df1.merge(
    beilen_batches_description,
    left_on="norm_batch_lower",
    right_on="Batch_lower",
    how="left"
)

# Drop helper columns
df2 = df2.drop(columns=["norm_batch_lower", 'batch', "Batch_lower", 'datetime', 'material'])

#%% Get an overview of combined dataframe 

#summary of this 
summary_df2  = df2.groupby("norm_batch").agg({
    "temp": lambda x: sorted(set(x.dropna())),
    "time": lambda x: sorted(set(x.dropna())),
    "description" : lambda x: sorted(set(x.dropna())),
    "Sample Date" : lambda x: sorted(set(x.dropna())), 
    "Project #" : lambda x: sorted(set(x.dropna())), 
    "Plan Name" : lambda x: sorted(set(x.dropna())), 
    "Analyte": lambda x: sorted(set(x.dropna())),
}).rename(columns={"norm_batch": "row_count"})


outputfolder = 'intermediate_results'
os.makedirs(outputfolder, exist_ok=True)  # Create folder if it doesn't exist
filename = 'summary_df2.xlsx'
output_path = os.path.join(outputfolder, filename)
summary_df2.to_excel(output_path, index=True)

#%% Drop batches 
# Drop batches that are missing T0 data 
batches_todrop = batches_in1_cleaned.loc[batches_in1_cleaned["missing_T0"] == 1, "bclean"].unique()

# Drop matching rows
df3 = df2[~df2["norm_batch"].isin(batches_todrop)]

#summary of this 
summary_df3  = df3.groupby("norm_batch").agg({
    "temp": lambda x: sorted(set(x.dropna())),
    "time": lambda x: sorted(set(x.dropna())),
    "description" : lambda x: sorted(set(x.dropna())),
    "Sample Date" : lambda x: sorted(set(x.dropna())), 
    "Project #" : lambda x: sorted(set(x.dropna())), 
    "Plan Name" : lambda x: sorted(set(x.dropna())), 
    "Analyte": lambda x: sorted(set(x.dropna())),
}).rename(columns={"norm_batch": "row_count"})

filename = 'summary_df3.xlsx'
output_path = os.path.join(outputfolder, filename)
summary_df3.to_excel(output_path, index=True)

batches_df3 = df3['norm_batch'].dropna().unique()


#%% Export 
df3.to_excel("dataframes/df3.xlsx", index = False )
