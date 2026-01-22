# -*- coding: utf-8 -*-
"""
Created on Mon Aug 11 11:12:56 2025

@author: KienzJ01

Data cleaning to create datset A 
- including adjusting units and analytes 
Averaging over repeated measurements


"""

#need to run libraries and working directory first 



#%% Dropping rows 

df4 = df3.copy()
# Drop rows that where Final status is "Cancelled + Restest"
df4 = df4[df4['Final'] != 'Canceled + Retest']

# Drop rows where Status Result is Canceled 
df4 = df4[df4['Status Result'] != 'Cancelled']
#check
print(df4['Status Result'].value_counts())

#Drop rows where Test Name is Scorched part China 
print(df4['Test Name'].value_counts())

testnames_todrop = ['zz DO NOT USE Ash TGA', 'Scorched part China', 'zz DO NOT USE MBA folate', 'tpc 30°C-1', 'Scorched prt']
df4 = df4[~df4['Test Name'].isin(testnames_todrop)]

methods_todrop = ['FLMV0267', # Bifi, 
                  'FLmV0268', # Bifi,
                  'FLMV0212', #Cronobacter 
                  'FLMV0064', #S.aur
                  'FLMV0004', #coli cnt 1 
                  'FLMV0044', #salm. enr25 
                  'FLCV0179' #Scorched prt, 
                  'FLMV0001', # tpc 30C 1 
                  'ICP-OES prep'] #Preparation (homogenity)

df4 = df4[~df4['Method'].isin(methods_todrop)]

# Check
print(df4['Method'].value_counts())

# drop tests
summary_df4 = df4.groupby("Method").agg({
    "Test Name": lambda x: sorted(set(x.dropna())),
    "Analyte": lambda x: sorted(set(x.dropna())),
}).rename(columns={"norm_batch": "row_count"})


#%% Clean values 
df5 = df4.copy()
#Rename % of fat, %of total FA to %tfa 
df5["Units"] = df5["Units"].replace({
    "% of fat": "%tfa",
    "%of total FA": "%tfa"
})

# Normalize Units: lowercase + strip surrounding spaces
df5["Units"] = df5["Units"].str.lower().str.strip()

# Rename different units for for FA profile 
df5["Units"] = df5["Units"].replace({
    "% of fat": "%tfa",
    "%of total fa": "%tfa", 
    "% of total fa": "%tfa"
})


#Drop rows with ND 
df5 = df5[(df5['Final'] != 'nd') & (df5['Final'] !='ND')] 

#Rows with nd or ND, Convert to 0.000111 
#df5['Final'] = df5['Final'].replace(['nd', 'ND'], 0.000111)


# Identify rows that start with '<'
# These values can not be converted to numeric, so they need to be replaced with something numeric 
mask_smallerthan = df5['Final'].astype(str).str.startswith('<')

# Clean and convert the values, then subtract 0.000001
df5.loc[mask_smallerthan, 'Final'] = (
    df5.loc[mask_smallerthan, 'Final']
    .str.replace('<', '', regex=False)
    .str.replace(',', '.', regex=False)
    .astype(float)
    - 0.000001
)
#check
print(df5['Final'].value_counts())

#Convert the column Final to numeric 
df5['Final'] = pd.to_numeric(df5['Final'], errors='coerce')

#%% Exploring Units 
print(df5['Units'].value_counts())

summary_df5 = df5.groupby("Units").agg({
    "Test Name": lambda x: sorted(set(x.dropna())),
    "Method": lambda x: sorted(set(x.dropna())),
}).rename(columns={"Units": "test_names"})

summary_df5  = df5.groupby("norm_batch").agg({
    "description" : lambda x: sorted(set(x.dropna())),    
}).rename(columns={"norm_batch": "row_count"})

#create folder
output_folder = 'summaries'
os.makedirs(output_folder, exist_ok=True)

#save
summary_df5.to_excel("summaries/df5.xlsx", index= True)
#%% Merge with description

# this is an excel file where product batch was manually added 
#df5_productbatches = pd.read_excel("intermediate_results/df5_produchtbatches.xlsx")
df5_productbatches = pd.read_excel("df5_produchtbatches.xlsx")
df5_productbatches.drop("description", axis =1 )

# merge these on norm_batch to averge over the results later
df6 = pd.merge(df5, df5_productbatches, on = 'norm_batch')


summary_df6 = df6.groupby("Analyte").agg({
    "Units": lambda x: sorted(set(x.dropna())),
    "Method": lambda x: sorted(set(x.dropna())),
}).rename(columns={"Units": "test_names"})


summary_df5.to_excel("summaries/summary_df5.xlsx")

#%% Aligning units and analyte names 
#based on findings of previous section 
df6b = df6.copy()

mask_e = (df6b["Analyte"] == "Vitamin E quick") & (df6b["Units"] == "iu/kg") & (df6b["Method"] == 'FLCV5350')
df6b.loc[mask_e, "Final"] = df6b.loc[mask_e, "Final"] / 10 / 1.49
df6b.loc[mask_e, "Units"] = "mg/100g"
df6b.loc[mask_e, "Analyte"] = "Vitamin E"

# Vitamin A 
mask_a = (df6b["Analyte"] == "Vitamin A quick") & (df6b["Units"] == " iu/g") & (df6b["Method"] == 'FLCV5350')
df6b.loc[mask_a, "Final"] = (df6b.loc[mask_a, "Final"]) / 0.0333 
df6b.loc[mask_a, "Units"] = "µg/100 g"
df6b.loc[mask_a, "Analyte"] = "Vitamin A"

summary_df6d = df6b.groupby("Analyte").agg({
    "Units": lambda x: sorted(set(x.dropna()))
}).rename(columns={"Units": "test_names"})

# Convert microgram/kg → milligram/kg for Sn
mask = (df6b["Analyte"] == "Sn") & (df6b["Units"] == "µg/kg") # 1 mg = 1000 micrograms, so  divide by 1000
df6b.loc[mask, "Final"] = df6b.loc[mask, "Final"] / 1000 # Update Units column to reflect new unit
df6b.loc[mask, "Units"] = "mg/kg" #replace Sn mg/kg to Sn
df6b["Analyte"] = df6b["Analyte"].replace({"Sn": "Sn mg/kg"})

# Align units for Na mg/kg 
mask_Na = (df6b["Analyte"] == "Na mg/kg") 
df6b.loc[mask_Na, "Final"] = df6b.loc[mask_Na, "Final"] * 0.0001 # Na mg/kg *0.0001 = Na% 
df6b.loc[mask_Na, "Units"] = "%" # Update Units column to reflect new unit
df6b.loc[mask_Na, "Analyte"] = "Na %"

# Align units for P mg/kg 
mask_P = (df6b["Analyte"] == "P mg/kg") 
df6b.loc[mask_P, "Final"] = df6b.loc[mask_P, "Final"] * 0.0001 # Na mg/kg *0.0001 = Na% 
df6b.loc[mask_P, "Units"] = "%" # Update Units column to reflect new unit
df6b.loc[mask_P, "Analyte"] = "P %"

# change all K to % 
mask_K = (df6b["Analyte"] == "K mg/kg") 
df6b.loc[mask_K, "Final"] = df6b.loc[mask_K, "Final"] * 0.0001 # K mg/kg *0.0001 = K % 
df6b.loc[mask_K, "Units"] = "%" # Update Units column to reflect new unit
df6b.loc[mask_K, "Analyte"] = "K %"

#drop results of Ca % 
df6b = df6b.loc[df6b["Analyte"] != "Ca %"]

# Unify all units for Ash measurement 
df6b.loc[df6b['Analyte'] == 'Ash', 'Unit'] = '%'
# Rename units of ash 
df6b.loc[df6b['Analyte'] == 'Ash 525°C', 'Units'] = '%'

# Rename Lactose 0aq % to Lactose 0aq 
df6b.loc[df6b['Analyte'] == 'Lactose 0aq %', 'Analyte'] = 'Lactose 0aq'

#Choline 
mask_ch = (df6b["Analyte"] == "Choline OH mg/100g") & (df6b["Units"] == "mg/100g")
df6b.loc[mask_ch, "Final"] = df6b.loc[mask_ch, "Final"] * 100 # 1 mg/kg = 10 mg/100 g , so  multiply by 10
df6b.loc[mask_ch, "Units"] = "mg/kg" # Update Units column to reflect new unit

mask_ch2 = (df6b["Analyte"] == "Choline mg/100g") & (df6b["Units"] == "mg/100g")
df6b.loc[mask_ch2, "Final"] = df6b.loc[mask_ch2, "Final"] * 100
df6b.loc[mask_ch2, "Units"] = "mg/kg"

df6b["Analyte"] = df6b["Analyte"].replace({ #replace the names 
    "Choline OH mg/100g": "Choline OH", 
    "Choline mg/100g": "Choline"})

#Aflatoxin
mask_ppt = df6b["Units"] == "ppt"
df6b.loc[mask_ppt, "Final"] = df6b.loc[mask_ppt, "Final"] * 0.001
df6b.loc[mask_ppt, "Analyte"] = "Aflatoxin M1 µg/kg"
df6b.loc[mask_ppt, "Units"] = "µg/kg"

# Carnitine free 
mask_carnitine = df6b["Analyte"] == "Carnitine free mg/100g"
df6b.loc[mask_carnitine, "Final"] = df6b.loc[mask_carnitine, "Final"] * 10 # 1 mg/100g are 10 mg/kg 
df6b.loc[mask_carnitine, "Units"] = "mg/kg"
df6b.loc[mask_carnitine, "Analyte"] = "Carnitine free"

summary_df6b = df6b.groupby("Units").agg({
    "Test Name": lambda x: sorted(set(x.dropna())),
    "Method": lambda x: sorted(set(x.dropna())),
}).rename(columns={"Units": "test_names"})
#%% change fatty acids from g/100 g to %tfa
# List of fatty acids to convert
fattyacids_change = [
    "C12:0 (g/100 g)",
    "C14:0 (g/100 g)",
    "C18:2w6cis (LA) (g/100 g)"]

keys = ["norm_batch", "time", "temp"]

# 1) Get % Fat for each (batch, time, temp)
fat_mask = df6b["Analyte"] == "Fat"
fat_pct = df6b.loc[fat_mask, keys + ["Final"]].rename(columns={"Final": "fat_pct"})

# 2) Rows to convert (only from the list & correct units)
fa_mask = df6b["Analyte"].isin(fattyacids_change) 

fa_rows = df6b.loc[fa_mask, keys + ["Analyte", "Units", "Final"]].copy()
fa_rows["__idx"] = fa_rows.index  # keep track of original index

# 3) Merge with % Fat values
m = fa_rows.merge(fat_pct, on=keys, how="left")
valid = m["fat_pct"].notna()

# 4) Write back converted values 
# only 95%of fat are fatty acids 
df6b.loc[m.loc[valid, "__idx"], "Final"] = (
    m.loc[valid, "Final"] / (m.loc[valid, "fat_pct"]*0.95) * 100).values
df6b.loc[m.loc[valid, "__idx"], "Units"] = "%tfa" #updating the units worked 

summary_df6b = df6b.groupby("Analyte").agg({
    "Units": lambda x: sorted(set(x.dropna()))
}).rename(columns={"Units": "test_names"})

# !Check first with summary_df6b if this was sucessful! 
# Rename the analytes 
df6b["Analyte"] = df6b["Analyte"].replace({
    "C12:0 (g/100 g)": "C12:0",
    "C14:0 (g/100 g)": "C14:0",
    "C18:2w6cis (LA) (g/100 g)" : "C18:2w6cis (LA)" })

#%% Check fatty acids 

df6b_units = df6b.copy()
df6b_units = df6b_units[["product_batch", 'Sample Date', "Analyte", "Final", "time", "temp", "Units", ]]

fa_doubleunits   =  ["C12:0" ,'C12:0 (g/100 g)', 'C14:0', 'C14:0 (g/100 g)'] #only batches 10w041p_ are in g/100 g. The rest is in %tfa
df6_fa = df6b_units[df6b_units['Analyte'].isin(fa_doubleunits)]
df6_Fat = df6b_units[df6b_units["Analyte"] == "Fat"]

fa_doubleunits   =  ["C12:0" ,'C12:0 (g/100 g)', 'C14:0', 'C14:0 (g/100 g)'] #only batches 10w041p_ are in g/100 g. The rest is in %tfa
df6b_fa = df6b_units[df6b_units['Analyte'].isin(fa_doubleunits)]
df6b_Fat = df6b_units[df6b_units["Analyte"] == "Fat"]
#%% change fatty acids from mg/100g to %tfa 

fattyacid_change2   = ["C18:3w3cis (ALA) (mg/100 g)",
                       "C18:2w6cis (LA) (mg/100 g)",
                    "C20:4w6cis (ARA) (mg/100 g)", 
                    "C20:5w3cis (EPA) (mg/100 g)", 
                    "C22:6w3cis (DHA) (mg/100 g)"]  


keys = ["norm_batch", "time", "temp"]

# 1) Get % Fat for each (batch, time, temp)
fat_mask = df6b["Analyte"] == "Fat"
fat_pct = df6b.loc[fat_mask, keys + ["Final"]].rename(columns={"Final": "fat_pct"})

# 2) Rows to convert 
fa_mask = df6b["Analyte"].isin(fattyacid_change2) 
fa_rows = df6b.loc[fa_mask, keys + ["Analyte", "Units", "Final"]].copy()
fa_rows["__idx"] = fa_rows.index  # keep track of original index

# 3) Merge with % Fat values
m = fa_rows.merge(fat_pct, on=keys, how="left")
valid = m["fat_pct"].notna()

# 4) Write back converted values
df6b.loc[m.loc[valid, "__idx"], "Final"] = (
    (m.loc[valid, "Final"] / m.loc[valid, "fat_pct"]) * 0.1).values #need to convert to gram first 
df6b.loc[m.loc[valid, "__idx"], "Units"] = "%tfa" # this works 

summary_df6b = df6b.groupby("Analyte").agg({
    "Units": lambda x: sorted(set(x.dropna()))
}).rename(columns={"Units": "test_names"})

# ! Check with summary_6b if this was sucessful 
df6b["Analyte"] = df6b["Analyte"].replace({
   "C18:3w3cis (ALA) (mg/100 g)" : "C18:3w3cis (ALA)",
                       "C20:4w6cis (ARA) (mg/100 g)" : "C20:4w6cis (ARA)", 
                       "C20:5w3cis (EPA) (mg/100 g)" : "C20:5w3cis (EPA)", 
                       "C22:6w3cis (DHA) (mg/100 g)" : "C22:6w3cis (DHA)" })

#%% Export intermediate 
df5.to_excel("dataframes/df5.xlsx", index = False)
df6.to_excel("dataframes/df6.xlsx", index = False)
df6b.to_excel("dataframes/df6b.xlsx", index = False)


#%% Create final dataframe normal shelf life 
df6b_1 = df6b.copy() 
#keep only T0 and 25 degrees 
df6b_1 = df6b_1[df6b_1["temp"] != 37]

# Finding analytes that have relevant time points 
valid_analytes = df6b_1[df6b_1["time"] == 0]["Analyte"].unique()
df6b_1 = df6b_1[df6b_1["Analyte"].isin(valid_analytes)]
#keep those with measurements at T24 
valid_analytes2 = df6b_1.loc[df6b_1["time"] == 24, "Analyte"].unique()
# Filter the dataframe
df6b_1 = df6b_1[df6b_1["Analyte"].isin(valid_analytes2)]
# Keep only measurements at T0 and T6 
df6b_2 = df6b_1[df6b_1["time"].isin([0, 24])]
print(df6b_2["Analyte"].value_counts())


# average, normalize and pivot to wide format 
df6b_3 = average_productbatchA(df6b_2)   # -> used later for imputation and so on
df6b_3a = normalize_by_time0A(df6b_3) # Normalize 
df6b_3b = pivot_to_wide(df6b_3a) # Pivot

#set index
df6b_3c = df6b_3b.set_index(['product_batch','temp',"stage"])
#drop values above 2 (remove outliers)
df6b_3c = df6b_3c.mask(df6b_3c > 2)

#drop columns with more than 50% missing data
df6b_3d = df6b_3c.loc[:, df6b_3c.isnull().mean() <= 0.5] #this is the version to impute
df6b_3d.to_excel("dataframes/df6b_3d.xlsx")
#%% Create final dataframe accelerated shelf life 

df6b_ac = df6b.copy() 
#keep only T0 and 25 degrees 
df6b_ac = df6b_ac[df6b_ac["temp"] != 25]

# Analytes with T0 data 
valid_analytes_ac = df6b_ac[df6b_ac["time"] == 0]["Analyte"].unique()
df6b_ac = df6b_ac[df6b_ac["Analyte"].isin(valid_analytes_ac)]

#keep those with measurements at T6
valid_analytes2_ac = df6b_ac.loc[df6b_ac["time"] == 6, "Analyte"].unique()
df6b_ac = df6b_ac[df6b_ac["Analyte"].isin(valid_analytes2_ac)]

# Keep only measurements at T0 and T6 
df6b_ac = df6b_ac[df6b_ac["time"].isin([0, 6])]

# average, normalize and pivot to wide format 
df6b_ac2_a = average_productbatchA(df6b_ac)
df6b_ac2 = normalize_by_time0A(df6b_ac2_a) # Normalize 
df6b_ac2 = pivot_to_wide(df6b_ac2) # Pivot

#these two have a lot of missings 
df6b_ac2 = df6b_ac2[~df6b_ac2["product_batch"].isin(["107vst_3", "107x3k8_3"])]

#set index 
df6b_ac3 = df6b_ac2.set_index(['product_batch','temp','stage'])
#drop values above 2 (remove outliers)
df6b_ac3 = df6b_ac3.mask(df6b_ac3 > 2)

#drop columns with more than 50% missing data
df6b_ac4 = df6b_ac3.loc[:, df6b_ac3.isnull().mean() <= 0.5]  #this is the version to impute 

#%% Export 
df6b_3d.to_excel("dataframes/df6b_3d.xlsx", index = False)
df6b_ac4.to_excel("dataframes/df6b_ac4.xlsx", index = False)



