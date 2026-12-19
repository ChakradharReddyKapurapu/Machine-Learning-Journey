import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
file_path = "Datasets/demographics.csv"

main_data=pd.read_csv(file_path)
print(main_data.head())

valid_blood_type_list = ['A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-']
blood_type_categories = pd.DataFrame({'blood_type': valid_blood_type_list})

print(blood_type_categories)

unique_blood_types_main = set(main_data['blood_type'])

valid_blood_types_set = set(blood_type_categories['blood_type'])  

bogus_blood_types = unique_blood_types_main.difference(valid_blood_types_set)

print(bogus_blood_types)

bogus_records_index = main_data['blood_type'].isin(bogus_blood_types)

without_bogus_records = main_data[~bogus_records_index].copy()

print(without_bogus_records['blood_type'].unique())

print(main_data['marriage_status'].unique())
inconsistent_data = main_data.copy()
inconsistent_data['marriage_status'] = inconsistent_data['marriage_status'].str.lower()
inconsistent_data['marriage_status'].unique()
inconsistent_data['marriage_status'] = inconsistent_data['marriage_status'].str.strip()

inconsistent_data['marriage_status'].unique()

print(f"Max income - {main_data['income'].max()}, Min income - {main_data['income'].min()}")
