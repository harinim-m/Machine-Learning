import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, LabelEncoder

df = pd.DataFrame({
    'age': [25, None, 40, 35, None],
    'income': [30000, 45000, None, 80000, 52000],
    'city': ['Chennai', 'Mumbai', None, 'Chennai', 'Delhi'],
    'size': ['S', 'L', 'M', 'S', 'L']})
df['bought'] = ['No', 'Yes', 'No', 'Yes', 'Yes']   # sample target
print(df)

# 1. SimpleImputer
data = df.copy()
data[['age']] = SimpleImputer(strategy='median').fit_transform(data[['age']])
city = data[['city']].astype(object).where(data[['city']].notna(), np.nan)
data['city'] = SimpleImputer(strategy='most_frequent').fit_transform(city).ravel()
print(data)

# 2. KNNImputer, compared with median
num = ['age', 'income']
knn = pd.DataFrame(KNNImputer(n_neighbors=2).fit_transform(df[num]), columns=num)
med = pd.DataFrame(SimpleImputer(strategy='median').fit_transform(df[num]), columns=num)
print(pd.concat([med.add_suffix('_median'), knn.add_suffix('_knn')], axis=1))
# Median gives every gap the same value; KNN uses similar rows.

data[['income']] = SimpleImputer(strategy='median').fit_transform(data[['income']])
print(data)

# 3. OneHotEncoder for city
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
city_df = pd.DataFrame(ohe.fit_transform(data[['city']]),
                       columns=ohe.get_feature_names_out(['city']), index=data.index)
data = pd.concat([data.drop(columns='city'), city_df], axis=1)
print(data)

# 4. OrdinalEncoder for size (S < M < L)
data[['size']] = OrdinalEncoder(categories=[['S', 'M', 'L']]).fit_transform(data[['size']])
print(data)

# 5. LabelEncoder for the target only.
# Not for input features: it orders alphabetically (L, M, S), implies a false
# order for cities, and accepts only one column.
data['bought'] = LabelEncoder().fit_transform(data['bought'])

print("\nFinal encoded DataFrame:")
print(data.to_string())