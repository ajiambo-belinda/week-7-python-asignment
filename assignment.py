# Task: Load and Explore the Dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load Iris dataset from sklearn and convert to DataFrame
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# Display first few rows
print("First 5 rows:")
print(df.head())

# Dataset structure and missing values
print("\nData Types:\n", df.dtypes)
print("\nMissing values (per column):")
print(df.isnull().sum())

# Clean dataset: no missing values in iris dataset, but example code to fill/drop
# If there were missing values, either fill or drop like this:
# df = df.fillna(method='ffill')  # example fill forward
# df = df.dropna()  # or drop rows with missing values

# Task 2: Basic Data Analysis
print("\nBasic statistics for numerical columns:")
print(df.describe())

# Group by species and calculate mean sepal length
print("\nMean sepal length by species:")
grouped = df.groupby('species')['sepal length (cm)'].mean()
print(grouped)

# Patterns/interesting facts 
print("\nSpecies with largest average sepal length:")
print(grouped.idxmax(), grouped.max())

# Task 3: Data Visualization

# Set seaborn style
sns.set(style="whitegrid")

# 1. Line chart (Iris dataset has no time-series, so we'll plot mean sepal length trend by species index)
plt.figure(figsize=(8,4))
mean_by_species = df.groupby('species')['sepal length (cm)'].mean()
mean_by_species.plot(kind='line')
plt.title("Mean Sepal Length by Species")
plt.xlabel("Species")
plt.ylabel("Mean Sepal Length (cm)")
plt.xticks(rotation=45)
plt.show()

# 2. Bar chart (average petal length per species)
plt.figure(figsize=(8,4))
sns.barplot(x='species', y='petal length (cm)', data=df)
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram of sepal width distribution
plt.figure(figsize=(8,4))
plt.hist(df['sepal width (cm)'], bins=15, color='skyblue', edgecolor='black')
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot: sepal length vs petal length
plt.figure(figsize=(8,6))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df)
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title='Species')
plt.show()

# Exception handling example: loading CSV (if dataset file)
try:
    df_csv = pd.read_csv('your_dataset.csv')
except FileNotFoundError:
    print("CSV file not found. Please check the path and try again.")
except pd.errors.EmptyDataError:
    print("CSV file is empty.")
except Exception as e:
    print("An error occurred loading the CSV file:", e)
