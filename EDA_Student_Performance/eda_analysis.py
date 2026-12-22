# STEP 1: Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# STEP 2: Create charts folder

os.makedirs("charts", exist_ok=True)

# STEP 3: Load Dataset

df = pd.read_csv("StudentsPerformance.csv")

print("\n========== DATASET LOADED SUCCESSFULLY ==========")

# STEP 4: Understand Dataset

print("\nFirst 5 Records:")
print(df.head())

print("\nLast 5 Records:")
print(df.tail())

print("\nDataset Shape (Rows, Columns):")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# STEP 5: Data Quality Checking

print("\n========== DATA QUALITY ==========")

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nData Types:")
print(df.dtypes)

print("\nUnique Values:")
print(df.nunique())

# STEP 6: Ask Questions and Analyze Data

score_columns = [
    "math score",
    "reading score",
    "writing score"
]

print("\n========== SCORE ANALYSIS ==========")

# Average scores

average_scores = df[score_columns].mean()

print("\nAverage Scores:")
print(average_scores)

# Highest scores

print("\nHighest Scores:")
print(df[score_columns].max())

# Lowest scores

print("\nLowest Scores:")
print(df[score_columns].min())

# Median scores

print("\nMedian Scores:")
print(df[score_columns].median())

# Standard deviation

print("\nStandard Deviation:")
print(df[score_columns].std())

# Subject with highest average

print("\nSubject with Highest Average:")
print(average_scores.idxmax())

# Subject with lowest average

print("\nSubject with Lowest Average:")
print(average_scores.idxmin())


# STEP 7: Gender-wise Performance Analysis

print("\n========== GENDER ANALYSIS ==========")

gender_analysis = df.groupby("gender")[score_columns].mean()

print(gender_analysis)

gender_analysis.to_csv("gender_analysis.csv")


# STEP 8: Test Preparation Analysis

print("\n========== TEST PREPARATION ANALYSIS ==========")

preparation_analysis = df.groupby(
    "test preparation course"
)[score_columns].mean()

print(preparation_analysis)

preparation_analysis.to_csv("preparation_analysis.csv")


# STEP 9: Parental Education Analysis

print("\n========== PARENTAL EDUCATION ANALYSIS ==========")

parent_analysis = df.groupby(
    "parental level of education"
)[score_columns].mean()

print(parent_analysis)


# STEP 10: Correlation Analysis

print("\n========== CORRELATION ANALYSIS ==========")

correlation = df[score_columns].corr()

print(correlation)


# STEP 11: Outlier Detection using IQR

print("\n========== OUTLIER DETECTION ==========")

outlier_summary = {}

for column in score_columns:

    Q1 = df[column].quantile(0.25)

    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR

    upper_limit = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    ]

    outlier_summary[column] = len(outliers)

    print("\nSubject:", column)

    print("Lower Limit:", lower_limit)

    print("Upper Limit:", upper_limit)

    print("Number of Outliers:", len(outliers))


# STEP 12: Create Visualizations

print("\n========== CREATING CHARTS ==========")

sns.set_theme(style="whitegrid")


# Chart 1: Average Subject Scores

plt.figure(figsize=(8, 5))

average_scores.plot(kind="bar")

plt.title("Average Student Scores")

plt.xlabel("Subjects")

plt.ylabel("Average Marks")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig("charts/average_scores.png")

plt.show()


# Chart 2: Mathematics Score Distribution

plt.figure(figsize=(8, 5))

sns.histplot(df["math score"], bins=10, kde=True)

plt.title("Mathematics Score Distribution")

plt.xlabel("Math Score")

plt.ylabel("Number of Students")

plt.tight_layout()

plt.savefig("charts/math_distribution.png")

plt.show()


# Chart 3: Subject Score Comparison

plt.figure(figsize=(8, 5))

sns.boxplot(data=df[score_columns])

plt.title("Student Score Comparison")

plt.ylabel("Marks")

plt.tight_layout()

plt.savefig("charts/score_boxplot.png")

plt.show()


# Chart 4: Gender-wise Performance

plt.figure(figsize=(8, 5))

gender_analysis.plot(kind="bar")

plt.title("Gender-wise Average Performance")

plt.xlabel("Gender")

plt.ylabel("Average Marks")

plt.xticks(rotation=0)

plt.legend(title="Subjects")

plt.tight_layout()

plt.savefig("charts/gender_performance.png")

plt.show()


# Chart 5: Test Preparation Comparison

plt.figure(figsize=(8, 5))

preparation_analysis.plot(kind="bar")

plt.title("Test Preparation vs Student Performance")

plt.xlabel("Test Preparation Course")

plt.ylabel("Average Marks")

plt.xticks(rotation=0)

plt.legend(title="Subjects")

plt.tight_layout()

plt.savefig("charts/test_preparation.png")

plt.show()


# Chart 6: Correlation Heatmap

plt.figure(figsize=(7, 5))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Subject Score Correlation")

plt.tight_layout()

plt.savefig("charts/correlation_heatmap.png")

plt.show()


# STEP 13: Save Analysis Results

average_scores.to_csv("average_scores.csv")

correlation.to_csv("correlation_results.csv")

# Save complete dataset summary

summary = df[score_columns].describe()

summary.to_csv("statistical_summary.csv")


# STEP 14: Generate Findings

print("\n========== PROJECT FINDINGS ==========")

print("Total Students:", len(df))

print("Total Columns:", len(df.columns))

print("Total Missing Values:", df.isnull().sum().sum())

print("Total Duplicate Records:", df.duplicated().sum())

print("Highest Average Subject:", average_scores.idxmax())

print("Lowest Average Subject:", average_scores.idxmin())

print("\nAverage Subject Scores:")

print(average_scores)

print("\nGender-wise Analysis:")

print(gender_analysis)

print("\nTest Preparation Analysis:")

print(preparation_analysis)

print("\nOutlier Summary:")

print(outlier_summary)


# STEP 15: Project Completed

print("\n====================================")

print("EXPLORATORY DATA ANALYSIS COMPLETED!")

print("Check the charts folder for visualizations.")

print("Analysis CSV files have been saved.")

print("====================================")
