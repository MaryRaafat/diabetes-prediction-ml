import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Step 1: Data Cleaning and Preprocessing
print("Loading the Diabetes Dataset...\n")
data = pd.read_csv('G:\\مارى\\diabetes_binary_health_indicators_BRFSS2015.csv')
print("Dataset loaded successfully.")
print("Preview of the data:\n", data.head())
data.info()


print("______________________________________________________________________________________________________________")

# Checking for missing values
print("Checking for missing values:\n")
print(data.isnull().sum())
print(f"Total missing values: {data.isnull().sum().sum()}")

# Since no missing values were found, no further cleaning needed.
print("No missing values found.\n")
print("______________________________________________________________________________________________________________")

# Step 2: Exploratory Data Analysis (EDA)

# Summary statistics
print("Summary statistics of the dataset:\n")
print(data.describe())
print("______________________________________________________________________________________________________________")

# Plotting correlation heatmap
plt.figure(figsize=(10,20))
sns.heatmap(data.corr(), annot=True , linewidth=10 )
plt.title('Correlation Heatmap')
plt.show()
print("Correlation Heatmap created successfully.")
print("______________________________________________________________________________________________________________")

# Plotting the distribution of diabetes cases
sns.countplot(x='Diabetes_binary', data=data )
plt.title('Diabetes Cases Distribution')
plt.show()
print("Distribution plot for Diabetes Cases created successfully.")
print("______________________________________________________________________________________________________________")

# Plotting the distribution of BMI
sns.histplot(data['BMI'], kde=True)
plt.title('BMI Distribution')
plt.show()
print("BMI Distribution plot created successfully.")
print("______________________________________________________________________________________________________________")

# Step 3:create model
print("Preparing data for modeling...\n")
X = data.drop('Diabetes_binary', axis=1)
y = data['Diabetes_binary']

# Splitting the dataset into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Data split into training and testing sets successfully.")
print("______________________________________________________________________________________________________________")

# Building and training the Random Forest model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
print("Random Forest model trained successfully.")
print("______________________________________________________________________________________________________________")

# Making predictions
y_pred = model.predict(X_test)
print("Predictions made successfully:\n")
print("______________________________________________________________________________________________________________")

# Evaluating model performance
print("Model Evaluation:\n")
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy Score:\n", accuracy_score(y_test, y_pred))
print("______________________________________________________________________________________________________________")

print("Congratulations! The Diabetes Data Analysis Project has been successfully completed.")
