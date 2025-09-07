# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.2
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt

# %%
df = pd.read_csv('C:\\Personal\\Projects\\Datasets\\Titanic_Dataset\\titanic_dataset.csv')
df.head(10)

# %%
# Removed unwanted Features
# PassengerId, Their name, Ticket Number(ID), Embarked can be anywhere wouldn't be a problem
removed_features_df = df.drop(['PassengerId','Name','Ticket','Embarked'],axis='columns')
removed_features_df.head()

# %%
# Checking for missing values
removed_features_df.isnull().sum()

# %%
removed_features_df.shape

# %%
# As Cabin Feature was mostly empty, we can remove them
removed_features_df = removed_features_df.drop('Cabin',axis='columns')
removed_features_df.head()

# %%
# Taking average to fill the Null Values in Age,Fare Feature
fillna_age_fare_df = removed_features_df.copy()
fillna_age_fare_df.Age = fillna_age_fare_df.Age.fillna(fillna_age_fare_df.Age.mean())
fillna_age_fare_df.Fare = fillna_age_fare_df.Fare.fillna(fillna_age_fare_df.Fare.mean())
fillna_age_fare_df.head()

# %%
fillna_age_fare_df.isnull().sum()

# %%
# Applying One-Hot encoding on Sex
sex_dummies = pd.get_dummies(fillna_age_fare_df.Sex)
onehot_sex_df = pd.concat([fillna_age_fare_df,sex_dummies],axis=1)
onehot_sex_df.head()

# %%
# Remove Sex from the category
onehot_sex_df = onehot_sex_df.drop('Sex',axis='columns')
onehot_sex_df.head()

# %%
age = onehot_sex_df.Age
survived = onehot_sex_df.Survived
plt.figure(figsize=(8,8))
plt.scatter(age,survived,color='blue',marker='+',alpha=0.3)
plt.title('Analysis of Relation between Age and Survived')
plt.xlabel('Age')
plt.ylabel('Survived')
plt.show()

# %% [markdown]
# From the above graph, we can know that mostly the children below 15 (approx.) were less likely to survive.
# Also, the elder / older people also have less chance of survival. 

# %%
# Percentage of men and women survived
analysing_df = onehot_sex_df.copy()
survived_men = analysing_df[(analysing_df['male'] == True) & (analysing_df['Survived'] == 1)]
total_men = analysing_df[analysing_df['male'] == True]

survived_women = analysing_df[(analysing_df['female'] == True) & (analysing_df['Survived'] == 1)]
total_women = analysing_df[analysing_df['female'] == True]

print("Percent of Men Survived: " , len(survived_men)/len(total_men))
print("Percent of Women Survived: " , len(survived_women)/len(total_women))


# %% [markdown]
# From the above analysis, We come to know that all women survived and all the men died. 

# %%
def plot_histogram(feature,title,xlabel,ylabel,**feature_params):
    plt.hist(feature, **feature_params)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.show()


# %%
feature_params = {'bins':10, 'edgecolor':'black', 'color':'lightgreen'}
plot_histogram(analysing_df.Age,'Age Frequency','Age','Frequency',**feature_params)


# %%
sibsp = analysing_df[(analysing_df.Survived == 1)].SibSp

feature_params = {'edgecolor':'black', 'color':'lightblue'}
plot_histogram(sibsp,'Analysis on Number of Passengers survived based on Number of Siblings','Number of Siblings','Number of Passengers Survived',**feature_params)

# %% [markdown]
# From the above analysis, if the number of Siblings traveling with the passenger were high, the passenger is likely to be dead.

# %%
survived_parch = analysing_df[(analysing_df.Survived == 1)].Parch

feature_params = {'edgecolor':'black', 'color':'red'}
plot_histogram(survived_parch,'Analysis on Number of Passengers survived based on Number of Parent and Child','Number of Parents and Children','Number of Passengers Survived',**feature_params)

# %% [markdown]
# Here also the same case, more of Parents and Child travel with the passenger the more likely the passenger is to die.

# %%
fare_price = analysing_df.Fare
survived = analysing_df.Survived
plt.scatter(fare_price,survived,c='orange',marker = '^',s = 10)
plt.title('Fare Price vs Survived')
plt.xlabel('Fare Price')
plt.ylabel('Survived')
plt.show()

# %%
import seaborn as sns
corr = analysing_df.corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Matrix')
plt.show()

# %% [markdown]
# Apart from female, male features, other features weakly contribute to the Survived feature (Output).
# Before starting to train the model, the Age feature should be normalized.

# %%
final_data = analysing_df.copy()
from sklearn.preprocessing import MinMaxScaler
age_scaler = MinMaxScaler()
final_data.Age = age_scaler.fit_transform(final_data[['Age']])
print(final_data.Age)

# %%
# Splitting X and y data for training and testing 
X = final_data.drop(['Survived'],axis='columns')
y = final_data.Survived
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=20)

# %%
# Training the SVM model
from sklearn.svm import SVC
svm_model = SVC(kernel='linear')
svm_model.fit(X_train, y_train)

# %%
# Predicting the output for test data
y_pred = svm_model.predict(X_test)

# %%
# Evaluating the model performance
from sklearn.metrics import classification_report, confusion_matrix
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# %%
# Loading Random Forest Model
from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier(n_estimators=50, random_state=0)

# %%
# Train the model
rf_model.fit(X_train, y_train)

# %%
# Predict the test set
y_pred = rf_model.predict(X_test)

# %%
# Evaluate the model performance
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
print("Classification Report:\n", classification_report(y_test, y_pred))

# %%
# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

# %%
# Display confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=rf_model.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.show()

# %% [markdown]
# Both models predicted the test data accurately, even without modifying the default parameters.
