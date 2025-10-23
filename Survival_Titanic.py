# Model uses date to process and calculate your probability on whether you survive the titanic

# Import Modules
# train_test_split helps train and test the model
# GridSearchCV helps us measure how well the model is performing so we can use the best results to add to our model
from sklearn.model_selection import train_test_split, GridSearchCV
# Pre Processing helps clean the data for the model
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

import pandas as pd # To load data file and create a DataFrame
import numpy as np # Works with ML and DL; Helps the model understand the data better
import matplotlib.pyplot as plt # Data Visualization
import seaborn as sns

# PassengerId,Survived,Pclass,Name,Sex,Age,SibSp,Parch,Ticket,Fare,Cabin,Embarked
data = pd.read_csv("tested.csv")
data.info()
data.isnull().sum()


# Data cleaning AND Feature Engineering
def preprocess_data(df):
    df.drop(columns=["PassengerId","Name","Ticket","Cabin"],inplace=True)

    df['Embarked'].fillna("S",inplace=True)
    df.drop(columns=['Embarked'],inplace=True)

    # Convert Gender to numbers
    df["Sex"] = df['Sex'].map({'male':1,"female":0})


    # Feature Engineering
    df['FamilySize'] = (df["SibSp"])+ (df["Parch"]) 
    df["IsAlone"] = np.where(df["FamilySize"] == 0,1,0)
    df["FareBin"] = pd.qcut(df["Fare"],4,labels=False)
    df["AgeBin"] = pd.cut(df["Age"],bins=[0,12,20,40,60,np.inf],labels=False)
    
    return(df)


# Fill in missing ages
def fill_missing_ages(df):
    age_fill_map = {}
    for pclass in df['Pclass'].unique():
        if pclass not in age_fill_map:
            age_fill_map[pclass] = df[df['Pclass']] == pclass["Age"].median()

    df['Age'] = df.apply(lambda row: age_fill_map[row['Pclass']] if pd.isnull(row['Age']) else row["Age"],axis=1)

data = preprocess_data(data)

X = data.drop(columns=['Survived'])
y = data['Survived']
X = X.fillna(X.median(numeric_only=True))
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.25,random_state=42)


# ML Preprocessing

scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Hyperparameter Tuning - KNN
def tune_model(X_train,y_train):
    param_grid = {
        "n_neighbors":range(1,21),
        "metric": ["euclidean","manhattan","minkowski"],
        "weights": ["uniform","distance"]
    }

    model = KNeighborsClassifier()
    grid_search = GridSearchCV(model, param_grid,cv=5,n_jobs=1)
    grid_search.fit(X_train,y_train)
    return grid_search.best_estimator_


best_model = tune_model(X_train,y_train)

# Predictions and evaulate
def evaluate_model(model,X_test,y_test):
    prediction = model.predict(X_test)
    accuracy = accuracy_score(y_test,prediction)
    matrix = confusion_matrix(y_test,prediction)
    return accuracy, matrix

accuracy, matrix = evaluate_model(best_model,X_test,y_test)

print()
print(f"Accuracy: {accuracy*100:.2f}%")
print(f"Confusion Matrix:")
print(matrix)


# Plot

def plot_model(matrix):
    plt.figure(figsize=(10,7))
    sns.heatmap(matrix, annot=True,fmt='d',xticklabels=["Survived","Not Survived"], 
                yticklabels=["Not Survived","Survived"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Value")
    plt.ylabel("True Values")
    plt.show()

plot_model(matrix)
