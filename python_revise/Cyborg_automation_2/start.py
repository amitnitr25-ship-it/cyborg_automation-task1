from sklearn.linear_model import LogisticRegression
import pandas as pd
from sklearn.datasets import fetch_california_housing, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# Load data
housing_data = fetch_california_housing(as_frame=True) #as_frame is require,else it will make it into an array,with it,it is converted to panda dataframe
cancer_data = load_breast_cancer(as_frame=True) 
#Phase 1
X_housing = housing_data.data
y_housing = housing_data.target

X_cancer = cancer_data.data
y_cancer = cancer_data.target
print("\n----------------housing_data---------------.")
print("--- California Housing Feature Summary ---")
print(housing_data.frame.head()) #it will give the first 5 rows of the data
print(housing_data.target.head()) #it will give the first 5 rows of the dependent data
print(housing_data.data.head()) #it will give the first 5 rows of the independent data
# print(housing_data.DESCR) 
print(X_housing.describe().T[['mean', 'std', 'min', 'max']]) 
#.describe is require to get insights of statistics,it gives count,mean,std,max,min,25%,50%,75%,but with .T you have transposed the table and asked only for those values

print("\n----------------cancer_data---------------.")
print("------Breast cancer Data Features Summary------\n")
print(cancer_data.frame.head()) 
print(cancer_data.target.head()) 
print(cancer_data.data.head())
# print(cancer_data.DESCR) 
# cancer_data.frame.info()
print(X_cancer.describe().T[['mean', 'std', 'min', 'max']]) 
#splitting
# For California Housing
X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(
    X_housing, y_housing, test_size=0.2, random_state=42
)

# For Breast Cancer
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_cancer, y_cancer, test_size=0.2, random_state=42
)

#scaling
scaler_h = StandardScaler().set_output(transform="pandas")  #scaler_h is an object which has methods to perform scaling
scaler_c=StandardScaler().set_output(transform="pandas")
# Now X_train_h_scaled and X_test_h_scaled will remain as Pandas DataFrames bcz,we have used transform="pandas" in the scaler object,so it will return the output in pandas dataframe format,if we dont use it then it will return the output in numpy array format
X_train_h_scaled = scaler_h.fit_transform(X_train_h)  #X_train_h_scaled is a sclaed copy of X_train_h 
X_test_h_scaled = scaler_h.transform(X_test_h) #X_test_h_scaled is a sclaed copy of X_test_h 
print("-----------------------------------breast cancer-------------------------------------\n") 
X_train_c_scaled = scaler_c.fit_transform(X_train_c) 
X_test_c_scaled = scaler_c.transform(X_test_c)
print("--- Phase 2: Regression Fundamentals ---\n")
medinc_index=X_train_h_scaled.columns.get_loc('MedInc') #we are getting the index of medinc because we applied the transform="pandas" in the scaler object,so it is still in pandas dataframe and we can get the index of the column
simple_regressionX_test_h_scaled=X_test_h_scaled.iloc[:, medinc_index].to_frame() #we are taking only the medinc column and converting it to a dataframe using to_frame() method
simple_regressionX_train_h_scaled=X_train_h_scaled.iloc[:, medinc_index].to_frame() #we are taking only the medinc column and converting it to a dataframe using to_frame() method
simple_model = LinearRegression() #creating an object of linear regression model
simple_model.fit(simple_regressionX_train_h_scaled, y_train_h) #fitting the model with the training data
y_pred_simple = simple_model.predict(simple_regressionX_test_h_scaled) #predicting the values
print(y_pred_simple) #printing the predicted values

print("Simple Regression Model Performance:")
mae = mean_absolute_error(y_test_h, y_pred_simple)
mse = mean_squared_error(y_test_h, y_pred_simple)
r2 = r2_score(y_test_h, y_pred_simple)
print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")
print(f"R2 Score: {r2:.4f}")
print("-----------------------------------Multi_model--------------------------------------\n")
multi_model = LinearRegression()
multi_model.fit(X_train_h_scaled, y_train_h) 
y_pred_multi = multi_model.predict(X_test_h_scaled)
print(f"Multi Regression Model Performance:{y_pred_multi}")    
print("-----------------logistic regression-----------------------------\n")
logisic_model=LogisticRegression()
logisic_model.fit(X_train_c_scaled,y_train_c)
y_pred_logisic=logisic_model.predict(X_test_c_scaled)
print(y_pred_logisic)
