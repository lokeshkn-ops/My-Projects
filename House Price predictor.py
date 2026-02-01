# -------- House Price Predicting model
import pandas as pd 
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import  mean_absolute_error,root_mean_squared_error, r2_score

# ---------------- Dataset ----------------
df = pd.read_excel('Housing.xlsx')

#----------Feature and target_-------
x = df.drop(columns=['price','stories'],axis=1)
y = df['price']

# -------- data splitting----
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

#------------ preproccesing--------
cat_features = ['mainroad','guestroom','basement','hotwaterheating','airconditioning','prefarea','furnishingstatus']
num_feature = ['area','bedrooms','bathrooms','parking']

preprocessor = ColumnTransformer(
    transformers = [
        ('num',StandardScaler(),num_feature),
        ('cat',OneHotEncoder(sparse_output=False),cat_features)
    ],remainder='drop'
)

pipes = Pipeline(
    steps=[
        ('preproccesing',preprocessor),
        ('model',RandomForestRegressor(
            random_state = 100,
            n_estimators= 100,
            max_depth=10,
            min_samples_split=5
        ))
    ]
)

#------------ taining and predicting-----
pipes.fit(x_train,y_train)

y_pred = pipes.predict(x_test)

#----------- model evalution 
print(" Model Evalution Report ")
print('r2 score :- ',r2_score(y_test,y_pred))
print('Mean absolute error  :- ',mean_absolute_error(y_test,y_pred))
print('Root mean absolute error :- ',root_mean_squared_error(y_test,y_pred))

# --------user inputs
print("\nEnter Following details :-")
user_data = { 
    'area': int(input('Enter Area of Your House :- ')), 
    'bedrooms': int(input('Enter No of bedroom in Your House :- ')),
    'bathrooms':int(input('Enter no of bathrooms in Your House :- ')), 
    'mainroad':input("Does your house is near Mainroad (yes/no):- "),
    'guestroom': input("Does your house have gauestroom (yes/no):- "),
    'basement': input("Does your house have Basement (yes/no):- "), 
    'hotwaterheating': input("Does your house have hot water heating system (yes/no):- "),
    'airconditioning': input("Does your house have air conditioning system (yes/no):- "),
    'parking': int(input('Enter no of parkings of Your House :- ')), 
    'prefarea':input("Does your house have preface area (yes/no):- ") , 
    'furnishingstatus': input("Enter condition of your house (unfurnished/semi-furnished/furnished):-")  
}
df_user = pd.DataFrame([user_data])

predicted_price = pipes.predict(df_user)

print(f"Based on your Information Predicted Price of your house is {np.round(predicted_price[0],0)}")