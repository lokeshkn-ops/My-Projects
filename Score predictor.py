# ---------------------------------Score Predictor ----------------------------
import pandas as pd 
import numpy as np 
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder , StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error,r2_score , root_mean_squared_error
from sklearn.ensemble import RandomForestRegressor

# loading the data ---
df = pd.read_excel('Exam_Score_Prediction.xls')


# Preprocessing -----
numeric_features = ['age','study_hours','class_attendance','sleep_hours']
categorical_features = ["gender", "course",'internet_access','sleep_quality','study_method','facility_rating','exam_difficulty']

preprocessor = ColumnTransformer(
    transformers = [
        ("num",StandardScaler(),numeric_features),
        ('cat',OneHotEncoder(sparse_output=False),categorical_features)
    ],remainder='drop'
)

pipes = Pipeline(
    steps=[
    ('preprocess',preprocessor),
    ('model',RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ))
    ]
    )

# feature and target ----->
X = df.drop(columns = ['student_id','exam_score'],axis=1)
y = df['exam_score']

# train , test , split ----> 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model training ------>
pipes.fit(X_train,y_train)

# Model Evalution -----> 
y_pred = pipes.predict(X_test)

print('r2 score :- ',r2_score(y_test,y_pred))
print('Mean absolute error  :- ',mean_absolute_error(y_test,y_pred))
print('Root mean absolute error :- ',root_mean_squared_error(y_test,y_pred))



# User Input Prediction ----->

print("\n--- Enter Student Details ---")

user_data = {
    "age": int(input("Age: ")),
    "study_hours": float(input("Study hours per day: ")),
    "class_attendance": float(input("Class attendance (%): ")),
    "sleep_hours": float(input("Sleep hours: ")),
    "gender": input("Gender (male/female/other): "),
    "course": input("Course (bca/b.sc/diploma): "),
    "internet_access": input("Internet access (yes/no): "),
    "sleep_quality": input("Sleep quality (poor/average/good): "),
    "study_method": input("Study method (self study/online videos/coaching): "),
    "facility_rating": input("Facility rating (low/medium/high): "),
    "exam_difficulty": input("Exam difficulty (easy/moderate/hard): ")
}

user_df = pd.DataFrame([user_data])

predicted_score = pipes.predict(user_df)

print("\n Predicted Exam Score:-", round(predicted_score[0], 2))