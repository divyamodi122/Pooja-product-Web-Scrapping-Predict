
import pandas as pd
from bs4 import BeautifulSoup
import time
import requests
from pymongo import MongoClient

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score



# AMAZON URLS - web scrapping

urls = {
    "agarbatti": "https://www.amazon.in/s?k=agarbatti",
    "dhoop": "https://www.amazon.in/s?k=dhoop",
    "camphor": "https://www.amazon.in/s?k=camphor",
    "diya": "https://www.amazon.in/s?k=diya",
    "pooja samagri": "https://www.amazon.in/s?k=pooja+samagri"
}

headers = {
    "User-Agent": "Mozilla/5.0"
}

data = []


# SCRAPING DATA

for category, url in urls.items():
    print("Scraping:", category)
    response = requests.get(url, headers=headers)
    soup = BeautifulSoup(response.text, "lxml")

    products = soup.find_all("div", {"data-component-type": "s-search-result"})

    for item in products:
        name = item.h2.text.strip() if item.h2 else None

        price = item.find("span", class_="a-price-whole")
        price = price.text.replace(",", "") if price else None

        rating = item.find("span", class_="a-icon-alt")
        rating = rating.text.split()[0] if rating else None

        reviews = item.find("span", class_="a-size-base")
        reviews = reviews.text.replace(",", "") if reviews else "0"

        data.append([name, category, price, rating, reviews])

    time.sleep(2)


# CREATE DATAFRAME
df = pd.DataFrame(
    data,
    columns=["product_name", "category", "price", "rating", "reviews"]
)

df.to_csv("pooja_products_amazon.csv", index=False)
print("✅ CSV Created")


# DATA CLEANING
df['reviews'] = pd.to_numeric(df['reviews'], errors='coerce').fillna(0)
df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
df['rating'] = df['rating'].fillna(df['rating'].mean())
df['price'] = pd.to_numeric(df['price'], errors='coerce')
df = df.dropna(subset=['price'])


# FEATURE ENGINEERING
df['demand_score'] = df['rating'] * df['reviews']

le = LabelEncoder()
df['category_encoded'] = le.fit_transform(df['category'])


median_price = df['price'].median()
df['high_price'] = df['price'].apply(lambda x: 1 if x > median_price else 0)

X = df[['price', 'rating', 'category_encoded']]
y = df['high_price']


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    shuffle=True
)


models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42
    ),
    "Logistic Regression": LogisticRegression(max_iter=500)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"\n--- {name} ---")
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
    print("F1 Score:", round(f1_score(y_test, y_pred), 3))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


# FINAL PREDICTION-

df['predicted_high_price'] = models['Random Forest'].predict(X)

df.to_csv("pooja_products_predictions.csv", index=False)
print("✅ Predictions saved")


# MONGODB CONNECTION
#LOCAL MongoDB
#client = MongoClient("mongodb://localhost:27017/")

#ATLAS MongoDB-
client = MongoClient(
    "mongodb+srv://divya123:Q1234567@cluster1.zmryj9s.mongodb.net/?appName=Cluster1"
)

db = client["pooja_db"]
collection = db["amazon_products"]



records = df.to_dict(orient="records")
collection.insert_many(records)

print("Data successfully inserted into MongoDB")