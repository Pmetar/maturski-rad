import pandas as pd
import sqlite3

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# -----------------------------------
# POVEZIVANJE SA SQLITE BAZOM
# -----------------------------------

conn = sqlite3.connect("automobili.db")

# -----------------------------------
# UCITAVANJE PODATAKA IZ BAZE
# -----------------------------------

query = "SELECT * FROM automobili"

df = pd.read_sql(query, conn)

print("\nPODACI IZ BAZE:")
print(df.head())

# -----------------------------------
# OBRADA PODATAKA
# -----------------------------------

df = df.drop("id", axis=1)

# Pretvaranje tekstualnih podataka u brojeve
df_encoded = pd.get_dummies(df)

# -----------------------------------
# X i y
# -----------------------------------

y = df_encoded["cena"]

X = df_encoded.drop("cena", axis=1)

# -----------------------------------
# PODELA PODATAKA
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# MODEL
# -----------------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------------
# TEST MODELA
# -----------------------------------

predictions = model.predict(X_test)

error = mean_absolute_error(y_test, predictions)

print("\nProsecna greska modela:", round(error, 2), "evra")

# -----------------------------------
# UNOS NOVOG AUTOMOBILA
# -----------------------------------

print("\nUNESI PODATKE O AUTOMOBILU")

marka = input("Marka: ")
model_auta = input("Model: ")
godiste = int(input("Godiste: "))
kilometraza = int(input("Kilometraza: "))
gorivo = input("Gorivo: ")
kubikaza = float(input("Kubikaza: "))
snaga = int(input("Snaga: "))

# -----------------------------------
# PRAVLJENJE NOVOG AUTOMOBILA
# -----------------------------------

novi_auto = {
    "godiste": godiste,
    "kilometraza": kilometraza,
    "kubikaza": kubikaza,
    "snaga": snaga
}

# Dodavanje marke
novi_auto[f"marka_{marka}"] = 1

# Dodavanje modela
novi_auto[f"model_{model_auta}"] = 1

# Dodavanje goriva
novi_auto[f"gorivo_{gorivo}"] = 1

# Pretvaranje u DataFrame
novi_auto_df = pd.DataFrame([novi_auto])

# Dodavanje svih potrebnih kolona
novi_auto_df = novi_auto_df.reindex(columns=X.columns, fill_value=0)

# -----------------------------------
# PREDIKCIJA
# -----------------------------------

predikcija = model.predict(novi_auto_df)

print("\n-----------------------------------")
print("PREDVIDJENA CENA VOZILA:")
print(round(predikcija[0], 2), "evra")
print("-----------------------------------")

# -----------------------------------
# ZATVARANJE BAZE
# -----------------------------------

conn.close()