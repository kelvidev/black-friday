import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 4000

genders = rng.choice(["M", "F"], size=N)
occupations = rng.choice(
    ["student", "engineer", "teacher", "retired", "manager", "artist"], size=N)
cities = rng.choice(["A", "B", "C"], size=N)
quantity = rng.integers(1, 6, size=N)
discount = np.round(rng.uniform(0.0, 0.5, size=N), 2)

base = rng.uniform(20, 1000, size=N)
purchase = np.round(base * quantity * (1 - discount * 0.5), 2)

categories = []
for occ, p in zip(occupations, purchase):
    if occ == "student":
        c = rng.choice(["electronics", "games", "books"], p=[0.5, 0.35, 0.15])
    elif occ in ("engineer", "manager"):
        c = rng.choice(["electronics", "appliances", "fashion"], p=[0.55, 0.3, 0.15])
    elif occ == "retired":
        c = rng.choice(["appliances", "books", "groceries"], p=[0.45, 0.3, 0.25])
    elif occ == "artist":
        c = rng.choice(["fashion", "books", "electronics"], p=[0.5, 0.3, 0.2])
    else:
        c = rng.choice(["fashion", "groceries", "appliances"], p=[0.4, 0.35, 0.25])
    categories.append(c)

payments = []
for p in purchase:
    if p > 1500:
        m = rng.choice(["credit_card", "financing"], p=[0.6, 0.4])
    elif p > 400:
        m = rng.choice(["credit_card", "debit_card", "pix"], p=[0.5, 0.3, 0.2])
    else:
        m = rng.choice(["pix", "debit_card", "cash"], p=[0.45, 0.3, 0.25])
    payments.append(m)

age_groups = []
for occ in occupations:
    if occ == "student":
        a = rng.choice(["18-25", "26-35"], p=[0.7, 0.3])
    elif occ == "retired":
        a = rng.choice(["56-65", "65+"], p=[0.5, 0.5])
    elif occ in ("engineer", "artist"):
        a = rng.choice(["26-35", "36-45"], p=[0.55, 0.45])
    else:
        a = rng.choice(["36-45", "46-55"], p=[0.55, 0.45])
    age_groups.append(a)

df = pd.DataFrame({
    "transaction_id": np.arange(1, N + 1),
    "gender": genders,
    "occupation": occupations,
    "city_category": cities,
    "quantity": quantity,
    "discount": discount,
    "purchase_amount": purchase,
    "product_category": categories,
    "payment_method": payments,
    "age_group": age_groups,
})

df.to_csv("data/black_friday_sales.csv", index=False)
print("gerado:", df.shape)
print(df.head())
