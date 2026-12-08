"""Procedurally generated "worlds": a small shop database plus text/CSV/JSON files.

Each world has the same schema but different data, so the agent can only answer
a task by actually using its tools; the student cannot memorise answers.
Train and test tasks use different worlds.
"""
from __future__ import annotations

import json
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

CITIES = ["Pune", "Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Kolkata", "Jaipur"]
CATEGORIES = {
    "Electronics": ["Headphones", "Charger", "Speaker", "Keyboard", "Mouse", "Webcam"],
    "Books": ["Novel", "Cookbook", "Atlas", "Workbook", "Biography", "Comic"],
    "Clothing": ["T-Shirt", "Jacket", "Scarf", "Jeans", "Cap", "Hoodie"],
    "Home": ["Lamp", "Mug", "Cushion", "Clock", "Vase", "Kettle"],
    "Sports": ["Football", "Yoga Mat", "Racket", "Dumbbell", "Helmet", "Bottle"],
    "Toys": ["Puzzle", "Robot", "Kite", "Blocks", "Doll", "Yo-Yo"],
}
ADJECTIVES = ["Classic", "Smart", "Eco", "Ultra", "Mini", "Pro", "Lite", "Prime", "Nova", "Zen"]
FIRST = ["Aarav", "Diya", "Kabir", "Isha", "Rohan", "Meera", "Arjun", "Sara", "Vikram", "Anaya",
         "Neel", "Tara", "Dev", "Riya", "Karan", "Nisha", "Aditya", "Pooja", "Yash", "Zoya"]
LAST = ["Sharma", "Patel", "Iyer", "Khan", "Reddy", "Gupta", "Das", "Joshi", "Nair", "Mehta",
        "Kulkarni", "Singh", "Bose", "Rao", "Shah"]
DEPARTMENTS = ["Engineering", "Sales", "Marketing", "HR", "Finance"]
CODENAMES = ["Falcon", "Orchid", "Monsoon", "Granite", "Comet", "Saffron", "Lotus", "Tundra"]


def _unique_names(rng: random.Random, n: int) -> list[str]:
    names: set[str] = set()
    while len(names) < n:
        names.add(f"{rng.choice(FIRST)} {rng.choice(LAST)}")
    return sorted(names, key=lambda _: rng.random())


def build_world(world_dir: str | Path, seed: int) -> dict:
    """Create one world under world_dir and return its metadata (also saved as meta.json)."""
    rng = random.Random(seed)
    world_dir = Path(world_dir)
    files_dir = world_dir / "files"
    (files_dir / "notes").mkdir(parents=True, exist_ok=True)

    # --- products -------------------------------------------------------
    products = []
    used = set()
    pid = 1
    for cat, nouns in CATEGORIES.items():
        for _ in range(5):
            while True:
                name = f"{rng.choice(ADJECTIVES)} {rng.choice(nouns)}"
                if name not in used:
                    used.add(name)
                    break
            price = round(rng.uniform(5, 300) if cat != "Electronics" else rng.uniform(20, 600), 2)
            products.append((pid, name, cat, price))
            pid += 1

    # --- customers ------------------------------------------------------
    cust_names = _unique_names(rng, 40)
    customers = [(i + 1, n, rng.choice(CITIES)) for i, n in enumerate(cust_names)]

    # --- orders ---------------------------------------------------------
    start = date(2024, 1, 1)
    orders = []
    for oid in range(1, 301):
        c = rng.choice(customers)[0]
        p = rng.choice(products)[0]
        q = rng.randint(1, 5)
        d = start + timedelta(days=rng.randint(0, 365))
        orders.append((oid, c, p, q, d.isoformat()))

    db_path = world_dir / "shop.db"
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.executescript(
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
        CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id),
                             product_id INTEGER REFERENCES products(id), quantity INTEGER, order_date TEXT);
        """
    )
    con.executemany("INSERT INTO customers VALUES (?,?,?)", customers)
    con.executemany("INSERT INTO products VALUES (?,?,?,?)", products)
    con.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", orders)
    con.commit()
    con.close()

    # --- employees.csv --------------------------------------------------
    emp_names = _unique_names(rng, 30)
    employees = []
    for n in emp_names:
        dept = rng.choice(DEPARTMENTS)
        salary = rng.randrange(30000, 150001, 500)
        years = rng.randint(0, 15)
        employees.append((n, dept, salary, years))
    with open(files_dir / "employees.csv", "w", encoding="utf-8", newline="") as f:
        f.write("name,department,salary,years_at_company\n")
        for e in employees:
            f.write(f"{e[0]},{e[1]},{e[2]},{e[3]}\n")

    # --- inventory.json -------------------------------------------------
    inventory = {p[1]: rng.randint(0, 120) for p in products}
    with open(files_dir / "inventory.json", "w", encoding="utf-8") as f:
        json.dump(inventory, f, indent=2)

    # --- notes ----------------------------------------------------------
    promo_cat = rng.choice(list(CATEGORIES))
    discount = rng.choice([5, 10, 12, 15, 20, 25, 30])
    codename = rng.choice(CODENAMES)
    budget = rng.randrange(100000, 1000001, 5000)
    ship_cities = rng.sample(CITIES, 4)
    ship_fees = {c: rng.choice([40, 50, 60, 75, 80, 99, 120]) for c in ship_cities}
    gst_cat = rng.choice(list(CATEGORIES))
    gst = rng.choice([5, 12, 18, 28])

    notes = {
        "promotion.txt": f"Marketing update\n\nThe current promotion gives a discount of {discount}% on all "
                         f"{promo_cat} products. It runs until the end of the quarter.\n",
        "project.txt": f"Internal project memo\n\nProject codename: {codename}.\n"
                       f"Approved budget: {budget} INR.\nOwner: {rng.choice(emp_names)}.\n",
        "shipping.txt": "Logistics notes\n\n" + "".join(
            f"Shipping fee per order to {c} is {fee} INR.\n" for c, fee in ship_fees.items()),
        "tax.txt": f"Finance notes\n\nThe GST rate applied to {gst_cat} products is {gst}%.\n",
        "meeting.txt": "Weekly meeting\n\nAgenda: hiring, office move, quarterly review.\n"
                       "Nothing in this note is about prices.\n",
    }
    for fname, text in notes.items():
        (files_dir / "notes" / fname).write_text(text, encoding="utf-8")

    meta = {
        "seed": seed,
        "promo": {"category": promo_cat, "discount": discount},
        "project": {"codename": codename, "budget": budget},
        "shipping": ship_fees,
        "gst": {"category": gst_cat, "rate": gst},
        "employees": [list(e) for e in employees],
        "inventory": inventory,
    }
    with open(world_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def build_worlds(root: str | Path, n_worlds: int, base_seed: int) -> list[Path]:
    root = Path(root)
    dirs = []
    for k in range(n_worlds):
        d = root / f"world_{k:03d}"
        build_world(d, seed=base_seed * 1000 + k)
        dirs.append(d)
    return dirs
