"""Procedural multi-step task generator with programmatically computed ground truth.

Each template inspects a world's DB/files directly to compute the gold answer, so every
teacher trajectory can be verified automatically (no LLM judge needed).

CLI:  python -m agentforge.tasks.generator --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
import statistics
from collections import Counter
from pathlib import Path

from agentforge.config import load_config, write_jsonl
from agentforge.tasks.world import CATEGORIES, CITIES, DEPARTMENTS, build_worlds

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def _q(world: Path, sql: str, params=()) -> list[tuple]:
    con = sqlite3.connect(world / "shop.db")
    try:
        return con.execute(sql, params).fetchall()
    finally:
        con.close()


def _meta(world: Path) -> dict:
    return json.loads((world / "meta.json").read_text(encoding="utf-8"))


# Each template: (rng, world) -> dict(question, answer, answer_type, tools) or None if not applicable.

def t_city_revenue(rng, w):
    city = rng.choice(CITIES)
    (rev,), = _q(w, """SELECT COALESCE(SUM(p.price*o.quantity),0) FROM orders o
                       JOIN customers c ON c.id=o.customer_id JOIN products p ON p.id=o.product_id
                       WHERE c.city=?""", (city,))
    return dict(question=f"What is the total revenue (price x quantity) from all orders placed by customers "
                         f"based in {city}? Round to 2 decimal places.",
                answer=round(rev, 2), answer_type="number", tools=["sql_query"])


def t_month_orders_city(rng, w):
    city, m = rng.choice(CITIES), rng.randint(1, 12)
    (n,), = _q(w, """SELECT COUNT(*) FROM orders o JOIN customers c ON c.id=o.customer_id
                     WHERE c.city=? AND strftime('%m', o.order_date)=?""", (city, f"{m:02d}"))
    return dict(question=f"How many orders were placed in {MONTHS[m-1]} 2024 by customers from {city}?",
                answer=n, answer_type="number", tools=["sql_query"])


def t_category_avg_price_top_units(rng, w):
    rows = _q(w, """SELECT p.category, SUM(o.quantity) u FROM orders o JOIN products p ON p.id=o.product_id
                    GROUP BY p.category ORDER BY u DESC""")
    if len(rows) > 1 and rows[0][1] == rows[1][1]:
        return None  # ambiguous tie
    cat = rows[0][0]
    (avg,), = _q(w, "SELECT AVG(price) FROM products WHERE category=?", (cat,))
    return dict(question="Find the product category with the most units sold in total, then report the average "
                         "listed price of the products in that category. Round to 2 decimal places.",
                answer=round(avg, 2), answer_type="number", tools=["sql_query"])


def t_dept_median_salary(rng, w):
    dept = rng.choice(DEPARTMENTS)
    sal = [e[2] for e in _meta(w)["employees"] if e[1] == dept]
    if not sal:
        return None
    return dict(question=f"Using the file employees.csv, what is the median salary of employees in the "
                         f"{dept} department?",
                answer=round(statistics.median(sal), 2), answer_type="number", tools=["read_file", "python"])


def t_dept_above_avg_order(rng, w):
    dept = rng.choice(DEPARTMENTS)
    (aov,), = _q(w, "SELECT AVG(p.price*o.quantity) FROM orders o JOIN products p ON p.id=o.product_id")
    # Salary is monthly-ish units; compare against 100x the average order value to keep counts non-trivial.
    thr = aov * 100
    n = sum(1 for e in _meta(w)["employees"] if e[1] == dept and e[2] > thr)
    return dict(question=f"Compute the average order value (price x quantity) across all orders in the database. "
                         f"How many employees in the {dept} department (employees.csv) have a salary greater "
                         f"than 100 times that average order value?",
                answer=n, answer_type="number", tools=["sql_query", "read_file", "python"])


def t_discount_revenue(rng, w):
    promo = _meta(w)["promo"]
    (rev,), = _q(w, """SELECT COALESCE(SUM(p.price*o.quantity),0) FROM orders o JOIN products p
                       ON p.id=o.product_id WHERE p.category=?""", (promo["category"],))
    return dict(question="One of the notes describes a promotion on a product category. If that discount had "
                         "been applied to every past order in the promoted category, what would the total revenue "
                         "of that category have been? Round to 2 decimal places.",
                answer=round(rev * (1 - promo["discount"] / 100), 2), answer_type="number",
                tools=["search_files", "read_file", "sql_query", "calculator"])


def t_top_customer_city(rng, w):
    city = rng.choice(CITIES)
    rows = _q(w, """SELECT c.name, SUM(p.price*o.quantity) s FROM orders o JOIN customers c ON c.id=o.customer_id
                    JOIN products p ON p.id=o.product_id WHERE c.city=? GROUP BY c.id ORDER BY s DESC""", (city,))
    if not rows or (len(rows) > 1 and abs(rows[0][1] - rows[1][1]) < 1e-6):
        return None
    return dict(question=f"Which customer from {city} has spent the most money in total (price x quantity)? "
                         f"Answer with the customer's full name.",
                answer=rows[0][0], answer_type="string", tools=["sql_query"])


def t_stock_value(rng, w):
    cat = rng.choice(list(CATEGORIES))
    inv = _meta(w)["inventory"]
    rows = _q(w, "SELECT name, price FROM products WHERE category=?", (cat,))
    val = sum(inv.get(n, 0) * p for n, p in rows)
    return dict(question=f"inventory.json lists the units in stock for each product name. What is the total value "
                         f"of the stock (units x price) of all {cat} products? Round to 2 decimal places.",
                answer=round(val, 2), answer_type="number", tools=["read_file", "sql_query", "python"])


def t_prime_per_customer(rng, w):
    n = rng.randrange(50, 3001, 10)
    s = sum(i for i in range(2, n) if all(i % d for d in range(2, int(math.isqrt(i)) + 1)))
    (k,), = _q(w, "SELECT COUNT(DISTINCT customer_id) FROM orders")
    return dict(question=f"Compute the sum of all prime numbers below {n}, then divide it by the number of "
                         f"distinct customers who have placed at least one order. Round to 2 decimal places.",
                answer=round(s / k, 2), answer_type="number", tools=["python", "sql_query"])


def t_shipping_total(rng, w):
    fees = _meta(w)["shipping"]
    city = rng.choice(list(fees))
    (n,), = _q(w, """SELECT COUNT(*) FROM orders o JOIN customers c ON c.id=o.customer_id WHERE c.city=?""", (city,))
    return dict(question=f"The logistics notes give a shipping fee per order for some cities. What is the total "
                         f"shipping cost of all orders placed by customers from {city}?",
                answer=n * fees[city], answer_type="number",
                tools=["search_files", "read_file", "sql_query", "calculator"])


def t_gst_on_top_product(rng, w):
    g = _meta(w)["gst"]
    rows = _q(w, "SELECT name, price FROM products WHERE category=? ORDER BY price DESC", (g["category"],))
    if len(rows) > 1 and rows[0][1] == rows[1][1]:
        return None
    return dict(question="The finance notes give a GST rate for one product category. What is the price including "
                         "GST of the most expensive product in that category? Round to 2 decimal places.",
                answer=round(rows[0][1] * (1 + g["rate"] / 100), 2), answer_type="number",
                tools=["search_files", "read_file", "sql_query", "calculator"])


TEMPLATES = {
    "city_revenue": t_city_revenue,
    "month_orders_city": t_month_orders_city,
    "category_avg_price_top_units": t_category_avg_price_top_units,
    "dept_median_salary": t_dept_median_salary,
    "dept_above_avg_order": t_dept_above_avg_order,
    "discount_revenue": t_discount_revenue,
    "top_customer_city": t_top_customer_city,
    "stock_value": t_stock_value,
    "prime_per_customer": t_prime_per_customer,
    "shipping_total": t_shipping_total,
    "gst_on_top_product": t_gst_on_top_product,
}


def generate_tasks(worlds: list[Path], n_tasks: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    per_world = max(1, math.ceil(n_tasks / len(worlds)))
    names = list(TEMPLATES)
    tasks = []
    for w in worlds:
        seen = set()
        attempts = 0
        while len([t for t in tasks if t["world"] == w.name]) < per_world and attempts < per_world * 20:
            attempts += 1
            name = names[attempts % len(names)] if attempts <= len(names) else rng.choice(names)
            t = TEMPLATES[name](rng, w)
            if t is None or t["question"] in seen:
                continue
            seen.add(t["question"])
            tasks.append({"id": f"{w.name}-{len(seen):03d}", "world": w.name, "template": name, **t})
    return tasks[:n_tasks] if len(tasks) > n_tasks else tasks


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate worlds and train/test tasks.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-worlds", type=int, default=25)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    tc = cfg["tasks"]

    worlds = build_worlds(cfg["paths"]["world_dir"], args.n_worlds, cfg["seed"])
    n_test_worlds = max(1, round(len(worlds) * tc["test_fraction"]))
    train_w, test_w = worlds[:-n_test_worlds], worlds[-n_test_worlds:]

    n_train = round(tc["n_tasks"] * (1 - tc["test_fraction"]))
    train = generate_tasks(train_w, n_train, cfg["seed"])
    test = generate_tasks(test_w, tc["n_tasks"] - n_train, cfg["seed"] + 1)

    hold = set(tc.get("holdout_templates") or [])
    train = [t for t in train if t["template"] not in hold]

    out = Path(cfg["paths"]["tasks_dir"])
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "test.jsonl", test)
    print(f"worlds: {len(train_w)} train / {len(test_w)} test")
    print(f"tasks:  {len(train)} train / {len(test)} test -> {out}")
    print("templates (train):", dict(Counter(t["template"] for t in train)))


if __name__ == "__main__":
    main()
