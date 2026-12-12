"""Generate synthetic customer data for segmentation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
import yaml
from typing import Optional


def generate_customer_data(config_path: Optional[str] = None, n_customers: int = 10000, seed: int = 42) -> pd.DataFrame:
    """
    Generate realistic synthetic customer data.
    
    Features:
    - Demographics: age, gender, income, location, family_size
    - RFM: recency, frequency, monetary, avg_order_value
    - Behavioral: categories_purchased, email engagement, app usage, support tickets
    - Derived: CLV, churn_risk, loyalty_tier
    """
    rng = np.random.default_rng(seed)
    
    # Load config if provided
    config = {}
    if config_path:
        with open(config_path) as f:
            config = yaml.safe_load(f)
    
    data_gen = config.get('data_generation', {})
    
    n = n_customers
    
    # Demographics
    age_range = data_gen.get('demographics', {}).get('age_range', [18, 75])
    age = rng.normal(40, 14, n).clip(age_range[0], age_range[1]).astype(int)
    
    income_range = data_gen.get('demographics', {}).get('income_range', [20000, 200000])
    # Income correlates with age (roughly)
    base_income = rng.lognormal(10.5, 0.5, n)
    income = (base_income * (1 + (age - 18) / 57 * 0.5)).clip(income_range[0], income_range[1]).astype(int)
    
    locations = data_gen.get('demographics', {}).get('locations', ["North", "South", "East", "West", "Central"])
    location = rng.choice(locations, n, p=[0.25, 0.2, 0.2, 0.2, 0.15])
    
    genders = data_gen.get('demographics', {}).get('genders', ["M", "F", "Other"])
    gender = rng.choice(genders, n, p=[0.48, 0.48, 0.04])
    
    family_size = rng.poisson(1.5, n).clip(0, 6).astype(int)
    # Adjust for age
    family_size = np.where(age < 25, np.minimum(family_size, 1), family_size)
    family_size = np.where(age > 60, np.minimum(family_size, 2), family_size)
    
    # Customer ID
    customer_id = [f"CUST-{i:06d}" for i in range(1, n + 1)]
    
    # RFM - generate from latent "engagement" factor
    engagement = rng.beta(2, 5, n)  # Most customers low engagement
    loyalty = rng.beta(3, 3, n)    # Loyalty factor
    
    # Recency (days since last purchase)
    # High engagement -> low recency
    max_recency = 730
    recency_days = (max_recency * (1 - engagement) * rng.uniform(0.5, 1.5, n)).clip(0, max_recency).astype(int)
    
    # Frequency (total orders)
    max_orders = data_gen.get('behavioral', {}).get('max_orders_per_customer', 50)
    frequency = (engagement * loyalty * max_orders * rng.gamma(2, 1, n)).clip(1, max_orders).astype(int)
    
    # Monetary (total spend)
    max_order_value = data_gen.get('behavioral', {}).get('max_order_value', 5000)
    # Income influences spend capacity
    income_factor = (income - income_range[0]) / (income_range[1] - income_range[0])
    monetary = (engagement * income_factor * max_order_value * frequency * rng.lognormal(0, 0.5, n)).clip(10, max_order_value * frequency).astype(float)
    
    # Average order value
    avg_order_value = monetary / frequency
    
    # Categories purchased
    categories_list = data_gen.get('behavioral', {}).get('categories', 
        ["Electronics", "Fashion", "Home", "Beauty", "Sports", "Books", "Grocery", "Toys"])
    n_categories = len(categories_list)
    categories_count = rng.poisson(2 + engagement * 3, n).clip(1, n_categories).astype(int)
    
    # Email engagement
    max_opens = data_gen.get('engagement', {}).get('max_email_opens', 200)
    email_opens = (engagement * max_opens * rng.poisson(5, n)).clip(0, max_opens).astype(int)
    email_sent = np.maximum(email_opens + rng.poisson(10, n), email_opens + 1)
    email_open_rate = email_opens / email_sent
    
    max_clicks = data_gen.get('engagement', {}).get('max_clicks', 100)
    clicks = (email_open_rate * max_clicks * rng.poisson(2, n)).clip(0, max_clicks).astype(int)
    click_rate = np.divide(clicks, email_opens, out=np.zeros_like(clicks, dtype=float), where=email_opens>0)
    
    # App sessions
    max_sessions = data_gen.get('engagement', {}).get('max_app_sessions', 500)
    months_active = np.maximum(1, (max_recency - recency_days) / 30).astype(int)
    app_sessions = (engagement * max_sessions * months_active / 24 * rng.gamma(2, 1, n)).clip(0, max_sessions).astype(int)
    app_sessions_per_month = np.where(months_active > 0, app_sessions / months_active, 0)
    
    # Support tickets
    max_tickets = data_gen.get('engagement', {}).get('max_support_tickets', 20)
    support_tickets = (rng.poisson(1 + (1 - engagement) * 3, n)).clip(0, max_tickets).astype(int)
    support_tickets_per_order = np.where(frequency > 0, support_tickets / frequency, 0)
    
    # Derived metrics
    # Customer Lifetime Value (simplified)
    clv = monetary * (1 + loyalty * 2) * rng.uniform(0.8, 1.2, n)
    
    # Churn risk (high recency, low frequency, low engagement)
    churn_risk = (recency_days / max_recency * 0.5 + 
                  (1 - frequency / max_orders) * 0.3 + 
                  (1 - engagement) * 0.2)
    churn_risk = churn_risk.clip(0, 1)
    
    # Loyalty tier
    loyalty_tier = pd.cut(
        frequency * (1 + loyalty),
        bins=[0, 3, 10, 25, max_orders + 1],
        labels=["Bronze", "Silver", "Gold", "Platinum"]
    )
    
    # First purchase date (for recency calculation)
    date_range = data_gen.get('date_range', {"start": "2023-01-01", "end": "2024-12-31"})
    start_date = pd.Timestamp(date_range["start"])
    end_date = pd.Timestamp(date_range["end"])
    days_range = (end_date - start_date).days
    
    # First purchase: earlier for high frequency/loyalty
    first_purchase_offset = (1 - loyalty) * days_range * rng.uniform(0.3, 1, n)
    first_purchase_date = start_date + pd.to_timedelta(first_purchase_offset.astype(int), unit='D')
    
    # Last purchase = first + recency
    last_purchase_date = end_date - pd.to_timedelta(recency_days, unit='D')
    
    # Build DataFrame
    df = pd.DataFrame({
        'customer_id': customer_id,
        'age': age,
        'gender': gender,
        'income': income,
        'location': location,
        'family_size': family_size,
        'recency_days': recency_days,
        'frequency': frequency,
        'monetary': monetary,
        'avg_order_value': avg_order_value,
        'categories_count': categories_count,
        'email_opens': email_opens,
        'email_sent': email_sent,
        'email_open_rate': email_open_rate,
        'clicks': clicks,
        'click_rate': click_rate,
        'app_sessions': app_sessions,
        'app_sessions_per_month': app_sessions_per_month,
        'support_tickets': support_tickets,
        'support_tickets_per_order': support_tickets_per_order,
        'customer_lifetime_value': clv,
        'churn_risk_score': churn_risk,
        'loyalty_tier': loyalty_tier,
        'first_purchase_date': first_purchase_date,
        'last_purchase_date': last_purchase_date,
    })
    
    return df


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate synthetic customer data")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--n", type=int, default=10000, help="Number of customers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", default="data/sample/customers.csv", help="Output CSV path")
    parser.add_argument("--output-xlsx", default="data/sample/customers.xlsx", help="Output XLSX path")
    args = parser.parse_args()
    
    print(f"Generating {args.n} customers with seed {args.seed}...")
    df = generate_customer_data(args.config, args.n, args.seed)
    
    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved CSV: {output_path} ({output_path.stat().st_size / 1024:.1f} KB)")
    
    xlsx_path = Path(args.output_xlsx)
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(xlsx_path, index=False)
    print(f"Saved XLSX: {xlsx_path} ({xlsx_path.stat().st_size / 1024:.1f} KB)")
    
    # Print summary
    print(f"\nData Summary:")
    print(f"  Customers: {len(df)}")
    print(f"  Features: {len(df.columns)}")
    print(f"  Age range: {df['age'].min()}-{df['age'].max()} (mean: {df['age'].mean():.1f})")
    print(f"  Income range: ${df['income'].min():,}-${df['income'].max():,} (mean: ${df['income'].mean():,.0f})")
    print(f"  Locations: {df['location'].nunique()}")
    print(f"  Genders: {df['gender'].value_counts().to_dict()}")
    print(f"  Loyalty tiers: {df['loyalty_tier'].value_counts().to_dict()}")
    print(f"  Recency: {df['recency_days'].mean():.0f} days avg")
    print(f"  Frequency: {df['frequency'].mean():.1f} orders avg")
    print(f"  Monetary: ${df['monetary'].mean():,.0f} avg")
    print(f"  Churn risk: {df['churn_risk_score'].mean():.3f} avg")


if __name__ == "__main__":
    main()