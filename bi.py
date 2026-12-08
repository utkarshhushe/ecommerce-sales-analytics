"""Analytics extensions for the upstream synthetic ecommerce dataset."""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from clean_data_script import standardize_category, standardize_country, standardize_payment, try_parse_date_series

ROOT = Path(__file__).resolve().parent

def load_orders():
    df = pd.read_csv(ROOT / "messy_data.csv")
    df = df.drop_duplicates().copy()
    df["Order_Date"], _ = try_parse_date_series(df.Order_Date)
    for col in ["Quantity", "Unit_Price_USD", "Discount_Percent"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Order_Date", "Order_ID", "Quantity", "Unit_Price_USD", "Discount_Percent"])
    df = df[df.Quantity.gt(0) & df.Unit_Price_USD.ge(0) & df.Discount_Percent.between(0,100)].copy()
    for col, fn in [("Product_Category", standardize_category), ("Country", standardize_country), ("Payment_Method", standardize_payment)]:
        df[col] = df[col].map(fn).fillna("Unknown")
    df["Revenue"] = df.Quantity * df.Unit_Price_USD * (1 - df.Discount_Percent / 100)
    df["Delivered"] = df.Order_Status.astype(str).str.strip().str.lower().eq("delivered")
    return df

def rfm(df):
    df = df[df.Delivered].dropna(subset=["Customer_ID"])
    if df.empty:
        return pd.DataFrame(columns=["Customer_ID","Recency","Frequency","Monetary","Segment"])
    anchor = df.Order_Date.max().normalize() + pd.Timedelta(days=1)
    result = df.groupby("Customer_ID").agg(Last=("Order_Date","max"), Frequency=("Order_ID","nunique"), Monetary=("Revenue","sum"))
    result["Recency"] = (anchor - result.Last).dt.days
    score = (1-result.Recency.rank(pct=True)) + result.Frequency.rank(pct=True) + result.Monetary.rank(pct=True)
    result["Segment"] = np.select([score >= 2, score >= 1], ["High value","Developing"], default="At risk")
    return result.drop(columns="Last").reset_index()

def forecast(df, horizon=3):
    monthly = df[df.Delivered].set_index("Order_Date").Revenue.resample("MS").sum()
    # Exclude boundary months, which may be incomplete.
    monthly = monthly.iloc[1:-1]
    if len(monthly) < 7:
        raise ValueError("At least nine observed calendar months are required.")
    errors = []
    for i in range(3,len(monthly)):
        errors.append(abs(monthly.iloc[i] - monthly.iloc[i-3:i].mean()))
    dates = pd.date_range(monthly.index[-1] + pd.offsets.MonthBegin(), periods=horizon, freq="MS")
    return monthly, pd.Series(float(monthly.iloc[-3:].mean()), index=dates, name="Forecast"), float(np.mean(errors))

QUERIES = {
    "Category revenue": "SELECT Product_Category, SUM(Revenue) AS Revenue FROM orders WHERE Delivered=1 GROUP BY Product_Category ORDER BY Revenue DESC",
    "Top products": "SELECT Product_Name, SUM(Revenue) AS Revenue FROM orders WHERE Delivered=1 GROUP BY Product_Name ORDER BY Revenue DESC LIMIT 10",
    "Country orders": "SELECT Country, COUNT(DISTINCT Order_ID) AS Orders FROM orders WHERE Delivered=1 GROUP BY Country ORDER BY Orders DESC"
}
def sql_report(df, name):
    with sqlite3.connect(":memory:") as conn:
        df.to_sql("orders", conn, index=False)
        return pd.read_sql_query(QUERIES[name], conn)

def marketing(df, start, end, categories):
    ads = pd.read_csv(ROOT / "ad_spend.csv")
    ads["Date"] = pd.to_datetime(ads.Date, errors="coerce").dt.normalize()
    ads["Product_Category"] = ads.Product_Category.map(standardize_category)
    ads["Ad_Spend"] = pd.to_numeric(ads.Ad_Spend, errors="coerce")
    ads = ads.dropna(subset=["Date","Ad_Spend"])
    ads = ads[ads.Date.between(pd.Timestamp(start),pd.Timestamp(end)) & ads.Product_Category.isin(categories)]
    spend = ads.groupby(["Date","Product_Category"],as_index=False).Ad_Spend.sum()
    sales = df[df.Delivered].assign(Date=df.Order_Date.dt.normalize()).groupby(["Date","Product_Category"],as_index=False).Revenue.sum()
    joined = spend.merge(sales,on=["Date","Product_Category"],how="left").fillna({"Revenue":0})
    out = joined.groupby("Product_Category",as_index=False)[["Revenue","Ad_Spend"]].sum()
    out["Revenue / spend"] = out.Revenue.div(out.Ad_Spend.replace(0,np.nan))
    return out
