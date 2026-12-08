import pandas as pd
import streamlit as st
import plotly.express as px
from bi import load_orders, rfm, forecast, sql_report, marketing, QUERIES

st.set_page_config(page_title="Ecommerce Business Intelligence", page_icon="📊", layout="wide")
st.title("E-commerce Business Intelligence")
st.caption("Portfolio contributor: Utkarsh Hushe | AI-assisted extension")
st.caption("Synthetic sales data | Executive analytics and decision support")
df = st.cache_data(load_orders)()
start, end = df.Order_Date.min().date(), df.Order_Date.max().date()
dates = st.sidebar.date_input("Order date range", (start,end), min_value=start,max_value=end)
if len(dates) != 2:
    st.stop()
cats = st.sidebar.multiselect("Categories", sorted(df.Product_Category.unique()), default=sorted(df.Product_Category.unique()))
countries = st.sidebar.multiselect("Countries", sorted(df.Country.unique()), default=sorted(df.Country.unique()))
base = df[df.Order_Date.between(pd.Timestamp(dates[0]),pd.Timestamp(dates[1])+pd.Timedelta(days=1)-pd.Timedelta(nanoseconds=1)) & df.Product_Category.isin(cats)]
selected = base[base.Country.isin(countries)]
delivered = selected[selected.Delivered]
overview, customers, prediction, ads, sql = st.tabs(["Executive overview","Customer RFM","Sales forecast","Marketing","SQL reports"])
with overview:
    revenue = delivered.Revenue.sum()
    orders = delivered.Order_ID.nunique()
    a,b,c,d = st.columns(4)
    a.metric("Delivered revenue", f"${revenue:,.0f}")
    b.metric("Delivered orders", f"{orders:,}")
    c.metric("Average order value", f"${revenue/orders if orders else 0:,.2f}")
    d.metric("Customers", f"{delivered.Customer_ID.nunique():,}")
    if not delivered.empty:
        monthly = delivered.set_index("Order_Date").Revenue.resample("MS").sum().reset_index()
        st.plotly_chart(px.line(monthly,x="Order_Date",y="Revenue",markers=True),use_container_width=True)
        products = delivered.groupby("Product_Name",as_index=False).Revenue.sum().nlargest(10,"Revenue")
        st.plotly_chart(px.bar(products,x="Revenue",y="Product_Name",orientation="h"),use_container_width=True)
    st.download_button("Export filtered orders",selected.to_csv(index=False),"orders.csv","text/csv")
with customers:
    segments = rfm(selected)
    if not segments.empty:
        st.plotly_chart(px.histogram(segments,x="Segment",color="Segment"),use_container_width=True)
    st.dataframe(segments,use_container_width=True)
    st.download_button("Export RFM",segments.to_csv(index=False),"rfm.csv","text/csv")
    st.caption("Relative rank-based segments within the selected period; not a churn model.")
with prediction:
    st.caption("Three-month moving average baseline; boundary months excluded. Rolling one-step MAE is reported in USD.")
    horizon = st.slider("Forecast months",1,6,3)
    try:
        history, future, mae = forecast(selected,horizon)
        st.metric("Rolling MAE",f"${mae:,.0f}")
        st.line_chart(pd.concat([history.rename("Actual"),future],axis=1))
        st.download_button("Export forecast",future.to_csv(),"forecast.csv","text/csv")
    except ValueError as exc:
        st.info(str(exc))
with ads:
    st.caption("Marketing uses all countries because spend has no country field. Only date/category pairs with recorded spend are included. Revenue is not attributed to ads.")
    report = marketing(base,dates[0],dates[1],cats)
    spend = report.Ad_Spend.sum()
    a,b,c = st.columns(3)
    a.metric("Ad spend",f"${spend:,.0f}")
    b.metric("Blended revenue / spend",f"{report.Revenue.sum()/spend:.2f}x" if spend else "N/A")
    c.metric("Revenue less ad spend",f"${report.Revenue.sum()-spend:,.0f}")
    st.caption("Revenue less ad spend is not profit; product and operating costs are unavailable.")
    st.dataframe(report,use_container_width=True)
    st.download_button("Export marketing",report.to_csv(index=False),"marketing.csv","text/csv")
with sql:
    name = st.selectbox("SQL report",list(QUERIES))
    st.code(QUERIES[name],language="sql")
    report = sql_report(selected,name)
    st.dataframe(report,use_container_width=True)
    st.download_button("Export SQL result",report.to_csv(index=False),"sql_report.csv","text/csv")
