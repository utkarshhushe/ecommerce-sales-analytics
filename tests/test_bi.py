import pytest
from bi import load_orders, rfm, forecast, sql_report, marketing

@pytest.fixture(scope="module")
def orders():
    return load_orders()

def test_orders(orders):
    assert not orders.empty
    assert orders.Revenue.ge(0).all()

def test_rfm(orders):
    result = rfm(orders)
    assert result.Customer_ID.is_unique
    assert result.Frequency.gt(0).all()

def test_sql(orders):
    result = sql_report(orders, "Category revenue")
    assert result.Revenue.sum() == pytest.approx(orders.loc[orders.Delivered,"Revenue"].sum())

def test_forecast(orders):
    history, future, mae = forecast(orders)
    assert len(future) == 3
    assert future.index.min() > history.index.max()
    assert mae >= 0

def test_marketing(orders):
    result = marketing(orders, orders.Order_Date.min().date(), orders.Order_Date.max().date(), orders.Product_Category.unique())
    assert result.Ad_Spend.ge(0).all()
