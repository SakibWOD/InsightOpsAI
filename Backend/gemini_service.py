import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai.errors import ClientError
from sqlalchemy import text

from database import engine

# ============================================================
# ENVIRONMENT SETUP
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"

load_dotenv(ENV_FILE)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        f"GEMINI_API_KEY not found. Please check: {ENV_FILE}"
    )


# ============================================================
# DATABASE TOOLS (ADVANCED HIGHEST/LOWEST & STATUS FILTERS)
# ============================================================

def get_revenue_by_state():
    query = text("""
        SELECT
            customer_state,
            ROUND(SUM(p.payment_value), 2) AS total_revenue
        FROM customers
        JOIN orders ON customers.customer_id = orders.customer_id
        JOIN payments p ON orders.order_id = p.order_id
        GROUP BY customer_state
        ORDER BY total_revenue DESC
    """)
    with engine.connect() as conn:
        result = conn.execute(query)
        return [
            {"customer_state": row.customer_state, "total_revenue": float(row.total_revenue)}
            for row in result
        ]


def get_lowest_revenue_states():
    query = text("""
        SELECT
            customer_state,
            ROUND(SUM(p.payment_value), 2) AS total_revenue
        FROM customers
        JOIN orders ON customers.customer_id = orders.customer_id
        JOIN payments p ON orders.order_id = p.order_id
        GROUP BY customer_state
        ORDER BY total_revenue ASC
        LIMIT 10
    """)
    with engine.connect() as conn:
        result = conn.execute(query)
        return [
            {"customer_state": row.customer_state, "total_revenue": float(row.total_revenue)}
            for row in result
        ]


def get_monthly_sales():
    query = text("""
        SELECT
            strftime('%Y-%m', o.order_purchase_timestamp) AS month,
            ROUND(SUM(p.payment_value), 2) AS total_sales
        FROM orders o
        JOIN payments p ON o.order_id = p.order_id
        GROUP BY strftime('%Y-%m', o.order_purchase_timestamp)
        ORDER BY total_sales DESC
    """)
    with engine.connect() as conn:
        result = conn.execute(query)
        return [
            {"month": row.month, "total_sales": float(row.total_sales)}
            for row in result
        ]


def get_lowest_monthly_sales():
    query = text("""
        SELECT
            strftime('%Y-%m', o.order_purchase_timestamp) AS month,
            ROUND(SUM(p.payment_value), 2) AS total_sales
        FROM orders o
        JOIN payments p ON o.order_id = p.order_id
        GROUP BY strftime('%Y-%m', o.order_purchase_timestamp)
        ORDER BY total_sales ASC
        LIMIT 10
    """)
    with engine.connect() as conn:
        result = conn.execute(query)
        return [
            {"month": row.month, "total_sales": float(row.total_sales)}
            for row in result
        ]


def get_daily_sales():
    query = text("""
        SELECT
            date(o.order_purchase_timestamp) AS date,
            ROUND(SUM(p.payment_value), 2) AS total_sales
        FROM orders o
        JOIN payments p ON o.order_id = p.order_id
        GROUP BY date(o.order_purchase_timestamp)
        ORDER BY date DESC
        LIMIT 30
    """)
    with engine.connect() as conn:
        result = conn.execute(query)
        return [
            {"date": str(row.date), "total_sales": float(row.total_sales)}
            for row in result
        ]


def get_order_status_distribution():
    query = text("""
        SELECT
            order_status,
            COUNT(order_id) AS count
        FROM orders
        GROUP BY order_status
        ORDER BY count DESC
    """)
    with engine.connect() as conn:
        result = conn.execute(query)
        return [
            {"order_status": row.order_status, "count": int(row.count)}
            for row in result
        ]


def get_orders_by_status(status: str):
    """নির্দিষ্ট অর্ডার স্ট্যাটাসের মোট সংখ্যা এবং স্যাম্পল লিস্ট বের করার জন্য"""
    count_query = text("""
        SELECT COUNT(order_id) AS total_count
        FROM orders
        WHERE LOWER(order_status) = LOWER(:status)
    """)
    
    list_query = text("""
        SELECT order_id, customer_id, order_status, order_purchase_timestamp
        FROM orders
        WHERE LOWER(order_status) = LOWER(:status)
        ORDER BY order_purchase_timestamp DESC
        LIMIT 10
    """)
    
    with engine.connect() as conn:
        total_count = conn.execute(count_query, {"status": status}).scalar()
        result = conn.execute(list_query, {"status": status})
        
        return [
            {
                "order_id": row.order_id,
                "customer_id": row.customer_id,
                "order_status": row.order_status,
                "timestamp": str(row.order_purchase_timestamp),
                "total_count": total_count
            }
            for row in result
        ]


def get_top_products():
    query = text("""
        SELECT
            pr.product_category_name AS product_name,
            ROUND(SUM(p.payment_value), 2) AS total_revenue
        FROM order_items oi
        JOIN payments p ON oi.order_id = p.order_id
        JOIN products pr ON oi.product_id = pr.product_id
        WHERE pr.product_category_name IS NOT NULL
        GROUP BY pr.product_category_name
        ORDER BY total_revenue DESC
        LIMIT 10
    """)
    with engine.connect() as conn:
        result = conn.execute(query)
        return [
            {"product_name": row.product_name, "total_revenue": float(row.total_revenue)}
            for row in result
        ]


def get_lowest_products():
    query = text("""
        SELECT
            pr.product_category_name AS product_name,
            ROUND(SUM(p.payment_value), 2) AS total_revenue
        FROM order_items oi
        JOIN payments p ON oi.order_id = p.order_id
        JOIN products pr ON oi.product_id = pr.product_id
        WHERE pr.product_category_name IS NOT NULL
        GROUP BY pr.product_category_name
        ORDER BY total_revenue ASC
        LIMIT 10
    """)
    with engine.connect() as conn:
        result = conn.execute(query)
        return [
            {"product_name": row.product_name, "total_revenue": float(row.total_revenue)}
            for row in result
        ]


def get_top_customers():
    query = text("""
        SELECT
            c.customer_unique_id AS customer_id,
            ROUND(SUM(p.payment_value), 2) AS total_spent
        FROM customers c
        JOIN orders o ON c.customer_id = o.customer_id
        JOIN payments p ON o.order_id = p.order_id
        GROUP BY c.customer_unique_id
        ORDER BY total_spent DESC
        LIMIT 10
    """)
    with engine.connect() as conn:
        result = conn.execute(query)
        return [
            {"customer_id": row.customer_id, "total_spent": float(row.total_spent)}
            for row in result
        ]


def get_lowest_spending_customers():
    query = text("""
        SELECT
            c.customer_unique_id AS customer_id,
            ROUND(SUM(p.payment_value), 2) AS total_spent
        FROM customers c
        JOIN orders o ON c.customer_id = o.customer_id
        JOIN payments p ON o.order_id = p.order_id
        GROUP BY c.customer_unique_id
        ORDER BY total_spent ASC
        LIMIT 10
    """)
    with engine.connect() as conn:
        result = conn.execute(query)
        return [
            {"customer_id": row.customer_id, "total_spent": float(row.total_spent)}
            for row in result
        ]


def get_orders():
    query = text("""
        SELECT
            order_id,
            customer_id,
            order_status,
            order_purchase_timestamp
        FROM orders
        ORDER BY order_purchase_timestamp DESC
        LIMIT 10
    """)
    with engine.connect() as conn:
        result = conn.execute(query)
        return [
            {
                "order_id": row.order_id,
                "customer_id": row.customer_id,
                "order_status": row.order_status,
                "timestamp": str(row.order_purchase_timestamp)
            }
            for row in result
        ]


# ============================================================
# GEMINI CLIENT SETUP
# ============================================================

client = genai.Client(api_key=api_key)
MODEL_NAME = "gemini-1.5-flash"


# ============================================================
# DYNAMIC FALLBACK SYSTEM
# ============================================================

def fallback_answer(prompt: str):
    prompt_lower = prompt.lower()
    is_lowest = any(word in prompt_lower for word in ["lowest", "bottom", "least", "worst", "min"])

    # ১. স্পেসিফিক অর্ডার স্ট্যাটাস (Canceled, Delivered, Shipped, etc.)
    for status in ["canceled", "cancelled", "delivered", "shipped", "processing", "invoiced", "unavailable"]:
        if status in prompt_lower:
            actual_status = "canceled" if status in ["canceled", "cancelled"] else status
            orders = get_orders_by_status(actual_status)
            if orders:
                total_cnt = orders[0].get("total_count", len(orders))
                return f"Found a total of {total_cnt:,} orders with status '{actual_status}'. Showing recent {len(orders)} sample orders below:"
            return f"No orders found with status '{actual_status}'."

    # ২. প্রোডাক্টস
    if "product" in prompt_lower or "item" in prompt_lower or "category" in prompt_lower:
        if is_lowest:
            product_data = get_lowest_products()
            if not product_data:
                return "No product data found."
            worst_prod = product_data[0]
            return f"The lowest-selling product category is '{worst_prod['product_name']}' with total revenue of R$ {worst_prod['total_revenue']:,.2f}."
        else:
            product_data = get_top_products()
            if not product_data:
                return "No product data found."
            top_prod = product_data[0]
            return f"The top-selling product category is '{top_prod['product_name']}' generating R$ {top_prod['total_revenue']:,.2f}."

    # ৩. কাস্টমারস
    elif "customer" in prompt_lower or "buyer" in prompt_lower:
        if is_lowest:
            customer_data = get_lowest_spending_customers()
            if not customer_data:
                return "No customer data found."
            worst_cust = customer_data[0]
            return f"The customer with the lowest spend recorded R$ {worst_cust['total_spent']:,.2f}."
        else:
            customer_data = get_top_customers()
            if not customer_data:
                return "No customer data found."
            top_cust = customer_data[0]
            return f"The top customer spent a total of R$ {top_cust['total_spent']:,.2f}."

    # ৪. মন্থলি সেলস
    elif "month" in prompt_lower or "monthly" in prompt_lower:
        if is_lowest:
            monthly_data = get_lowest_monthly_sales()
            if not monthly_data:
                return "No monthly sales data found."
            worst_month = monthly_data[0]
            try:
                formatted_month = datetime.strptime(worst_month['month'], "%Y-%m").strftime("%B %Y")
            except Exception:
                formatted_month = worst_month['month']
            return f"The month with the lowest sales was {formatted_month} with total sales of R$ {worst_month['total_sales']:,.2f}."
        else:
            monthly_data = get_monthly_sales()
            if not monthly_data:
                return "No monthly sales data found."
            best_month = monthly_data[0]
            try:
                formatted_month = datetime.strptime(best_month['month'], "%Y-%m").strftime("%B %Y")
            except Exception:
                formatted_month = best_month['month']
            return f"The month with the highest sales was {formatted_month} with total sales of R$ {best_month['total_sales']:,.2f}."

    # ৫. স্টেট রিভিনিউ
    elif "state" in prompt_lower or "region" in prompt_lower:
        if is_lowest:
            state_data = get_lowest_revenue_states()
            if not state_data:
                return "No state data found."
            lowest = state_data[0]
            return f"The state with the lowest revenue is {lowest['customer_state']} generating R$ {lowest['total_revenue']:,.2f}."
        else:
            state_data = get_revenue_by_state()
            if not state_data:
                return "No state data found."
            highest = state_data[0]
            return f"{highest['customer_state']} generated the highest revenue with R$ {highest['total_revenue']:,.2f}."

    # ৬. সাধারণ অর্ডার স্ট্যাটাস সামারি
    elif "status" in prompt_lower:
        status_data = get_order_status_distribution()
        if not status_data:
            return "No order status data found."
        delivered = next((x for x in status_data if x['order_status'] == 'delivered'), status_data[0])
        return f"The majority of orders have a status of '{delivered['order_status']}' (total: {delivered['count']:,})."

    # ৭. সাধারণ অর্ডারস
    elif "order" in prompt_lower:
        orders = get_orders()
        return f"Retrieved recent order details. Sample count: {len(orders)}."

    return f"Here is the detailed data response for your query: '{prompt}'"


# ============================================================
# MAIN GEMINI FUNCTION
# ============================================================

def ask_gemini(prompt: str):
    try:
        chat = client.chats.create(
            model=MODEL_NAME,
            config={
                "tools": [
                    get_revenue_by_state,
                    get_lowest_revenue_states,
                    get_monthly_sales,
                    get_lowest_monthly_sales,
                    get_daily_sales,
                    get_order_status_distribution,
                    get_orders_by_status,
                    get_top_products,
                    get_lowest_products,
                    get_top_customers,
                    get_lowest_spending_customers,
                    get_orders
                ]
            }
        )

        response = chat.send_message(prompt)
        return response.text

    except ClientError as e:
        print(f"\nGemini API Limit / Error: {e}")
        print("Using smart database fallback...")
        return fallback_answer(prompt)

    except Exception as e:
        print(f"\nUnexpected error: {e}")
        return fallback_answer(prompt)