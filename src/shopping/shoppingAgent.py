import base64
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Optional
from uuid import UUID, uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field
import uvicorn

from .reviews_api import (
    add_product_rating as save_product_rating,
    get_product_rating as fetch_product_rating,
)
from .rag import search_return_policy

load_dotenv()

DB_PATH = Path(__file__).with_name("store.db")
MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024
IMAGE_MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
vision_llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0)

def _fetch_products(
    query: str = "",
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
    category: Optional[str] = None,
    is_organic: Optional[bool] = None,
    min_rating: Optional[float] = None,
    limit: Optional[int] = None,
) -> list[dict[str, object]]:
    if min_price is not None and max_price is not None and min_price > max_price:
        raise ValueError("min_price cannot be greater than max_price")
    if min_rating is not None and not 0 <= min_rating <= 5:
        raise ValueError("min_rating must be between 0 and 5")
    if limit is not None and not 1 <= limit <= 50:
        raise ValueError("limit must be between 1 and 50")

    sql = """
        SELECT p.id, p.name, p.category, p.price, p.description, p.is_organic,
               COALESCE(AVG(r.rating), 0) AS average_rating, COUNT(r.id) AS review_count
        FROM products AS p
        LEFT JOIN reviews AS r ON r.product_id = p.id
        WHERE 1 = 1
    """
    params: list[object] = []
    search_term = query.strip()
    if search_term:
        sql += " AND (p.name LIKE ? OR p.description LIKE ? OR p.category LIKE ?)"
        like = f"%{search_term}%"
        params.extend([like, like, like])
    if min_price is not None:
        sql += " AND p.price >= ?"
        params.append(min_price)
    if max_price is not None:
        sql += " AND p.price <= ?"
        params.append(max_price)
    if category:
        sql += " AND p.category LIKE ?"
        params.append(f"%{category.strip()}%")
    if is_organic is not None:
        sql += " AND p.is_organic = ?"
        params.append(int(is_organic))

    sql += " GROUP BY p.id"
    if min_rating is not None:
        sql += " HAVING AVG(r.rating) >= ?"
        params.append(min_rating)
    sql += " ORDER BY average_rating DESC, p.price ASC, p.id ASC"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)

    with closing(sqlite3.connect(DB_PATH, timeout=5)) as conn:
        rows = conn.execute(sql, params).fetchall()

    return [
        {
            "id": row[0],
            "name": row[1],
            "category": row[2],
            "price": row[3],
            "description": row[4],
            "is_organic": bool(row[5]),
            "average_rating": round(row[6], 2),
            "review_count": row[7],
        }
        for row in rows
    ]


@tool
def search_products(
    query: str,
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
    category: Optional[str] = None,
    is_organic: Optional[bool] = None,
    min_rating: Optional[float] = None,
    limit: int = 10,
) -> str:
    """Search products by keyword and optional price, organic, and rating filters.

    Returns a JSON array with product details, average_rating, and review_count.
    """
    products = _fetch_products(
        query=query,
        min_price=min_price,
        max_price=max_price,
        category=category,
        is_organic=is_organic,
        min_rating=min_rating,
        limit=limit,
    )
    return json.dumps(products)


@tool
def get_products() -> str:
    """Return every product in the database with its rating and review count."""
    return json.dumps(_fetch_products())


@tool
def get_rating(product_id: int) -> str:
    """Get the average customer rating and review count for a product ID."""
    return json.dumps(fetch_product_rating(product_id))


@tool
def checkout(product_id: int) -> str:
    """Place an order for a product ID and return its order confirmation."""
    with closing(sqlite3.connect(DB_PATH, timeout=5)) as conn:
        with conn:
            row = conn.execute(
                "SELECT name, price FROM products WHERE id = ?", (product_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"Product with ID {product_id} was not found.")

            name, price = row
            cursor = conn.execute(
                "INSERT INTO orders (product_id, product_name, price) VALUES (?, ?, ?)",
                (product_id, name, price),
            )
            order_id = cursor.lastrowid

    return (
        f"Order #{order_id} confirmed! '{name}' has been successfully ordered for "
        f"${price:.2f}. Your order will arrive in 3-5 business days. "
        "Thank you for shopping with us!"
    )

@tool
def describe_product_image(image_path: str) -> str:
    """Analyze a local JPG, PNG, or WebP product image and return its key attributes."""
    path = Path(image_path)
    mime_type = IMAGE_MIME_TYPES.get(path.suffix.lower())
    if mime_type is None:
        raise ValueError("Image must be a JPG, PNG, or WebP file.")
    if not path.is_file():
        raise FileNotFoundError(f"Image file was not found: {image_path}")
    if path.stat().st_size > MAX_IMAGE_SIZE_BYTES:
        raise ValueError("Image must be 10 MB or smaller.")

    image_data = base64.b64encode(path.read_bytes()).decode("ascii")
    message = HumanMessage(
        content=[
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{image_data}"},
            },
            {
                "type": "text",
                "text": (
                    "Extract this product's key attributes. Return only a JSON object "
                    "with product_type, search_query, is_organic (true, false, or null "
                    "if unclear), and a one-sentence description."
                ),
            },
        ]
    )
    response = vision_llm.invoke([message])
    return str(response.content)


agent = create_agent(
    tools=[
        get_products,
        search_products,
        get_rating,
        checkout,
        describe_product_image,
        search_return_policy,
    ],
    model=llm,
    checkpointer=InMemorySaver(),
    system_prompt=(
        "You are a helpful shopping assistant.\n"
        "Use get_products when the user asks to see the full product catalog. "
        "For filtered product searches, use search_products and honor all stated filters, "
        "including the minimum rating. Search results already include ratings and "
        "review counts; use get_rating only when additional rating details are needed.\n"
        "Show products as a numbered list in this format: "
        "#<number>. <name> (ID:<product_id>) — $<price> ★<rating> — "
        "<organic or non-organic>. Include the product ID for later ordering. "
        "If no product qualifies, say so and offer to adjust the filters.\n"
        "For questions about returns, exchanges, refunds, return windows, fees, or "
        "starting a return, call search_return_policy and answer only from its excerpts. "
        "Mention the source page when useful. If the excerpts do not specify an answer, "
        "say the policy does not specify it. The PDF contains unresolved bracketed "
        "template placeholders; never present those placeholders as finalized store details.\n"
        "Never call checkout until the user explicitly confirms an order. For an "
        "affirmative reply, use the product ID from the products shown in this "
        "conversation; if the user identifies an item by number, map it to that list. "
        "If the choice is ambiguous, ask which product they mean instead of guessing.\n"
        "When given an image path, call describe_product_image, then use its "
        "search_query and is_organic fields to search for matching products."
    ),
)

app = FastAPI(title="Shopping Assistant API", version="1.0.0")

cors_origins = [
    origin.strip()
    for origin in os.getenv("SHOPPING_CORS_ORIGINS", "http://localhost:3000").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/products/{product_id}/rating")
def get_product_rating_endpoint(product_id: int) -> dict[str, int | float]:
    return fetch_product_rating(product_id)

@app.post("/products/{product_id}/rating")
def add_product_rating_endpoint(
    product_id: int,
    rating: float = Query(ge=0, le=5),
) -> dict[str, int | float]:
    try:
        return save_product_rating(product_id, rating)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

@app.get("/products")
def get_products_endpoint(
    query: str = "",
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
    category: Optional[str] = None,
    is_organic: Optional[bool] = None,
    min_rating: Optional[float] = None,
    limit: Optional[int] = None,
) -> list[dict[str, object]]:
    return _fetch_products(
        query=query,
        min_price=min_price,
        max_price=max_price,
        category=category,
        is_organic=is_organic,
        min_rating=min_rating,
        limit=limit,
    )



class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: Optional[UUID] = None


@app.post("/chat")
def chat_endpoint(req: ChatRequest) -> dict[str, str]:
    conversation_id = str(req.conversation_id or uuid4())
    result = agent.invoke(
        {"messages": [{"role": "user", "content": req.message}]},
        config={"configurable": {"thread_id": conversation_id}},
    )
    return {
        "response": str(result["messages"][-1].content),
        "conversation_id": conversation_id,
    }
