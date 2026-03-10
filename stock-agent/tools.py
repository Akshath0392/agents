import json
from bse import BSE
from jugaad_data.nse import NSELive


def get_stock_price(stock_name: str, exchange: str = "BSE") -> dict:
    """Fetch live stock price from BSE or NSE."""
    exchange = exchange.upper()
    if exchange == "BSE":
        return _fetch_bse(stock_name)
    elif exchange == "NSE":
        return _fetch_nse(stock_name)
    else:
        return {"error": f"Unsupported exchange: {exchange}. Use 'BSE' or 'NSE'."}


def _fetch_bse(stock_name: str) -> dict:
    try:
        with BSE(download_folder="./") as bse:
            scrip_code = bse.getScripCode(stock_name)
            quote = bse.quote(scrip_code)

        ltp = quote["LTP"]
        prev_close = quote["PrevClose"]
        change = round(ltp - prev_close, 2)
        pct_change = round((change / prev_close) * 100, 2) if prev_close else 0

        return {
            "company": stock_name.upper(),
            "exchange": "BSE",
            "current_price": ltp,
            "open": quote["Open"],
            "high": quote["High"],
            "low": quote["Low"],
            "previous_close": prev_close,
            "change": change,
            "percent_change": pct_change,
        }
    except ValueError:
        return {"error": f"Stock '{stock_name}' not found on BSE."}
    except (ConnectionError, TimeoutError) as e:
        return {"error": f"Network error fetching BSE data: {e}"}
    except Exception as e:
        return {"error": f"Unexpected error (BSE): {e}"}


def _fetch_nse(stock_name: str) -> dict:
    try:
        nse = NSELive()
        quote = nse.stock_quote(stock_name.upper())
        price_info = quote["priceInfo"]

        ltp = price_info["lastPrice"]
        prev_close = price_info["previousClose"]
        change = round(ltp - prev_close, 2)
        pct_change = round((change / prev_close) * 100, 2) if prev_close else 0

        return {
            "company": stock_name.upper(),
            "exchange": "NSE",
            "current_price": ltp,
            "open": price_info["open"],
            "high": price_info["intraDayHighLow"]["max"],
            "low": price_info["intraDayHighLow"]["min"],
            "previous_close": prev_close,
            "change": change,
            "percent_change": pct_change,
        }
    except KeyError:
        return {"error": f"Stock '{stock_name}' not found on NSE or unexpected response format."}
    except (ConnectionError, TimeoutError) as e:
        return {"error": f"Network error fetching NSE data: {e}"}
    except Exception as e:
        return {"error": f"Unexpected error (NSE): {e}"}


TOOL_SCHEMA = [
    {
        "name": "get_stock_price",
        "description": (
            "Get the current market price for a stock from BSE (Bombay Stock Exchange) "
            "or NSE (National Stock Exchange of India)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "stock_name": {
                    "type": "string",
                    "description": "Company name or ticker symbol (e.g. 'TCS', 'RELIANCE', 'INFY')",
                },
                "exchange": {
                    "type": "string",
                    "enum": ["BSE", "NSE"],
                    "description": "Stock exchange to query. Defaults to BSE.",
                },
            },
            "required": ["stock_name"],
        },
    }
]


def dispatch_tool_call(name: str, arguments: dict) -> str:
    """Execute a tool call by name and return JSON result."""
    if name == "get_stock_price":
        result = get_stock_price(**arguments)
    else:
        result = {"error": f"Unknown tool: {name}"}
    return json.dumps(result)
