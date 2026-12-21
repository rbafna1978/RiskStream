"""Export recent real transactions from Postgres as /predict payloads for k6.

Cards, merchants, amounts and limits are actual rows, so every request hits a card
with Redis history. Run: python -m loadtest.make_payloads
"""

from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import text

from db.session import get_engine

OUT = Path(__file__).parent / "payloads.json"

_QUERY = text("""
    SELECT t.card_id, t.merchant_id, t.merchant_category,
           t.amount::double precision AS amount,
           c.credit_limit::double precision AS card_credit_limit
    FROM transactions t JOIN cards c USING (card_id)
    ORDER BY t.timestamp DESC
    LIMIT 5000
""")


def main() -> None:
    with get_engine().connect() as conn:
        rows = [dict(r._mapping) for r in conn.execute(_QUERY)]
        newest = conn.execute(text("SELECT MAX(timestamp) FROM transactions")).scalar()
    OUT.write_text(json.dumps({"base_ms": int(newest.timestamp() * 1000), "rows": rows}))
    print(f"Wrote {len(rows)} payloads, history ends {newest.isoformat()}")


if __name__ == "__main__":
    main()
