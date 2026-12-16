# shop

A toy shop package.

- `shop.helpers.format_price(cents)` formats integer cents as `$12.34` (negative amounts as `-$1.50`).
- `shop.currency.to_cents(text)` parses a price string such as `"12.50"` or `"$3"` into integer cents.
- `shop.cart.Cart` collects lines and totals them.
- `shop.receipt.render(cart)` and `shop.report.daily_report(sales)` produce text output.
