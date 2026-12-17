# CLTV Prediction with BG-NBD and Gamma-Gamma

Estimates how much each customer of an online retailer is likely to spend in the next N months, and groups customers into A/B/C/D segments by that value. Useful for deciding where to spend the retention budget.

Data: [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (UCI), sheet `Year 2010-2011`.

## Method

- **Cleaning:** drop rows without customer ID, cancelled invoices, non-positive quantity/price. Quantity and price outliers are capped (1st/99th percentile based limits).
- **Lifetime table** (only customers with 2+ purchases):
  - `recency`: weeks between first and last purchase
  - `T`: weeks since first purchase (customer age)
  - `frequency`: number of invoices
  - `monetary`: average spend per invoice
- **BG-NBD** (`lifetimes.BetaGeoFitter`): expected number of purchases in 1 week, 1 month and 3 months.
- **Gamma-Gamma** (`lifetimes.GammaGammaFitter`): expected average spend per purchase.
- **CLTV** = expected purchases x expected average spend over the chosen horizon (monthly discount rate 1%).
- **Segments:** CLTV quartiles, A = top 25%.

## Run

```bash
pip install -r requirements.txt
python cltv_prediction.py --data online_retail_II.xlsx --months 6
```

Options:

- `--country "United Kingdom"`: limit to one country
- `--months 3`: CLTV horizon in months
- `--date 2011-12-11`: fix the analysis date (default: last invoice + 2 days)
- `--plot`: save `period_transactions.png` (BG-NBD expected vs. actual repeat purchases, a quick fit check)

Output: `cltv_<months>_months.csv` with expected purchases, expected average profit, CLTV and segment for each customer, plus the top 10 customers and a segment summary in the console.

The dataset is not included; download it from the UCI link above.

## Notes

- Customers with a single purchase are excluded because BG-NBD needs repeat purchases.
- `lifetimes` is no longer maintained but still works with recent pandas versions; `PyMC-Marketing` is the newer alternative.
