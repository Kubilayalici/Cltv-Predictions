####################################
# BG-NBD ve Gamma-Gamma ile CLTV Prediction
#####################################

# 1. Verinin Hazırlanması (Data Preparation)
# 2. BG-NBD Modeli ile Expected Number of Transaction
# 3. Gamma-Gamma Modeli ile Expected Average Profit
# 4. BG-NBD ve Gamma-Gamma Modeli ile CLTV'nin Hesaplanması
# 5. CLTV'ye Göre Segmentlerin Oluşturulması
# 6. Çalışmanın Fonksiyonlaştırılması

# İş Problemi
# İngiltere merkezli perakende şirketi satış ve pazarlama faaliyetleri için
# roadmap belirlemek istiyor. Şirketin orta uzun vadeli plan yapabilmesi için
# var olan müşterilerin gelecekte şirkete sağlayacakları potansiyel değerin
# tahmin edilmesi gerekmektedir.
#
# Veri seti: Online Retail II (UCI), "Year 2010-2011" sayfası.

import argparse
import datetime as dt

import matplotlib
import pandas as pd
from lifetimes import BetaGeoFitter, GammaGammaFitter

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 500)
pd.set_option("display.float_format", lambda x: "%.4f" % x)


def outlier_thresholds(dataframe, variable):
    quartile1 = dataframe[variable].quantile(0.01)
    quartile3 = dataframe[variable].quantile(0.99)
    interquartile_range = quartile3 - quartile1
    up_limit = quartile3 + 1.5 * interquartile_range
    low_limit = quartile1 - 1.5 * interquartile_range
    return low_limit, up_limit


def replace_with_thresholds(dataframe, variable):
    low_limit, up_limit = outlier_thresholds(dataframe, variable)
    dataframe.loc[(dataframe[variable] < low_limit), variable] = low_limit
    dataframe.loc[(dataframe[variable] > up_limit), variable] = up_limit


def load_data(path, sheet_name="Year 2010-2011"):
    if str(path).endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_excel(path, sheet_name=sheet_name)


###################################
# 1. Verinin Hazırlanması
###################################

def prepare_data(dataframe, country=None):
    df = dataframe.dropna(subset=["Customer ID"]).copy()
    df = df[~df["Invoice"].astype(str).str.contains("C", na=False)]
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
    if country:
        df = df[df["Country"] == country]

    # Aykırı değerleri baskılarken ondalıklı sınır değerler gelebiliyor
    df["Quantity"] = df["Quantity"].astype(float)
    df["Price"] = df["Price"].astype(float)
    replace_with_thresholds(df, "Quantity")
    replace_with_thresholds(df, "Price")

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["TotalPrice"] = df["Quantity"] * df["Price"]
    return df


#########################
# Lifetime Veri Yapısının Hazırlanması
#########################
# recency  : Son satın alma ile ilk satın alma arasındaki süre (haftalık, kullanıcı özelinde)
# T        : Müşterinin yaşı. Analiz tarihinden ne kadar süre önce ilk satın alma yapılmış (haftalık)
# frequency: Tekrar eden toplam satın alma sayısı (frequency > 1)
# monetary : Satın alma başına ortalama kazanç

def create_lifetime_df(df, analysis_date):
    cltv_df = df.groupby("Customer ID").agg({
        "InvoiceDate": [lambda date: (date.max() - date.min()).days,
                        lambda date: (analysis_date - date.min()).days],
        "Invoice": lambda num: num.nunique(),
        "TotalPrice": lambda total: total.sum(),
    })
    cltv_df.columns = cltv_df.columns.droplevel(0)
    cltv_df.columns = ["recency", "T", "frequency", "monetary"]

    cltv_df["monetary"] = cltv_df["monetary"] / cltv_df["frequency"]
    cltv_df = cltv_df[cltv_df["frequency"] > 1].copy()
    cltv_df["recency"] = cltv_df["recency"] / 7
    cltv_df["T"] = cltv_df["T"] / 7
    return cltv_df


######################################
# 6. Çalışmanın Fonksiyonlaştırılması
######################################

def create_cltv_p(dataframe, month=3, analysis_date=None, country=None):
    # 1. Veri ön işleme
    df = prepare_data(dataframe, country=country)
    if analysis_date is None:
        analysis_date = df["InvoiceDate"].max() + dt.timedelta(days=2)
    cltv_df = create_lifetime_df(df, analysis_date)

    # 2. BG-NBD Modelinin Kurulması
    bgf = BetaGeoFitter(penalizer_coef=0.001)
    bgf.fit(cltv_df["frequency"], cltv_df["recency"], cltv_df["T"])

    # recency ve T haftalık olduğu için tahmin süreleri de hafta cinsinden
    cltv_df["expected_purc_1_week"] = bgf.predict(1, cltv_df["frequency"], cltv_df["recency"], cltv_df["T"])
    cltv_df["expected_purc_1_month"] = bgf.predict(4, cltv_df["frequency"], cltv_df["recency"], cltv_df["T"])
    cltv_df["expected_purc_3_months"] = bgf.predict(12, cltv_df["frequency"], cltv_df["recency"], cltv_df["T"])

    # 3. Gamma-Gamma Modelinin Kurulması
    ggf = GammaGammaFitter(penalizer_coef=0.01)
    ggf.fit(cltv_df["frequency"], cltv_df["monetary"])
    cltv_df["expected_average_profit"] = ggf.conditional_expected_average_profit(cltv_df["frequency"],
                                                                                 cltv_df["monetary"])

    # 4. BG-NBD ve GG modeli ile CLTV'nin hesaplanması
    # freq="W": recency ve T değerleri haftalık. time: kaç aylık CLTV
    cltv = ggf.customer_lifetime_value(bgf,
                                       cltv_df["frequency"],
                                       cltv_df["recency"],
                                       cltv_df["T"],
                                       cltv_df["monetary"],
                                       time=month,
                                       freq="W",
                                       discount_rate=0.01)

    cltv = cltv.reset_index()
    cltv_final = cltv_df.reset_index().merge(cltv, on="Customer ID", how="left")

    # 5. CLTV'ye göre segmentler
    cltv_final["segment"] = pd.qcut(cltv_final["clv"], 4, labels=["D", "C", "B", "A"])
    cltv_final = cltv_final.sort_values("clv", ascending=False)
    return cltv_final, bgf


def main():
    parser = argparse.ArgumentParser(description="BG-NBD ve Gamma-Gamma ile CLTV tahmini")
    parser.add_argument("--data", required=True, help="online_retail_II.xlsx (veya aynı kolonlara sahip csv) yolu")
    parser.add_argument("--sheet", default="Year 2010-2011")
    parser.add_argument("--months", type=int, default=6, help="Kaç aylık CLTV hesaplanacak")
    parser.add_argument("--country", default=None, help="Sadece bu ülke (ör. 'United Kingdom')")
    parser.add_argument("--date", default=None, help="Analiz tarihi (YYYY-MM-DD). Boş: son tarih + 2 gün")
    parser.add_argument("--plot", action="store_true", help="Beklenen ve gerçek işlem sayısı grafiğini kaydet")
    args = parser.parse_args()

    df_ = load_data(args.data, args.sheet)
    analysis_date = pd.to_datetime(args.date) if args.date else None
    cltv_final, bgf = create_cltv_p(df_, month=args.months, analysis_date=analysis_date, country=args.country)

    print(f"Müşteri sayısı (en az 2 alışveriş): {len(cltv_final)}")
    print("\nEn yüksek CLTV'ye sahip 10 müşteri:")
    print(cltv_final[["Customer ID", "frequency", "monetary", "expected_purc_3_months", "clv", "segment"]].head(10))

    print("\nSegment özeti:")
    print(cltv_final.groupby("segment", observed=True).agg(
        customers=("clv", "count"),
        clv_mean=("clv", "mean"),
        clv_sum=("clv", "sum"),
        expected_purc_3_months=("expected_purc_3_months", "mean"),
    ).sort_index(ascending=False))

    cltv_final.to_csv(f"cltv_{args.months}_months.csv", index=False)
    print(f"\nSonuçlar cltv_{args.months}_months.csv dosyasına yazıldı.")

    if args.plot:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from lifetimes.plotting import plot_period_transactions
        plot_period_transactions(bgf)
        plt.tight_layout()
        plt.savefig("period_transactions.png", dpi=120)
        print("Grafik: period_transactions.png")


if __name__ == "__main__":
    main()
