from pathlib import Path

import pandas as pd
from collections import Counter
from itertools import combinations


# VERİYİ OKU
df = pd.read_csv(Path(__file__).resolve().parent / "armut_data.csv")


# HİZMET OLUŞTUR → "ServiceId_CategoryId"
df["Hizmet"] = df["ServiceId"].astype(str) + "_" + df["CategoryId"].astype(str)


# SEPET OLUŞTUR → "UserId_Yıl-Ay"
df["CreateDate"] = pd.to_datetime(df["CreateDate"])
df["SepetID"] = df["UserId"].astype(str) + "_" + df["CreateDate"].dt.to_period("M").astype(str)


# ADIM 1: PİVOT TABLE
# satır: sepet, sütun: hizmet, değer: 0 veya 1
pivot = df.groupby(["SepetID", "Hizmet"])["Hizmet"].count().unstack().fillna(0)
pivot = (pivot > 0).astype("int8")
print(pivot.iloc[:5, :5])

# ADIM 2: BİRLİKTELİK KURALLARI

# her sepetteki hizmetleri topla (2+ hizmet olanlar)
sepetler = []
for sid, row in pivot.iterrows():
    items = set(row[row == 1].index)
    if len(items) > 1:
        sepetler.append(items)

# Tekil hizmet destekleri tum sepetlerden hesaplanir (tek hizmetli sepetler dahil).
# Cift destekleri yalnizca en az iki hizmet iceren sepetlerden gelir.
tek = Counter()
cift = Counter()
for _, row in pivot.iterrows():
    items = set(row[row == 1].index)
    for item in items:
        tek[item] += 1
    if len(items) > 1:
        for pair in combinations(sorted(items), 2):
            cift[pair] += 1

# kuralları hesapla
toplam = len(pivot)
kurallar = []
for (a, b), n in cift.items():
    sup = n / toplam
    kurallar.append({"Onceki": a, "Sonraki": b, "support": sup, "confidence": n/tek[a], "lift": (n/tek[a]) / (tek[b]/toplam)})
    kurallar.append({"Onceki": b, "Sonraki": a, "support": sup, "confidence": n/tek[b], "lift": (n/tek[b]) / (tek[a]/toplam)})

rules = pd.DataFrame(kurallar)
if rules.empty:
    raise ValueError("Birliktelik kurali olusturulamadi; sepet ve hizmet verisini kontrol edin.")
rules = rules.sort_values(["lift", "confidence", "support"], ascending=False)
print(rules.head(10).to_string(index=False))


# ADIM 3: 2_0 İÇİN ÖNERİ
def arl_recommender(rules, hizmet, n=5):
    r = rules[rules["Onceki"] == hizmet].sort_values("lift", ascending=False)
    return list(r["Sonraki"].head(n))

print("\n2_0 için öneriler:", arl_recommender(rules, "2_0"))
