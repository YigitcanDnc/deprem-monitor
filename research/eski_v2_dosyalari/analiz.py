import json

with open('fay_anatomisi.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# En düşük ve en yüksek mad_std değerleri
items = [(k, v['median_b'], v['mad_std'], v['n_windows']) for k, v in data.items()]
items.sort(key=lambda x: x[2])

print("En kararlı (düşük MAD) 5 grid:")
for item in items[:5]:
    print(f"  {item[0]}: median_b={item[1]}, mad_std={item[2]}, n={item[3]}")

print("\nEn gürültülü (yüksek MAD) 5 grid:")
for item in items[-5:]:
    print(f"  {item[0]}: median_b={item[1]}, mad_std={item[2]}, n={item[3]}")

print("\n--- Hedef Fay Kontrolü ---")
# Maraş ve Elazığ tahmini merkez gridleri
for target in ['37.5,37.0', '38.0,39.0', '38.5,39.0', '38.0,38.5']:
    if target in data:
        print(f"  Bulundu! {target} -> median_b={data[target]['median_b']}, mad_std={data[target]['mad_std']}, n={data[target]['n_windows']}")
    else:
        print(f"  UYARI: {target} gridi 61'lik listeye girememiş (Elenmiş).")