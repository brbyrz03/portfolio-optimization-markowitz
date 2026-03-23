# Portfolio Optimization (Markowitz Model)

Kullanıcıdan alınan hisseler için **Markowitz Portföy Teorisi** uygulayan bir Python projesi.
- Verileri `yfinance` ile indirir
- Günlük getirilerden kovaryans ve beklenen getiriyi hesaplar
- **Etkin Sınır (Efficient Frontier)** ve **Maksimum Sharpe** portföyünü bulur
- Grafik ve çıktı dosyaları `out/` klasörüne kaydedilir

## Hızlı Başlangıç

```bash
# 1) Ortam
python -m venv .venv && . .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2) Çalıştır
python portfolio_opt.py --tickers AAPL MSFT NVDA --start 2022-01-01 --end 2025-09-01 --rf 0.03 --plot

# 3) Sonuçlar
# - out/efficient_frontier.png
# - out/weights_max_sharpe.csv
# - out/weights_min_variance.csv
# - out/summary.json
```

> Not: BIST hisseleri için Yahoo Finance ticker'larını (ör. `GARAN.IS`, `AKBNK.IS`) kullanın.

## Argümanlar

```
--tickers        Bir veya daha fazla sembol (boşlukla ayırın)
--start          Başlangıç tarihi (YYYY-MM-DD)
--end            Bitiş tarihi (YYYY-MM-DD)
--rf             Yıllık risksiz faiz (varsayılan 0.02)
--allow-short    Kısa pozisyona izin ver (varsayılan: hayır)
--plot           Grafik üret (efficient frontier)
--save-returns   Getiri serilerini CSV olarak out/ klasörüne kaydet
```

## İçerik
- `portfolio_opt.py` — ana betik
- `requirements.txt` — bağımlılıklar
- `examples/example_tickers.txt` — örnek semboller
- `out/` — çıktı klasörü

## Teori (Kısaca)
- Beklenen yıllık getiri: \( \mu = 252 \cdot E[r_d] \)
- Kovaryans: \( \Sigma = 252 \cdot Cov(r_d) \)
- Portföy varyansı: \( \sigma_p^2 = w^T \Sigma w \)
- Sharpe oranı: \( (w^T\mu - r_f) / \sqrt{w^T\Sigma w} \)

## Uyarı
Bu çalışma eğitim amaçlıdır. Gerçek yatırım kararları için uygun değildir.
