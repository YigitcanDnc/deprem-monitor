# Faz 3 Nedensel LANL Özellik Mühendisliği & ETAS Molchan Backtest Raporu

- **Tarih Aralığı:** `2021-01-01` → `2026-11-01` (427 adım × 5 gün = **69.98 ay**)
- **Parametreler:** Sabit `0.25°` düğümler (1551 aday) | Canlı pencere: `N_live=60 / 180 gün` | Artçı temizleme: Uhrhammer (1986) forward-only
- **Toplam Düğüm-Pencere:** 486,999 | **Aktif (`N_live>=60`):** 57,794 | **Bağımsız `M >= 5.0` Ana Şok:** **39**
- **Çalışma Süresi:** 142.5 sn

## 1. Boş Modeller (`M >= 5.0` declustered)
| Boş Model | `tau` | `nu` | İsabet | Skill (`1-tau-nu`) | `p-value` |
|---|---:|---:|---:|---:|---:|
| Aktif (`N>=60`) — Naif `M>=4.0 (30g)` | 0.1362 | 0.6045 | 354/895 | +0.2593 | 0.00000 |
| Tüm TR — Naif `M>=4.0 (30g)` | 0.0589 | 0.8336 | 439/2638 | +0.1075 | 0.00000 |
| Tüm TR — Salt Aktivite `N>=60` | 0.1187 | 0.6607 | 895/2638 | +0.2206 | 0.00000 |
| Event-Level (Silindir Birliği) — Naif `M>=4.0` | 0.2218 | 0.6154 | 15/39 | +0.1628 | 0.01586 |
| Event-Level (Silindir Birliği) — Salt Aktivite `N>=60` | 0.3364 | 0.4359 | 22/39 | +0.2277 | 0.00290 |

## 2. Tekil Özellikler, Faz 2 `Z`-Skoru ve Faz 3 Sıra-Topluluğu — Molchan AUC Kıyaslaması
| Model / Özellik | Kapsam | Aktif AUC (Skill) | Tüm TR AUC (Skill) | Event-Level AUC (Skill) |
|---|---|---:|---:|---:|
| Faz 2 Z-Skoru | Aktif (`N>=60`) | 0.4498 (+0.0502) | 0.3877 (+0.1123) | 0.3614 (+0.1386) |
| Faz 2 Gamma p_drop | Aktif (`N>=60`) | 0.4357 (+0.0643) | 0.3871 (+0.1129) | 0.3628 (+0.1372) |
| ETAS Tetiklenme (etas_log_ratio) | Tüm TR | 0.3456 (+0.1544) | 0.4164 (+0.0836) | 0.4292 (+0.0708) |
| LANL STA/LTA (30g / 180g) | Tüm TR | 0.6151 (-0.1151) | 0.5207 (-0.0207) | 0.5756 (-0.0756) |
| LANL Benioff Enerji Oranı (30g/180g) | Tüm TR | 0.5781 (-0.0781) | 0.5285 (-0.0285) | 0.5325 (-0.0325) |
| LANL Olaylar Arası Süre CV | Tüm TR | 0.4853 (+0.0147) | 0.4231 (+0.0769) | 0.4637 (+0.0363) |
| LANL Sessizlik Oranı | Tüm TR | 0.4369 (+0.0631) | 0.4776 (+0.0224) | 0.4510 (+0.0490) |
| LANL Q90 Büyüklük Fazlası | Tüm TR | 0.3733 (+0.1267) | 0.4071 (+0.0929) | 0.4680 (+0.0320) |
| Faz 3 Sıra-Topluluğu (Z+ETAS+LANL) | Aktif (`N>=60`) | 0.4782 (+0.0218) | 0.3888 (+0.1112) | 0.3871 (+0.1129) |

## 3. Eşleşmiş `tau` (`0.05, 0.10, 0.20, 0.30`) Skill Kıyaslaması (Aktif Pencere Evreni)
| Model / Özellik | `tau≈0.05` Skill (`nu`) | `tau≈0.10` Skill (`nu`) | `tau≈0.20` Skill (`nu`) | `tau≈0.30` Skill (`nu`) |
|---|---:|---:|---:|---:|
| Faz 2 Z-Skoru | +0.110 (0.835) | +0.122 (0.773) | +0.129 (0.666) | +0.100 (0.594) |
| Faz 2 Gamma p_drop | +0.106 (0.839) | +0.115 (0.780) | +0.129 (0.666) | +0.106 (0.589) |
| ETAS Tetiklenme (etas_log_ratio) | +0.080 (0.865) | +0.113 (0.782) | +0.209 (0.586) | +0.215 (0.479) |
| LANL STA/LTA (30g / 180g) | -0.044 (0.989) | -0.078 (0.973) | -0.117 (0.909) | -0.128 (0.822) |
| LANL Benioff Enerji Oranı (30g/180g) | -0.025 (0.970) | -0.026 (0.921) | +0.029 (0.765) | -0.006 (0.701) |
| LANL Olaylar Arası Süre CV | +0.042 (0.903) | +0.070 (0.825) | +0.065 (0.730) | +0.027 (0.667) |
| LANL Sessizlik Oranı | +0.085 (0.860) | +0.074 (0.821) | +0.056 (0.739) | +0.078 (0.617) |
| LANL Q90 Büyüklük Fazlası | +0.035 (0.909) | +0.072 (0.839) | +0.140 (0.644) | +0.198 (0.496) |
| Faz 3 Sıra-Topluluğu (Z+ETAS+LANL) | -0.030 (0.975) | -0.037 (0.932) | -0.009 (0.803) | +0.015 (0.679) |

## 4. Sıkı Nedensel ML (`LogisticRegression`, Out-of-Sample `N_olay=30`)
| Model (Eşit OOS Dönemi) | Aktif AUC (Skill) | Tüm TR AUC (Skill) | Event-Level AUC (Skill) |
|---|---:|---:|---:|
| Faz 3 Nedensel ML (OOS) | 0.4309 (+0.0691) | 0.3629 (+0.1371) | 0.3015 (+0.1985) |
| Faz 3 Sıra-Topluluğu (OOS) | 0.4881 (+0.0119) | 0.3659 (+0.1341) | 0.3332 (+0.1668) |
| Faz 2 Z-Skoru (OOS) | 0.4461 (+0.0539) | 0.3637 (+0.1363) | 0.2958 (+0.2042) |
| ETAS Tetiklenme (OOS) | 0.3529 (+0.1471) | 0.3991 (+0.1009) | 0.3952 (+0.1048) |

### Son Genişleyen Pencere ML Katsayıları (`2026-09-17`, N=54,042, Pozitif=766)
| Özellik | Standartlaştırılmış Katsayı |
|---|---:|
| `sta_lta_30_180` | -0.3975 |
| `etas_log_ratio` | +0.3368 |
| `mag_q90_excess` | +0.3080 |
| `benioff_ratio_30_180` | -0.1783 |
| `iet_quiescence_ratio` | +0.1032 |
| `iet_cv` | -0.0444 |
| `neg_z` | -0.0154 |

## 5. Bilimsel Yorum (Faz 2 → Faz 3)
- **Aktif düğümlerde en yüksek pencere becerisi:** `ETAS Tetiklenme (etas_log_ratio)` (`AUC=0.3456`, `Area Skill=+0.1544` — Faz 2 `Z`-Skoru: `AUC=0.4498`, `Area Skill=+0.0502`).
- **Olay bazlı (Event-Level) en yüksek beceri:** `Faz 2 Z-Skoru` (`AUC=0.3614`, `Area Skill=+0.1386`).
- **Politika Notu:** LANL çoklu pencere ve ETAS özellikleri artçı/ön-küme ve enerji hızı bilgisini eklese de, sistem Faz 2/Faz 3 doğrulama sınırları içinde yalnızca **istatistiksel izleme ve araştırma metriği** olarak değerlendirilir; deprem tahmini veya erken uyarı iddiası taşımaz.
