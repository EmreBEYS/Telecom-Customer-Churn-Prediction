# Öznitelik Mühendisliği

| Öznitelik | Matematiksel/iş tanımı |
|---|---|
| TenureGroup | Abonelik ayının 0–12, 13–24, 25–36, 37–48, 49–60, 61+ dilimi. |
| TotalServices | `Yes` olan sekiz hizmet göstergesinin toplamı. |
| AverageMonthlySpend | `TotalCharges / tenure`; tenure=0 ise güncel aylık ücret. |
| HasSecurityService | OnlineSecurity=Yes göstergesi. |
| HasStreamingService | StreamingTV veya StreamingMovies=Yes. |
| HasSupportService | TechSupport=Yes göstergesi. |
| IsMonthToMonth | Aylık sözleşme göstergesi. |
| IsAutomaticPayment | Ödeme yöntemi otomatik talimat içerir. |
| ChargesPerService | `MonthlyCharges / max(TotalServices, 1)`. |
| BillingDifference | `TotalCharges − MonthlyCharges × tenure`. |

Transformer hedef değişkeni görmez ve eğitim/tahmin sırasında aynı dönüşümü uygular. Bu özelliklerin yararı varsayılmaz; doğrulama bölümünde ölçülür.

