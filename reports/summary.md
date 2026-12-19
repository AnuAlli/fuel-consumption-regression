# Analysis summary

Dataset: 22,556 rows, 0 missing cells, 1 duplicate rows.

Among makes with at least 100 vehicles, **Honda** has the largest share below 8.0 L/100 km (31.4%). Engine size correlation with target: 0.822.

Model A OLS R² 0.6882, adjusted R² 0.6881. Model B OLS R² 0.8780, adjusted R² 0.8773. Held-out sklearn metrics: MAE 0.929, RMSE 1.244, R² 0.8719.

Derived highway/combined consumption, mpg and emissions columns were excluded to prevent target leakage. MODEL was excluded as a high-cardinality identifier. OLS Model B may be ill-conditioned due to correlated vehicle categories and numeric features; coefficients are not causal.
