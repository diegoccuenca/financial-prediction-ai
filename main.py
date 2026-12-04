"""Financial Prediction AI v0.2 — vergelijking van drie eenvoudige omzetmodellen.

Gebruikt fictieve maandgegevens uit data/omzet.csv.
Start met: python3 main.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "omzet.csv"
RESULTS_DIR = PROJECT_DIR / "resultaten"


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    # 1. Data inlezen en verkennen
    df = pd.read_csv(DATA_FILE)
    nodige_kolommen = {"advertentiebudget", "bezoekers", "omzet"}
    ontbrekend = nodige_kolommen - set(df.columns)
    if ontbrekend:
        raise ValueError(f"Ontbrekende kolommen in omzet.csv: {sorted(ontbrekend)}")
    if len(df) < 4:
        raise ValueError("Gebruik minstens 4 rijen, zodat er trainings- en testdata zijn.")

    print("\n=== DATA VERKENNEN ===")
    print(df.head())
    print(f"Gemiddelde omzet: €{df['omzet'].mean():.2f}")
    print(f"Hoogste omzet:    €{df['omzet'].max():.2f}")
    print(f"Laagste omzet:    €{df['omzet'].min():.2f}")
    print(f"Totale omzet:    €{df['omzet'].sum():.2f}")
    print(f"Correlatie budget/omzet:   {df['advertentiebudget'].corr(df['omzet']):.2f}")
    print(f"Correlatie bezoekers/omzet: {df['bezoekers'].corr(df['omzet']):.2f}")

    # 2. De twee bekende grafieken bewaren als PNG
    for kolom, bestandsnaam in [
        ("advertentiebudget", "budget_vs_omzet.png"),
        ("bezoekers", "bezoekers_vs_omzet.png"),
    ]:
        plt.figure(figsize=(7, 4))
        plt.scatter(df[kolom], df["omzet"])
        plt.title(f"{kolom.capitalize()} versus omzet")
        plt.xlabel(kolom.capitalize())
        plt.ylabel("Omzet (€)")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / bestandsnaam, dpi=160)
        plt.close()

    # 3. Dezelfde chronologische train/test-split voor beide modellen
    X = df[["advertentiebudget"]]
    y = df["omzet"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, shuffle=False
    )

    X_nieuw = df[["advertentiebudget", "bezoekers"]]
    X_train2 = X_nieuw.loc[X_train.index]
    X_test2 = X_nieuw.loc[X_test.index]

    # 4. Model 1: regressie met alleen advertentiebudget
    test_model = LinearRegression()
    test_model.fit(X_train, y_train)
    test_voorspellingen = test_model.predict(X_test)
    test_fout = mean_absolute_error(y_test, test_voorspellingen)

    # 5. Model 2: regressie met budget én bezoekers
    test_model2 = LinearRegression()
    test_model2.fit(X_train2, y_train)
    test_voorspellingen2 = test_model2.predict(X_test2)
    test_fout2 = mean_absolute_error(y_test, test_voorspellingen2)

    # 6. Basismodel: blijf de laatst bekende trainingsomzet voorspellen
    laatste_omzet = y_train.iloc[-1]
    basis_voorspellingen = np.full(len(y_test), laatste_omzet)
    basis_fout = mean_absolute_error(y_test, basis_voorspellingen)

    print("\n=== STAP 11/12: MODELLEN VERGELIJKEN ===")
    print(f"Basismodel:       €{basis_fout:.2f}")
    print(f"Testfout model 1: €{test_fout:.2f}")
    print(f"Testfout model 2: €{test_fout2:.2f}")

    # 7. Stap 12: voorspellingen naast de werkelijke omzet zetten
    testmaanden = (
        df.loc[y_test.index, "maand"].to_numpy()
        if "maand" in df.columns
        else y_test.index.to_numpy() + 1
    )
    vergelijking = pd.DataFrame({
        "maand": testmaanden,
        "werkelijke_omzet": y_test.to_numpy(),
        "basismodel": basis_voorspellingen,
        "model_1_budget": test_voorspellingen,
        "model_2_budget_bezoekers": test_voorspellingen2,
    })
    for naam in ["basismodel", "model_1_budget", "model_2_budget_bezoekers"]:
        vergelijking[f"fout_{naam}"] = (
            vergelijking["werkelijke_omzet"] - vergelijking[naam]
        ).abs()

    print("\n=== VOORSPELLINGEN PER TESTMAAND ===")
    print(vergelijking.round(2).to_string(index=False))
    vergelijking.to_csv(RESULTS_DIR / "vergelijking_testmaanden.csv", index=False)

    # 8. Het beste model aanwijzen op basis van deze kleine test
    fouten = {
        "Basismodel": basis_fout,
        "Model 1 (budget)": test_fout,
        "Model 2 (budget + bezoekers)": test_fout2,
    }
    beste_model = min(fouten, key=fouten.get)
    print(f"\nLaagste MAE op deze testset: {beste_model}")
    print("Let op: slechts drie fictieve testmaanden; geen bewijs voor echte prestaties.")

    # 9. De resultaten als grafiek bewaren
    plt.figure(figsize=(9, 5))
    plt.plot(testmaanden, y_test.to_numpy(), "o-", label="Werkelijk")
    plt.plot(testmaanden, basis_voorspellingen, "o--", label="Basismodel")
    plt.plot(testmaanden, test_voorspellingen, "o--", label="Model 1")
    plt.plot(testmaanden, test_voorspellingen2, "o--", label="Model 2")
    plt.xlabel("Maand")
    plt.ylabel("Omzet (€)")
    plt.title("Echte omzet versus voorspellingen")
    plt.xticks(testmaanden)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "modelvergelijking.png", dpi=160)
    plt.close()

    # 10. Handmatige regressieformule vergelijken met predict()
    nieuwe_data = pd.DataFrame({
        "advertentiebudget": [4000],
        "bezoekers": [8000],
    })
    a, b = test_model2.coef_
    c = test_model2.intercept_
    omzet_voorspelling = 4000 * a + 8000 * b + c
    voorspelling_ai = test_model2.predict(nieuwe_data)[0]
    print("\n=== HANDMATIGE CONTROLE ===")
    print(f"Zelf berekend: €{omzet_voorspelling:.2f}")
    print(f"Met predict(): €{voorspelling_ai:.2f}")
    assert np.isclose(omzet_voorspelling, voorspelling_ai)
    print("Controle geslaagd. Bestanden staan in de map 'resultaten/'.")


if __name__ == "__main__":
    main()
