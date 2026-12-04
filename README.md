# Financial Prediction AI — v0.2

Een Python-leerproject voor het voorspellen van de omzet van een fictief bedrijf. Deze versie sluit de fase Linear Regression af.

## Wat doet het programma?

- Leest data/omzet.csv en berekent samenvattende statistieken en correlaties.
- Bewaart grafieken van advertentiebudget en websitebezoekers tegenover omzet.
- Deelt de maanden chronologisch op: 75% trainen en 25% testen (shuffle=False).
- Vergelijkt drie modellen op dezelfde testmaanden: laatste omzet, Linear Regression met budget, Linear Regression met budget + bezoekers.
- Berekent MAE en schrijft de testresultaten en een vergelijkingsgrafiek naar de map resultaten/.
- Controleert de handmatige regressieberekening met predict().

## Installeren en starten

Python 3 is vereist. Installeer de pakketten met:

    python3 -m pip install -r requirements.txt

Start daarna:

    python3 main.py

## Resultaten op de fictieve dataset

| Methode | MAE op maand 10-12 |
| --- | ---: |
| Basismodel (laatste bekende omzet) | €4.166,67 |
| Model 1 (advertentiebudget) | €482,51 |
| Model 2 (advertentiebudget + bezoekers) | €548,46 |

Model 1 heeft hier de laagste fout, maar de dataset telt slechts 12 fictieve maanden en 3 testmaanden.
Dit bewijst niet dat het model betrouwbaar zal voorspellen op echte bedrijfsgegevens.

## Bestanden

- main.py: analyse, training, voorspellingen en evaluatie
- data/omzet.csv: fictieve trainingsgegevens
- requirements.txt: benodigde Python-pakketten
- resultaten/: automatisch gegenereerde CSV en PNG-bestanden (niet gecommit)

## Beperkingen

- De getoonde resultaten zijn uitsluitend van fictieve gegevens.
- Toekomstige bezoekersaantallen mogen niet als input worden gebruikt als ze bij de voorspelling nog onbekend zijn (data leakage).
- Meer inputvariabelen zorgen niet automatisch voor een lagere voorspelfout.
- Het basismodel gebruikt de laatste trainingsomzet voor alle drie de testmaanden.

## Volgende fase

Neurale netwerken zelf programmeren met Python en NumPy: neuronen, gewichten, bias, loss, gradient descent en backpropagation. Daarna evolutionaire optimalisatie van netwerkarchitecturen.
