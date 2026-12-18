Dla każdej sieci osobno stroimy na **200** losowych zdjęciach z val ten sam pipeline:

1. **Próg** na mapie P(pet)
2. **Morfologia** — domknięcie szczelin i wypełnienie dziur (jak w ensemble z lab A)
3. **GrabCut** inicjowany maską (pasmo niepewności + liczba iteracji)

| Sieć | Próg | Zamknięcie (uł. min. boku) | Maks. dziura (uł. pow.) | Pasmo GrabCut [px] | Iteracje |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepLab | 0.5 | 0.01 | 0.005 | 7 | 3 |
| YOLO-seg | 0.35 | 0.01 | 0.005 | 3 | 5 |
| U-Net | 0.5 | 0.005 | 0.001 | 3 | 3 |

Szczegóły maszynowe: `results/hybrid_params.json`.
