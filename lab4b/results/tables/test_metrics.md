| Metoda | Średnie IoU | Średnie Dice | CPU [ms] | GPU [ms] |
| --- | ---: | ---: | ---: | ---: |
| GrabCut (lab A) | 0.6895 | 0.7779 | 1622.2 ± 1120.7 | 1622.2 ± 1120.7 |
| Ensemble ważony + morfo (lab A) | 0.7045 | 0.8028 | 1656.2 ± 1140.5 | 1656.2 ± 1140.5 |
| DeepLabV3-MobileNetV3-Large · zero-shot | 0.9499 | 0.9690 | 151.0 ± 29.8 | 23.2 ± 4.6 |
| DeepLabV3-MobileNetV3-Large · ZS próg stały 0.5 | 0.9499 | 0.9690 | 148.6 ± 32.5 | 21.6 ± 3.3 |
| DeepLabV3-MobileNetV3-Large · ZS próg dostrojony (0.5) | 0.9499 | 0.9690 | 139.0 ± 24.3 | 21.3 ± 3.1 |
| DeepLabV3-MobileNetV3-Large · fine-tuned | 0.9661 | 0.9800 | 49.2 ± 10.6 | 13.5 ± 2.2 |
| DeepLabV3-MobileNetV3-Large · fine-tuned + hybryda | 0.9662 | 0.9800 | 173.2 ± 34.1 | 159.5 ± 39.6 |
| YOLO11s-seg · zero-shot | 0.9134 | 0.9249 | 82.9 ± 9.3 | 19.8 ± 2.3 |
| YOLO11s-seg · ZS + hybryda | 0.9320 | 0.9432 | 222.3 ± 53.5 | 195.3 ± 62.4 |
| YOLO11s-seg · fine-tuned | 0.8678 | 0.9018 | 39.6 ± 7.4 | 20.4 ± 2.5 |
| YOLO11s-seg · fine-tuned + hybryda | 0.8954 | 0.9292 | 193.6 ± 47.1 | 197.7 ± 52.2 |
| U-Net-MobileNetV3-Large · bez fine-tuningu (enk. ImageNet) | 0.3416 | 0.4833 | 113.0 ± 2.1 | 17.6 ± 2.6 |
| U-Net-MobileNetV3-Large · fine-tuned | 0.9709 | 0.9824 | 112.7 ± 2.5 | 17.9 ± 1.9 |
| U-Net-MobileNetV3-Large · fine-tuned + hybryda | 0.9708 | 0.9823 | 217.9 ± 27.4 | 138.9 ± 37.1 |
| U-Net-ConvNeXt-T (VOC) · zero-shot | 0.9596 | 0.9751 | 155.2 ± 6.7 | 19.0 ± 3.4 |
| U-Net-ConvNeXt-T (VOC) · ZS + hybryda | 0.9609 | 0.9758 | 246.3 ± 22.6 | 140.6 ± 34.8 |
| U-Net-ConvNeXt-T (VOC) · fine-tuned | 0.9714 | 0.9822 | 143.2 ± 2.8 | 16.4 ± 2.5 |
| U-Net-ConvNeXt-T (VOC) · fine-tuned + hybryda | 0.9698 | 0.9813 | 238.0 ± 24.6 | 136.2 ± 29.6 |

Czas: średnia z 50 zdjęć testowych, każde zdjęcie 15 powtórzeń (po 3 wywołaniach rozgrzewki); ± to odchylenie standardowe średnich czasów poszczególnych zdjęć.
