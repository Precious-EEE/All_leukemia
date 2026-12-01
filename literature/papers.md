# Literature: ALL detection from blood smear images

Found with Consensus (Nov 2026). BibTeX keys refer to `paper/references.bib`.
**Before submitting:** complete the author lists, volume, pages and DOI from each link.

## Reviews
| Key | Paper | Venue | Notes for our paper |
|---|---|---|---|
| das2022review | [A Systematic Review on Recent Advancements in Deep and Machine Learning Based Detection and Classification of ALL](https://consensus.app/papers/details/w:eabaf766-5208-4806-9874-b3728b848d64/) | IEEE Access 2022 | Taxonomy of segmentation and classification approaches |
| mustaqim2023subtypes | [Deep Learning for the Detection of ALL Subtypes on Microscopic Images: A Systematic Literature Review](https://consensus.app/papers/details/w:bdd024e7-a5ca-4f42-af5f-5da037d46f4a/) | IEEE Access 2023 | 65 papers (2018-22); limited subtype data is an open issue |
| rafif2026review | [ALL Detection from Smear Images Using Deep Learning: A Review](https://consensus.app/papers/details/w:b2270253-71b0-4f32-9ac5-6efb57a62f00/) | BIOXPLORE 2026 | **Key motivation:** says validation is weak and calls for multi-institution data and rigorous cross-validation |

## Methods (baselines and reported numbers)
| Key | Paper | Method | Data | Reported result |
|---|---|---|---|---|
| jha2019mutual | [Mutual Information based hybrid model and deep learning...](https://consensus.app/papers/details/w:3da20501-b263-4458-ba8c-8baa4d31f087/) | MI segmentation + optimiser-tuned (sine-cosine) deep CNN | ALL-IDB2 | 98.7% acc |
| sampathila2022allnet | [Customized Deep Learning Classifier (ALLNET)](https://consensus.app/papers/details/w:8c192ca8-5ba7-48a3-a936-aafeb8b82fdf/) | Custom CNN | Open-source smear images | 95.5% acc |
| abunadi2022multimethod | [Multi-Method Diagnosis of Blood Microscopic Sample...](https://consensus.app/papers/details/w:c0ed8fce-cec9-4010-8e8f-2083e51a61c3/) | LBP/GLCM/FCH + ANN/SVM; CNN + SVM | ALL-IDB1/2 | up to **100%** (leakage suspect) |
| saeed2022attention | [A Deep Learning-Based Approach for the Diagnosis of ALL](https://consensus.app/papers/details/w:1bd9f373-bfe7-4702-8508-f282d5a4e66d/) | Multi-attention EfficientNetV2S/B3 | Smear images | 99.73% |
| gokulkrishnan2023resnet | [DL-Based Analysis of Blood Smear Images for Detection of ALL](https://consensus.app/papers/details/w:dc86cc2e-edc6-4416-8ab3-5a5e81a655b9/) | Colour-threshold segmentation + ResNet-50/101 | 4-class ALL | >98% |
| perveen2024ensemble | [Framework for Early Detection of ALL and Its Subtypes... Deep Ensemble](https://consensus.app/papers/details/w:3eb8f309-dd28-4b65-8380-d7f74a36dd30/) | ResNet-152 weighted ensemble | PBS 4-class | 99.95% |
| himel2024fusion | [Feature Fusion Based Ensemble of Deep Networks for Acute Leukemia](https://consensus.app/papers/details/w:3abb8d3c-74a6-401b-b57d-ab840afb4fad/) | EfficientNetB7 + MobileNetV3 fusion | ALL-IDB1/2, ASH | 99.3%, AUC 0.997 |
| anand2025deep | [DL model for early ALL detection using microscopic images](https://consensus.app/papers/details/w:5bf598c9-aa27-487e-b65c-1a502214b9be/) | Tuned 13-conv CNN | Microscopic images | 0.96 acc |
| das2025mobilenet | [An efficient DL system for automatic detection of ALL](https://consensus.app/papers/details/w:935fe2fe-d822-4ed8-8f04-29e76d65b093/) | MobileNetV2 + ShuffleNet | ALL-IDB1/2 | 99.07% / 98.46% |
| mitu2025uncertainty | [Hybrid DL with Uncertainty Quantification for Robust Detection of ALL](https://consensus.app/papers/details/w:c7dd60cc-6f0d-4cc3-9c65-39ed0cda06db/) | CNN-GRU ensemble + uncertainty | ALL-IDB1/2 | 99.67% (**closest to our work**: uncertainty is measured but not used to make decisions) |
| prasad2026vgg | [Enhanced VGG-Based Hybrid + Novel K-Means Segmentation](https://consensus.app/papers/details/w:05aee6d7-9b77-4054-a8f1-a1ea2d339a8b/) | K-means segmentation + VGG with residual/attention | ALL-IDB (260 images) | 98.5%, MCC 0.96 |
| waqar2026hmscam | [Multiscale contextual attention network...](https://consensus.app/papers/details/w:f278b626-c1b6-4d6f-a5d0-168bba16c7d4/) | ResNet50 + HMSCAM | 3,256 PBS images / 89 patients | 96.5% binary, 93.5% for 4 classes |

## The gap we target
1. Near-100% accuracies on tiny datasets with image-level splits, which suggests patient leakage.
2. Almost no external (cross-dataset) validation.
3. Calibration is rarely reported, and uncertainty is never tied to a clinical action such as referral.
