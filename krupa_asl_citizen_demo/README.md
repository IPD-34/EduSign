# Krupa ASL Citizen sign-to-text demo

Landmark-based ASL word recognition (pretrained ST-GCN, ASL Citizen baseline), with calibration, reliability evaluation and a webcam demo.

## Dependency (not included here)
These scripts import code from https://github.com/microsoft/ASL-citizen-code (MIT license): the ST-GCN folder (architecture.st_gcn, architecture.fc, architecture.network) and asl_citizen_dataset_pose. Clone that repo separately. model_local.py and dataset_local.py show the paths they expect.

## Not included (on purpose)
ASL Citizen videos, extracted landmarks, model weights and result CSVs. They stay local; the dataset licence has not been checked yet.
