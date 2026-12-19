from pathlib import Path
from urllib.request import urlretrieve
URL='https://daxg39y63pxwu.cloudfront.net/hands-on-labs/3270/fuel-consumption-prediction-machine-learning-project/datasets/Fuel_Consumption_2000-2022.csv'
DEST=Path(__file__).resolve().parents[1]/'data/raw/Fuel_Consumption_2000-2022.csv'
if not DEST.exists():
    DEST.parent.mkdir(parents=True,exist_ok=True)
    urlretrieve(URL,DEST)
    print(f'Downloaded {DEST}')
else: print(f'Already exists: {DEST}')
