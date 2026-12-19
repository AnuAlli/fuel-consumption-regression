import re
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

LEAKAGE_COLUMNS = ['HWY (L/100 km)', 'COMB (L/100 km)', 'COMB (mpg)', 'EMISSIONS']
TARGET = 'FUEL CONSUMPTION'
NUMERIC = ['YEAR', 'ENGINE SIZE', 'CYLINDERS']
CATEGORICAL = ['MAKE', 'VEHICLE CLASS', 'FUEL', 'Transmission type']

def parse_transmission(value):
    """Split transmission code into alphabetic type and gear digits; preserve type meaning."""
    if pd.isna(value): return (np.nan, np.nan)
    m = re.fullmatch(r'\s*([A-Za-z]+)\s*(\d+)\s*', str(value))
    return (m.group(1).upper(), int(m.group(2))) if m else (np.nan, np.nan)

def prepare_data(df):
    out=df.copy()
    parsed=out['TRANSMISSION'].map(parse_transmission)
    out['Transmission type']=parsed.map(lambda x:x[0])
    out['Transmission gears']=parsed.map(lambda x:x[1])
    return out

def fit_models(df, test_size=.2, random_state=42):
    d=prepare_data(df).dropna(subset=[TARGET]).copy()
    # Explicit median/mode imputation is applied inside sklearn pipeline; OLS uses same imputed frame.
    nums=NUMERIC+['Transmission gears']; cats=CATEGORICAL
    for c in nums: d[c]=pd.to_numeric(d[c],errors='coerce').fillna(d[c].median())
    for c in cats: d[c]=d[c].fillna('Unknown').astype(str)
    y=d[TARGET].astype(float)
    Xa=sm.add_constant(d[NUMERIC].astype(float),has_constant='add')
    a=sm.OLS(y,Xa).fit()
    Xb=pd.get_dummies(d[nums+cats],columns=cats,dtype=float)
    Xb=sm.add_constant(Xb.astype(float),has_constant='add')
    b=sm.OLS(y,Xb).fit()
    X=d[nums+cats]
    pre=ColumnTransformer([('n',SimpleImputer(strategy='median'),nums),('c',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore')),cats)])
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size,random_state=random_state)
    sk=make_pipeline(pre,LinearRegression()).fit(Xtr,ytr)
    pred=sk.predict(Xte)
    test={'MAE':float(mean_absolute_error(yte,pred)),'RMSE':float(mean_squared_error(yte,pred)**.5),'R2':float(r2_score(yte,pred))}
    return {'A':a,'B':b,'sklearn':sk,'test':test,'n':len(d),'design':Xb.shape[1]-1}
