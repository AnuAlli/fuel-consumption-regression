from pathlib import Path
import sys, json
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from fuel_consumption.modeling import *

def main():
 p=ROOT/'data/raw/Fuel_Consumption_2000-2022.csv'; out=ROOT/'reports'; figs=out/'figures'; figs.mkdir(parents=True,exist_ok=True)
 d=pd.read_csv(p); x=prepare_data(d)
 # share below threshold for makes with >=100 rows
 shares=d.assign(low=d[TARGET]<8).groupby('MAKE').agg(n=('low','size'),share=('low','mean')).query('n >= 100').sort_values('share')
 fig,ax=plt.subplots(figsize=(10,6)); shares.share.plot.barh(ax=ax); ax.set_xlabel('Share below 8.0 L/100 km'); fig.tight_layout(); fig.savefig(figs/'make_low_consumption_share.png',dpi=150); plt.close(fig)
 fig,ax=plt.subplots(figsize=(7,5)); sns.scatterplot(data=d,x='ENGINE SIZE',y=TARGET,alpha=.25,s=12,ax=ax); ax.set_title(f"Engine size vs city consumption (r={d['ENGINE SIZE'].corr(d[TARGET]):.3f})"); fig.tight_layout(); fig.savefig(figs/'engine_size_scatter.png',dpi=150); plt.close(fig)
 n=d.select_dtypes(include='number').drop(columns=LEAKAGE_COLUMNS,errors='ignore'); samp=n.sample(min(2500,len(n)),random_state=42); fig,ax=plt.subplots(figsize=(8,6)); sns.heatmap(samp.corr(),annot=True,fmt='.2f',cmap='vlag',center=0,ax=ax); fig.tight_layout(); fig.savefig(figs/'numeric_correlation.png',dpi=150); plt.close(fig)
 res=fit_models(d)
 metrics={'rows':len(d),'missing_cells':int(d.isna().sum().sum()),'duplicate_rows':int(d.duplicated().sum()),'make_min_sample':100,'top_make':shares.share.idxmax(),'top_make_share':float(shares.share.max()),'engine_consumption_correlation':float(d['ENGINE SIZE'].corr(d[TARGET])),'model_a':{'R2':float(res['A'].rsquared),'Adjusted_R2':float(res['A'].rsquared_adj)},'model_b':{'R2':float(res['B'].rsquared),'Adjusted_R2':float(res['B'].rsquared_adj)},'sklearn_test':res['test'],'n_model_rows':res['n']}
 (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
 pd.DataFrame([{'model':'A OLS numeric','R2':metrics['model_a']['R2'],'Adjusted R2':metrics['model_a']['Adjusted_R2']},{'model':'B OLS categorical + numeric','R2':metrics['model_b']['R2'],'Adjusted R2':metrics['model_b']['Adjusted_R2']},{'model':'Sklearn test split','R2':res['test']['R2'],'Adjusted R2':np.nan,'MAE':res['test']['MAE'],'RMSE':res['test']['RMSE']}]).to_csv(out/'model_comparison.csv',index=False)
 (out/'summary.md').write_text(f"""# Analysis summary\n\nDataset: {len(d):,} rows, {d.isna().sum().sum()} missing cells, {d.duplicated().sum()} duplicate rows.\n\nAmong makes with at least 100 vehicles, **{shares.share.idxmax()}** has the largest share below 8.0 L/100 km ({shares.share.max():.1%}). Engine size correlation with target: {metrics['engine_consumption_correlation']:.3f}.\n\nModel A OLS R² {metrics['model_a']['R2']:.4f}, adjusted R² {metrics['model_a']['Adjusted_R2']:.4f}. Model B OLS R² {metrics['model_b']['R2']:.4f}, adjusted R² {metrics['model_b']['Adjusted_R2']:.4f}. Held-out sklearn metrics: MAE {res['test']['MAE']:.3f}, RMSE {res['test']['RMSE']:.3f}, R² {res['test']['R2']:.4f}.\n\nDerived highway/combined consumption, mpg and emissions columns were excluded to prevent target leakage. MODEL was excluded as a high-cardinality identifier. OLS Model B may be ill-conditioned due to correlated vehicle categories and numeric features; coefficients are not causal.\n""")
if __name__=='__main__': main()
