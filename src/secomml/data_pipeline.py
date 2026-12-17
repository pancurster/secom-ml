from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold

from secomml.config_loader import load_config
from secomml.data_cleaning import (DropColumns, MaxNanThreshold, MaxConstThreshold)

cfg = load_config()

def secom_create_cleanup_pipe(config=None, output='pandas'):
    return Pipeline([
        ('column_drop', DropColumns(columns=['timestamp'])),
        ('ths_variance_drop', VarianceThreshold(threshold=0.0)),
        ('ths_nan_drop', MaxNanThreshold(threshold=0.8)),
        ('imputer', SimpleImputer(strategy='median')),
        ('ths_const_drop', MaxConstThreshold(threshold=0.98))
    ]).set_output(transform=output)

def secom_simple_imputer(df, strategy='mean'):
    return SimpleImputer(strategy=strategy).set_output(transform='pandas').fit_transform(df)

def secom_standard_scaler(df):
    return StandardScaler().set_output(transform='pandas').fit_transform(df)

def secom_minmax_scaler(df, feature_range=(0,1)):
    return MinMaxScaler(feature_range=feature_range).set_output(transform='pandas').fit_transform(df)

def secom_normalizer_scaler(df, norm='l2'):
    return Normalizer(norm=norm).set_output(transform='pandas').fit_transform(df)

def secom_drop_zero_variance_features(df):
    return VarianceThreshold(threshold=0.0).set_output(transform='pandas').fit_transform(df)

def secom_drop_ths_variance_features(df, threshold=0.0):
    return VarianceThreshold(threshold=threshold).set_output(transform='pandas').fit_transform(df)

cv5 = StratifiedKFold(
    n_splits=cfg.data.cv_folds,
    shuffle=cfg.data.cv_shuffle,
    random_state=cfg.project.random_seed
)

cv3 = StratifiedKFold(
    n_splits=3,
    shuffle=cfg.data.cv_shuffle,
    random_state=cfg.project.random_seed
)