from xgboost import XGBClassifier

def create_model():

    model = XGBClassifier(
        n_estimators=300,
        max_depth=7,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.8,
        eval_metric="logloss"
    )

    return model