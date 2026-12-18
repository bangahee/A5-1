"""
verify_pipeline.py
==================
실제 데이터(finance_data.csv)로 프로젝트의 모든 Pipeline이 정상적으로 fit / predict 되는지
확인하고, 그 결과를 reports/pipeline_check.txt 에 저장합니다.

각 Pipeline마다 다음을 검사합니다.

* Train Set(8,000명)으로 fit → Test Set(2,000명)으로 predict 가 에러 없이 끝나는가
* 예측 개수가 Test 크기(2,000)와 같고 NaN이 없는가
* 분류 모델의 predict_proba 가 0~1 범위이고, predict 가 0/1 값만 내는가
* 전처리 후 피처 개수 (ColumnTransformer 출력)
* 데이터 누수 점검: StandardScaler의 평균이 Train 평균과 같고 Test 평균과는 다른가

사용법:
    python data_gen.py            # 최초 1회
    python verify_pipeline.py
    python verify_pipeline.py --seed 7
"""

import argparse
import time

import numpy as np

from pipeline.config import CLF_TARGET, REG_TARGET, REPORTS_DIR, RANDOM_STATE
from pipeline.data import load_data, split_data, xy
from pipeline.metrics import load_json
from pipeline.models import build_logreg, build_random_forest, build_regressor


def preprocess_steps(model):
    """일반 Pipeline과 SMOTE용으로 펼친 imblearn Pipeline 모두에서 (engineer, columns)를 꺼냅니다."""
    steps = model.named_steps
    if "preprocess" in steps:
        steps = steps["preprocess"].named_steps
    return steps["features"], steps["columns"]


def check(name, model, X_train, y_train, X_test, task):
    start = time.time()
    model.fit(X_train, y_train)
    pred = np.asarray(model.predict(X_test), dtype=float)
    elapsed = time.time() - start

    engineer, columns = preprocess_steps(model)
    X_train_fe = engineer.transform(X_train)
    n_features = columns.transform(X_train_fe).shape[1]
    scaler = columns.named_transformers_["num"].named_steps["scaler"]
    num_cols = engineer.numeric_columns()
    train_mean = X_train_fe[num_cols].mean().to_numpy()
    test_mean = engineer.transform(X_test)[num_cols].mean().to_numpy()

    checks = {
        "예측 개수 = Test 크기": len(pred) == len(X_test),
        "예측에 NaN 없음": not np.isnan(pred).any(),
        "스케일러 평균 = Train 평균": bool(np.allclose(scaler.mean_, train_mean)),
        "스케일러 평균 ≠ Test 평균": not np.allclose(scaler.mean_, test_mean),
    }
    if task == "clf":
        proba = model.predict_proba(X_test)[:, 1]
        checks["predict 값이 0/1"] = set(np.unique(pred)) <= {0.0, 1.0}
        checks["predict_proba 0~1"] = bool(((proba >= 0) & (proba <= 1)).all())
        sample = f"연체 확률(점수) 앞 3명: {np.round(proba[:3], 4).tolist()}"
    else:
        sample = f"신용 점수 예측 앞 3명: {np.round(pred[:3], 1).tolist()}"

    ok = all(checks.values())
    lines = [f"[{'OK' if ok else 'FAIL'}] {name}",
             f"    fit + predict {elapsed:.2f}초 | Train {len(X_train):,}명 → Test 예측 {len(pred):,}개"
             f" | 전처리 후 피처 {n_features}개",
             f"    {sample}"]
    lines += [f"    {'✔' if v else '✘'} {k}" for k, v in checks.items()]
    return ok, lines


def main(seed=RANDOM_STATE, verbose=True):
    train_df, test_df = split_data(load_data(), seed)
    Xr_train, yr_train = xy(train_df, REG_TARGET)
    Xr_test, _ = xy(test_df, REG_TARGET)
    Xc_train, yc_train = xy(train_df, CLF_TARGET)
    Xc_test, _ = xy(test_df, CLF_TARGET)

    ens_path = REPORTS_DIR / "ensemble_metrics.json"
    rf_params = load_json("ensemble_metrics.json")["best_params"] if ens_path.exists() else {}

    cases = [
        ("회귀 · Ridge (alpha=1)", build_regressor("ridge", 1, seed), "reg"),
        ("회귀 · Lasso (alpha=0.1)", build_regressor("lasso", 0.1, seed), "reg"),
        ("분류 · 로지스틱 회귀 (처리 없음)", build_logreg("none", seed), "clf"),
        ("분류 · 로지스틱 회귀 (class_weight)", build_logreg("balanced", seed), "clf"),
        ("분류 · 로지스틱 회귀 (SMOTE, imblearn Pipeline)", build_logreg("smote", seed), "clf"),
        ("분류 · Random Forest (GridSearchCV 최적 파라미터)", build_random_forest(seed, **rf_params), "clf"),
    ]

    out = [f"=== Pipeline fit / predict 동작 확인 (seed={seed}) ===",
           f"Train {len(train_df):,}명 (연체 {int(yc_train.sum())}명) / Test {len(test_df):,}명", ""]
    all_ok = True
    for name, model, task in cases:
        X_train, y_train, X_test = (Xr_train, yr_train, Xr_test) if task == "reg" else (Xc_train, yc_train, Xc_test)
        ok, lines = check(name, model, X_train, y_train, X_test, task)
        all_ok &= ok
        out += lines + [""]
    out.append(f"결과: {len(cases)}개 Pipeline 중 {'모두 통과' if all_ok else '실패 있음'}")

    text = "\n".join(out)
    if verbose:
        print(text)
    (REPORTS_DIR / "pipeline_check.txt").write_text(text + "\n", encoding="utf-8")
    if not all_ok:
        raise SystemExit(1)
    return all_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="모든 Pipeline의 fit / predict 동작 확인")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    main(parser.parse_args().seed)
