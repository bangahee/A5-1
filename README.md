# 대출 심사 AI: 규칙 기반 vs 머신러닝 파이프라인

가상의 금융 데이터 10,000건(신용 점수와 연체 기록)으로 **대출 심사 AI**를 만든 프로젝트입니다. 같은 데이터에서 두 문제를 풉니다.

* **회귀**: 신용 점수(0~1000점) 예측. Ridge(L2)와 Lasso(L1)의 규제 강도에 따라 계수가 어떻게 줄어드는지 비교합니다.
* **분류**: 연체 여부 예측. 연체 비율이 약 12%인 불균형 데이터를 `class_weight`와 SMOTE로 처리하고, Random Forest를 GridSearchCV로 튜닝합니다.

그리고 if-else 규칙으로 만든 **규칙 기반 베이스라인**과 비교하여 "규칙보다 학습이 왜 나은가"를 수치로 확인합니다.

프로젝트는 **데이터 생성 → 베이스라인 → 파이프라인 → 모델링 → 비교**의 순서로 진행됩니다.

## 결과 요약

| 요구 사항 | 기준 | 결과 |
|---|---|---|
| 데이터 생성 (`data_gen.py`) | 제공 코드로 `finance_data.csv` 생성, `*.csv`는 Git에서 제외 | ✅ 10,000건, 연체 비율 **12.01%**, `.gitignore`에 `*.csv` |
| 규칙 기반 베이스라인 (`baseline.py`) | if-else 규칙 5개 이상, Accuracy·Precision·Recall·F1 측정 | ✅ 규칙 **6개**, F1 **0.4526**, AUC 0.8859 |
| 데이터 파이프라인 (`pipeline/preprocessing.py`) | Pipeline/ColumnTransformer, 대치 → 스케일링, 범주형 인코딩, Train에서만 fit | ✅ 8:2 층화 분할, `random_state=42`, 5-fold CV |
| 회귀 (`train_regression.py`) | Ridge·Lasso, alpha 5개 계수 그래프, RMSE·MAE·R² 중 2개 이상 | ✅ RMSE **30.13**, MAE 23.93, R² **0.8611** (3개 모두) |
| 분류 (`train_classification.py`) | 불균형 처리, Confusion Matrix, ROC 곡선 + AUC | ✅ class_weight·SMOTE 모두 적용, AUC **0.9491** |
| 앙상블 (`train_ensemble.py`) | Random Forest + GridSearchCV (조합 100개 이하) | ✅ 27개 조합, F1 **0.6703** (베이스라인 대비 **+48.1%**) |
| (권장) 특징 중요도 | 그래프 + 해석 3줄 | ✅ `figures/feature_importance.png`, [해석](#특징-중요도-해석-3줄-요약) |
| 보너스 | Custom Transformer, 모듈화, Learning Curve | ✅ 3개 모두 |

## 설치 방법

Python 3.10 이상이 필요합니다 (Python 3.14에서 테스트).

```bash
git clone https://github.com/bangahee/A5-1.git
cd A5-1
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # numpy, pandas, scikit-learn, matplotlib, seaborn, imbalanced-learn
```

## 실행 방법 (권장 순서)

```bash
# 0. 데이터 생성 (최초 1회): finance_data.csv
python data_gen.py

# 1. 전체 파이프라인 한 번에 실행 (약 20초)
python run_all.py

# 또는 단계별 실행
python baseline.py                  # 1. 규칙 기반 베이스라인
python train_regression.py          # 2. Ridge / Lasso 신용 점수 회귀
python train_classification.py      # 3. 로지스틱 회귀 (불균형 처리 비교)
python train_ensemble.py            # 4. Random Forest + GridSearchCV
python compare_models.py            # 5. 베이스라인 vs ML 비교표, ROC, 대출 정책 (1, 3, 4 결과 필요)
python learning_curve_analysis.py   # 6. 보너스: Learning Curve (4 결과 필요)

# 단위 테스트 (데이터 누수 방지, 결측치 처리, 규칙 개수 등)
python -m unittest discover tests -v
```

### 실행 결과물 (생성되는 파일)

| 스크립트 | 생성 파일 |
|---|---|
| `data_gen.py` | `finance_data.csv` (Git에 올리지 않음) |
| `baseline.py` | `reports/baseline_metrics.json` |
| `train_regression.py` | `figures/regression_coef_paths.png`, `figures/regression_pred_vs_actual.png`, `reports/regression_metrics.json` |
| `train_classification.py` | `figures/confusion_matrix_logreg.png`, `figures/roc_curve_logreg.png`, `reports/classification_metrics.json` |
| `train_ensemble.py` | `figures/feature_importance.png`, `figures/confusion_matrix_rf.png`, `reports/ensemble_metrics.json` |
| `compare_models.py` | `figures/roc_comparison.png`, `reports/comparison.md` |
| `learning_curve_analysis.py` | `figures/learning_curve.png`, `reports/learning_curve.json` |
| `run_all.py` | 위 전부 (터미널 출력은 `reports/run_all_log.txt`에 저장해 둠) |

## 재현성 (Seed)

데이터 분할, 교차 검증 fold, SMOTE, Random Forest의 무작위성은 모두 같은 시드를 사용합니다. 기본값은 미션 요구 사항대로 **42**이며, 모든 스크립트에서 `--seed`로 바꿀 수 있습니다. 이 README의 모든 수치는 기본 시드로 얻은 결과입니다.

| 항목 | 설정 |
|---|---|
| Train / Test 분할 | 8 : 2 (8,000명 / 2,000명), 연체 여부 기준 **층화 분할** |
| 시드 | `random_state=42` 고정 (`python run_all.py --seed 7`로 변경 가능) |
| 교차 검증 | 5-fold (분류는 `StratifiedKFold`, 회귀는 `KFold`, 모두 shuffle + 같은 시드) |
| Test Set 사용 | 최종 평가에만 사용. alpha 선택, GridSearchCV, 베이스라인 규칙 결정은 모두 Train Set만 사용 |

회귀와 분류는 **같은 2,000명**으로 평가합니다 (`pipeline/data.py`에서 분할을 한 번만 정의).

## 프로젝트 구조

```
A5-1/
├── data_gen.py                 # 제공된 데이터 생성 코드 (수정하지 않음)
├── pipeline/
│   ├── config.py               # 경로, 시드, 피처 목록, alpha 후보
│   ├── data.py                 # 데이터 로드, 8:2 층화 분할, CV 분할기
│   ├── preprocessing.py        # Custom Transformer + ColumnTransformer
│   ├── models.py               # 전처리 + 모델 Pipeline 생성 함수
│   └── metrics.py              # 평가 지표, JSON 저장
├── baseline.py                 # if-else 규칙 기반 베이스라인
├── train_regression.py         # Ridge / Lasso 회귀
├── train_classification.py     # 로지스틱 회귀 (불균형 처리 3가지)
├── train_ensemble.py           # Random Forest + GridSearchCV
├── compare_models.py           # 베이스라인 vs ML 비교, 대출 정책
├── learning_curve_analysis.py  # 보너스: Learning Curve
├── run_all.py                  # 전체 실행
├── plot_style.py               # 그래프 한글 폰트 설정
├── tests/test_pipeline.py      # 단위 테스트
├── figures/                    # 생성된 그래프
└── reports/                    # 성능 수치(JSON), 비교표, 실행 로그
```

### 모듈 간 의존 관계

```
   config ← data ← preprocessing ← models        (pipeline 패키지: 공통 로직)
                                      ↑
   baseline ─┬─ train_regression / train_classification / train_ensemble
             └──────────────── compare_models ← learning_curve_analysis
                       (각 스크립트는 결과를 reports/*.json 으로 남기고, 다음 단계가 읽음)
```

* **pipeline**은 스크립트에 대해 알지 못합니다. 설정, 분할, 전처리, 모델 정의만 제공합니다.
* 모든 스크립트는 `pipeline.models`의 같은 모델 정의를 사용하므로, 비교표의 숫자가 각 스크립트의 숫자와 항상 일치합니다.

## 데이터 파이프라인과 누수 방지

```
원본 6개 변수
   │
   ▼
FinanceFeatureEngineer  (Custom Transformer, BaseEstimator 상속)
   │  age_group(연령대), income_level(소득 사분위), debt_amount, income_per_card, has_overdue
   ▼
ColumnTransformer
   ├─ 수치형 9개 : SimpleImputer(median) → StandardScaler
   └─ 범주형 2개 : SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown="ignore")
   ▼
(SMOTE, 선택)  →  모델
```

데이터 누수를 막기 위해 지킨 원칙은 네 가지입니다.

1. **전처리는 모델과 하나의 Pipeline 안에 있습니다.** `pipeline.fit(X_train, y_train)`을 호출하면 중앙값, 평균·표준편차, 원-핫 범주, 소득 사분위 경계가 모두 Train Set에서만 계산되고, Test Set에는 `transform`만 적용됩니다. `cross_val_score`와 `GridSearchCV`도 Pipeline 전체를 다시 fit하므로 **각 fold의 검증 데이터도 전처리 통계에 섞이지 않습니다.** (`tests/test_pipeline.py`가 스케일러의 평균이 Train 평균과 같은지 확인)
2. **SMOTE는 imblearn Pipeline 안에 있습니다.** 따라서 학습 데이터(또는 CV 학습 fold)에만 합성 샘플을 만들고, 평가 데이터는 원래 분포(연체 12%) 그대로 평가합니다. 분할 전에 SMOTE를 적용하면 합성 샘플의 "원본 이웃"이 Test에 들어가 성능이 부풀려집니다.
3. **타깃끼리 서로의 입력이 되지 않습니다.** `is_overdue`는 `credit_score`가 하위 15%인지로 만들어졌기 때문에, 분류 모델에 `credit_score`를 넣으면 정답을 보고 푸는 것과 같습니다. 두 모델 모두 원본 6개 변수만 입력으로 사용합니다.
4. **Test Set은 마지막에 한 번만 봅니다.** 베이스라인 규칙은 Train 분포를 보고 정했고, alpha는 CV RMSE로, Random Forest 파라미터는 CV F1로 골랐습니다.

> 생성된 데이터에는 결측치와 범주형 변수가 없습니다. 하지만 실제 서비스 데이터에는 결측치가 생기므로 대치(Imputation) 단계를 그대로 두었고, 범주형 처리를 보여주기 위해 Custom Transformer에서 연령대·소득 구간을 범주형 변수로 만들었습니다. 결측치가 있는 데이터도 처리되는지는 단위 테스트로 확인했습니다.

## 1. 규칙 기반 베이스라인

신용리스크 담당자가 세울 만한 규칙 6개 중 **하나라도 걸리면 연체(1)**로 예측합니다 (`baseline.py`의 `triggered_rules`, `rule_based_predict`). AUC 계산에는 걸린 규칙의 개수(0~6)를 위험 점수로 사용했습니다.

| 규칙 | 조건 | Test 적용 비율 |
|---|---|---|
| R1 | 최근 6개월 연체 2회 이상 | 9.4% |
| R2 | 연 소득 2,500만원 미만 | 10.4% |
| R3 | 연체 1회 이상 + 연 소득 4,000만원 미만 | 12.0% |
| R4 | 부채 비율 80% 초과 + 연 소득 4,000만원 미만 | 6.6% |
| R5 | 연체 1회 이상 + 부채 비율 60% 초과 | 16.8% |
| R6 | 신용카드 8장 이상 + 연 소득 3,500만원 미만 | 4.9% |

규칙 기반 모델은 Recall(0.925)은 높지만 Precision이 0.30에 그칩니다. 규칙을 OR로 묶으면 걸리는 고객이 많아져 정상 고객 3명 중 1명꼴로 거절하게 됩니다. 규칙을 줄이면 Recall이 떨어지고, 규칙을 늘리면 Precision이 떨어지는데, **사람이 정한 고정 경계로는 이 균형을 세밀하게 조절할 수 없다**는 것이 규칙 기반의 한계입니다.

## 2. 베이스라인 vs ML 성능 비교 (분류)

Test Set 2,000명 (연체 240명), 임계값 0.5. 전체 표는 [`reports/comparison.md`](reports/comparison.md)에 있습니다.

| 모델 | Accuracy | Precision | Recall | F1-Score | AUC |
|---|---|---|---|---|---|
| 규칙 기반 베이스라인 (if-else 6개 규칙) | 0.7315 | 0.2996 | **0.9250** | 0.4526 | 0.8859 |
| 로지스틱 회귀 (불균형 처리 없음) | **0.9170** | **0.6927** | 0.5542 | 0.6157 | **0.9496** |
| 로지스틱 회귀 (`class_weight='balanced'`) | 0.8780 | 0.4953 | 0.8833 | 0.6347 | 0.9491 |
| 로지스틱 회귀 (SMOTE) | 0.8785 | 0.4964 | 0.8583 | 0.6290 | **0.9496** |
| **Random Forest** (`class_weight` + GridSearchCV) | 0.9100 | 0.5980 | 0.7625 | **0.6703** | 0.9397 |

![ROC 비교](figures/roc_comparison.png)

* **ML 모델이 베이스라인 대비 F1-Score 48.1% 향상** (0.4526 → 0.6703), AUC 6.1% 향상 (0.8859 → 0.9397), Accuracy 24.4% 향상 (0.7315 → 0.9100).
* 베이스라인의 ROC 곡선은 점수가 0~6의 정수뿐이라 꺾인 점 몇 개로만 이루어집니다. ML 모델은 연속적인 연체 확률을 출력하므로 **임계값을 원하는 위치로 옮길 수 있습니다.** 비슷한 Recall(0.88 vs 0.93)에서 로지스틱 회귀의 Precision은 0.50으로 베이스라인(0.30)보다 훨씬 높습니다.
* **ML의 한계**: 데이터 생성 코드는 신용 점수 하위 15% 중 **무작위로 20%를 정상으로** 표시합니다. 이 고객들은 입력 변수로 구별할 방법이 없으므로, 어떤 모델도 F1을 1에 가깝게 올릴 수 없습니다. 또한 신용 점수가 원래 변수들의 **선형 결합**으로 만들어졌기 때문에, 복잡한 Random Forest가 AUC에서는 단순한 로지스틱 회귀(0.9491)를 넘지 못했습니다. 모델이 복잡하다고 항상 나은 것은 아닙니다.

### 불균형 처리의 효과

![Confusion Matrix](figures/confusion_matrix_logreg.png)

| | 처리 없음 | class_weight | SMOTE |
|---|---|---|---|
| 놓친 연체자 (FN) | **107명** | 28명 | 34명 |
| 잘못 거절한 정상 고객 (FP) | 59명 | 216명 | 209명 |

* 불균형 처리가 없으면 Accuracy는 가장 높지만(0.917) **연체자 240명 중 107명을 놓칩니다.** 모든 고객을 "정상"이라고만 해도 Accuracy가 0.88이므로, 불균형 데이터에서 Accuracy는 좋은 지표가 아닙니다.
* **class_weight='balanced'**: 손실 함수의 샘플 가중치를 `전체 수 / (2 × 해당 클래스 수)`로 정합니다. 연체 샘플은 약 4.17, 정상 샘플은 약 0.57이므로 연체 1건이 정상 1건보다 약 7.3배 중요하게 반영됩니다. 데이터를 바꾸지 않고 모델이 소수 클래스를 더 중요하게 보게 합니다.
* **SMOTE**: 연체 샘플과 그 이웃 사이에 새로운 합성 샘플을 만들어 Train Set의 클래스 비율을 1:1로 맞춥니다. 데이터 자체를 바꾸는 방식이므로 반드시 Train에서만 적용해야 합니다.
* 두 방법 모두 Recall을 0.55 → 0.86~0.88로 올리고 F1도 높였습니다. AUC(순위 능력)는 거의 그대로인데, 불균형 처리는 모델의 판별력이 아니라 **판단 기준(임계값)을 연체 쪽으로 옮기는 효과**가 크기 때문입니다.

### Random Forest + GridSearchCV

| 파라미터 | 후보 | 최적값 |
|---|---|---|
| `n_estimators` | 100, 200, 300 | 200 |
| `max_depth` | 6, 10, None | None |
| `min_samples_leaf` | 1, 5, 20 | 1 |

3 × 3 × 3 = **27개 조합** × 5-fold = 135번 학습 (약 15초), 기준은 CV F1 (최적 CV F1 0.6596, CV AUC 0.9429).

![Random Forest Confusion Matrix](figures/confusion_matrix_rf.png)

### 특징 중요도 해석 (3줄 요약)

![특징 중요도](figures/feature_importance.png)

1. **연 소득(`annual_income`)이 가장 중요합니다** (불순도 중요도 0.229, 순열 중요도 AUC −0.258). 신용 점수 공식에서 소득의 영향(표준편차당 약 58점)이 가장 크기 때문입니다.
2. **최근 연체 횟수와 부채 비율이 그다음입니다** (순열 중요도 0.120, 0.066). 파생변수 `debt_amount`(소득 × 부채 비율)와 `income_level_Q1`(소득 하위 25%)도 상위권으로, 위험 고객을 나누는 데 도움이 되었습니다.
3. **나이, 소비 점수, 카드 수는 연체와 거의 관계가 없습니다** (순열 중요도 0.004 이하). 이 변수들은 신용 점수 공식에 없습니다. 상식적으로 그럴듯한 "카드 과다" 규칙(R6)도 데이터상 근거는 약하다는 뜻입니다.

> 불순도 기반 중요도는 값의 종류가 많은 연속형 변수를 과대평가하는 경향이 있어, Test Set에서 변수를 섞었을 때 AUC가 얼마나 떨어지는지(순열 중요도)도 함께 확인했습니다.

### 대출 정책 시뮬레이션 (승인 / 보류 / 거절)

연체 확률을 실제 심사 정책으로 바꿔 보았습니다. 모델은 Train 교차 검증 AUC가 가장 높은 로지스틱 회귀(class_weight)를 사용했습니다.

| 결정 | 기준 (연체 확률) | 고객 수 | 비율 | 실제 연체율 |
|---|---|---|---|---|
| 승인 | < 0.3 | 1,413 | 70.7% | **0.8%** |
| 보류 (추가 심사) | 0.3 ~ 0.7 | 271 | 13.6% | 14.4% |
| 거절 | ≥ 0.7 | 316 | 15.8% | **60.1%** |

고객의 70%를 연체율 0.8%로 자동 승인하고, 애매한 14%만 사람이 다시 심사합니다. 경계값 0.3과 0.7은 예시이며, 실제로는 연체 1건의 손실과 우량 고객을 거절하는 기회비용을 비교하여 정해야 합니다.

## 3. 신용 점수 예측 (회귀)

입력은 원본 6개 변수와 연령대 원-핫이고, 출력은 0~1000 범위로 자른 신용 점수입니다. alpha는 Train Set 5-fold CV RMSE로 골랐습니다.

| 모델 | CV RMSE | Test RMSE | Test MAE | Test R² | 0이 된 계수 |
|---|---|---|---|---|---|
| Ridge (α=0.01) | 29.59 | 30.13 | 23.93 | 0.8611 | 0 / 11 |
| Ridge (α=1) | 29.59 | 30.13 | 23.93 | 0.8611 | 0 / 11 |
| **Ridge (α=10, CV 최적)** | 29.59 | 30.14 | 23.93 | 0.8611 | 0 / 11 |
| Ridge (α=100) | 29.61 | 30.17 | 23.95 | 0.8607 | 0 / 11 |
| Lasso (α=0.01) | 29.59 | 30.13 | 23.93 | 0.8611 | 2 / 11 |
| **Lasso (α=0.1, CV 최적)** | 29.58 | 30.13 | 23.93 | 0.8611 | 3 / 11 |
| Lasso (α=1) | 29.61 | 30.22 | 23.98 | 0.8603 | 8 / 11 |
| Lasso (α=10) | 34.26 | 35.24 | 28.21 | 0.8101 | 8 / 11 |
| Lasso (α=100) | 79.69 | 80.87 | 64.73 | −0.0004 | 11 / 11 |

![alpha에 따른 계수 변화](figures/regression_coef_paths.png)

* **RMSE 약 30점은 이 데이터에서 얻을 수 있는 거의 최선입니다.** 데이터 생성 코드가 신용 점수에 표준편차 30의 무작위 노이즈를 더하기 때문에, 공식을 완벽히 알아도 RMSE는 30 아래로 내려갈 수 없습니다.
* 학습된 계수는 데이터 생성 공식과 일치합니다. 표준화된 입력 기준으로 소득 +58점(= 3/100 × 소득 표준편차 1,934), 연체 횟수 −36점(= −50 × 0.72), 부채 비율 −29점(= −100 × 0.29)입니다.
* **Lasso(L1)는 계수를 정확히 0으로 만듭니다.** α=1에서 나이, 소비 점수, 카드 수, 연령대 5개가 모두 0이 되어 **실제로 의미 있는 3개 변수만 남았고**, 성능은 거의 그대로입니다(R² 0.8611 → 0.8603). 자동 변수 선택 효과입니다. α=100에서는 모든 계수가 0이 되어 평균값만 예측합니다(R² ≈ 0, 과소적합).
* **Ridge(L2)는 계수를 0으로 만들지 않고 조금씩 줄이기만 합니다.** 이 데이터에서 Ridge의 변화가 작은 이유는 scikit-learn의 Ridge 손실이 `‖y − Xw‖² + α‖w‖²`로 **샘플 수(8,000)에 비례하는 오차 항**과 α를 비교하기 때문입니다. α=100도 오차 항에 비하면 작습니다. 반면 Lasso의 손실은 오차 항을 `1/(2n)`로 나누므로 같은 α라도 규제가 훨씬 강하게 작동합니다.
* **분류와의 차이**: 회귀는 "몇 점인가"를 맞히므로 오차의 크기(RMSE, MAE)와 설명력(R²)으로 평가하고, 분류는 "연체인가"를 맞히므로 Precision, Recall, F1, AUC로 평가합니다. 같은 입력에서도 회귀는 선형 모델로 거의 최선에 도달한 반면, 분류는 정답 생성에 무작위 요소가 있어 지표에 한계가 있습니다.

![예측 vs 실제](figures/regression_pred_vs_actual.png)

## 4. 보너스 과제

**Custom Transformer.** `pipeline/preprocessing.py`의 `FinanceFeatureEngineer`는 `BaseEstimator`와 `TransformerMixin`을 상속합니다. `__init__`에서 파라미터를 그대로 저장하기만 하는 scikit-learn 규칙을 따랐기 때문에 `clone`, `get_params`, `GridSearchCV`와 그대로 호환됩니다. 소득 사분위 경계는 `fit`에서 학습(`income_edges_`)하므로, 다른 전처리기처럼 Train에서만 학습되고 Test에는 같은 경계가 적용됩니다.

**모듈화.** 노트북 대신 `pipeline/` 패키지(공통 로직)와 단계별 실행 스크립트로 나누었습니다. 각 스크립트는 단독 실행도 가능하고(`python train_ensemble.py --seed 7`), `run_all.py`에서 함수로 불러 순서대로 실행할 수도 있습니다.

**Learning Curve.**

![Learning Curve](figures/learning_curve.png)

| 학습 샘플 수 | 로지스틱 회귀 Train / Val F1 | Random Forest Train / Val F1 |
|---|---|---|
| 640 | 0.667 / 0.643 | 0.985 / 0.597 |
| 3,108 | 0.656 / 0.645 | 0.972 / 0.642 |
| 6,400 | 0.648 / 0.645 | 0.970 / 0.656 |

* **로지스틱 회귀**는 Train과 Validation이 640개부터 거의 붙어 있습니다(간격 0.02 이하). 분산이 작고, 데이터를 더 모아도 성능이 거의 오르지 않습니다. 더 좋아지려면 모델이나 변수가 바뀌어야 하는 **편향이 주된 상태**입니다.
* **Random Forest**는 Train F1이 0.97로 Validation보다 0.31 높습니다. 학습 데이터를 거의 외우는 **분산(과대적합)이 큰 상태**이며, 데이터가 늘수록 Validation이 0.597 → 0.656으로 꾸준히 올라 간격이 줄어듭니다. 데이터가 더 많으면 Random Forest가 더 좋아질 여지가 있습니다.

## 과제 목표 정리

| 질문 | 답 (이 프로젝트의 근거) |
|---|---|
| 규칙 기반 대비 ML의 장점과 한계는? | F1 +48%, AUC +6%, 연속 확률로 임계값 조절 가능 / 라벨의 무작위 노이즈는 극복 못 함, 선형 데이터에서는 복잡한 모델의 이득이 작음 |
| 지도 학습 파이프라인과 누수 방지 원리는? | 분할 → (전처리 + 모델) Pipeline을 Train에서만 fit → CV로 선택 → Test 1회 평가. 타깃 간 누수(`credit_score`)도 차단 |
| 회귀와 분류의 지표 차이는? | 회귀: RMSE·MAE·R² (오차 크기) / 분류: Precision·Recall·F1·AUC (판단의 정확성, 불균형에서는 Accuracy 부적합) |
| L1/L2 규제의 동작 방식은? | L1은 계수를 0으로 만들어 변수 선택 (α=1에서 무의미한 변수 8개 제거), L2는 계수를 고르게 줄임 |
| 불균형 처리 방법은? | 가중치 조정(class_weight)과 리샘플링(SMOTE) 모두 Recall을 0.55 → 0.86 이상으로 개선 |

## 준수한 제약 사항

* 라이브러리는 scikit-learn, pandas, NumPy, Matplotlib, Seaborn과 선택 허용 라이브러리인 imbalanced-learn(SMOTE)만 사용했으며, 버전은 `requirements.txt`에 명시했습니다. PyTorch와 TensorFlow는 사용하지 않았습니다.
* 데이터는 제공된 코드(`data_gen.py`)로 생성한 것만 사용했고, 생성된 데이터를 임의로 수정하지 않았습니다. `*.csv`는 `.gitignore`로 저장소에서 제외했습니다.
* 그래프의 한글은 `plot_style.py`가 운영체제에 맞는 한글 폰트(macOS: AppleGothic, Windows: 맑은 고딕, Linux: 나눔고딕/Noto Sans CJK KR)를 자동으로 선택하여 표시합니다.
