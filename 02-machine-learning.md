# 머신러닝(Machine Learning)

## 1. 머신러닝

머신러닝은 데이터를 이용해 패턴을 학습하고 예측이나 판단을 수행하는 기술이다. 사람이 모든 규칙을 직접 작성하지 않아도 데이터에서 판단 기준을 찾을 수 있다.

학습에 사용하지 않은 새로운 데이터에도 결과를 잘 예측할 수 있는 성질을 일반화(Generalization)라고 한다.

## 2. 머신러닝 시스템의 구성 요소

| 용어 | 의미 |
| --- | --- |
| Target | 모델이 수행해야 하는 목표 |
| Dataset | 모델 학습과 평가에 사용하는 데이터 집합 |
| Sample | 데이터셋을 구성하는 개별 데이터 |
| Feature | 모델에 입력하는 정보나 특징 |
| Label | 각 샘플에 붙어 있는 정답 |
| Model | 데이터의 패턴을 학습하는 구조 |
| Trained Model | 학습 결과가 파라미터에 반영된 모델 |

### Feature와 Label

개와 고양이를 구분하는 경우는 다음과 같다.

| Sample | Feature(입력) | Label(정답) |
| --- | --- | --- |
| Sample 1 | 이미지 | Dog |
| Sample 2 | 이미지 | Cat |
| Sample 3 | 이미지 | Dog |

- **Feature**는 모델이 판단할 때 사용하는 입력 데이터이다.
- **Label**은 입력 데이터에 연결된 정답이다.
- **Target**은 모델이 최종적으로 해결해야 하는 작업이다. 위 예시에서는 개와 고양이를 구분하는 것이 Target이다.

차선 유지 시스템에서는 카메라 이미지가 Feature이고, 조향 각도와 차량 속도가 Label이 될 수 있다. 하나의 입력에 여러 개의 정답 값이 연결되기도 한다.

## 3. 데이터셋 분할

모델을 학습하고 성능을 평가할 때는 데이터셋을 Training, Validation, Test로 나누어 사용한다.

```text
Dataset
  ├── Training Dataset
  ├── Validation Dataset
  └── Test Dataset
```

| 데이터셋 | 역할 | 사용 시점 |
| --- | --- | --- |
| Training | 모델이 패턴을 학습하고 파라미터를 업데이트하는 데 사용한다. | 학습 과정 |
| Validation | 학습 중 모델의 성능과 일반화 상태를 확인하고 설정을 조정하는 데 사용한다. | 학습 중 검증 |
| Test | 학습과 설정 조정에 사용하지 않은 데이터로 최종 성능을 평가한다. | 학습 및 모델 선택 후 |

Training 데이터로 모델을 학습하고, Validation 데이터로 학습이 잘 진행되는지 확인한다. 모델과 학습 설정을 결정한 뒤에는 Test 데이터로 최종 성능을 평가한다.

Test 데이터는 학습이나 하이퍼파라미터 조정에 사용하지 않아야 최종 평가 결과를 신뢰하기 쉽다.

## 4. Training과 Inference

### Training(학습)

Training은 데이터에서 패턴을 학습하고 모델의 파라미터를 조정하는 과정이다.

```text
Training Dataset
       ↓
      Model
       ↓
   Prediction
       ↓
 Loss Function
       ↓
 Parameter Update
       ↺ 반복
```

1. 해결할 문제와 목표를 정한다.
2. 목표에 맞는 데이터셋을 준비하고 Training, Validation, Test로 나눈다.
3. Training 데이터를 모델에 입력해 예측값을 만든다.
4. 예측값과 실제 정답을 비교해 Loss를 계산한다.
5. 계산한 오차를 바탕으로 파라미터를 업데이트한다.
6. 이 과정을 반복하면서 모델을 학습한다.

### Loss(손실)

Loss는 모델의 **예측값**과 **실제 정답**이 얼마나 다른지 나타내는 값이다. 학습 과정에서는 Loss를 계산해 예측 오차를 확인한다.

회귀 문제에서 사용하는 대표적인 손실 함수는 평균 제곱 오차(MSE, Mean Squared Error)이다.

$$
MSE = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2
$$

- $n$: 데이터 샘플 수
- $\hat{y}_i$: 모델의 예측값(Prediction)
- $y_i$: 실제 정답(Target)

즉, MSE는 각 데이터의 예측값과 실제 정답의 차이를 제곱한 뒤 평균을 구한다. 값이 작을수록 예측값이 실제 정답에 가까운 것을 의미한다.

MSE와 선형회귀의 비용 함수는 [06-linear-regression.md](06-linear-regression.md)에 자세히 정리했다.

### Parameter Update(파라미터 업데이트)

모델은 학습 과정에서 예측 오차를 줄이도록 파라미터를 조정한다. 신경망에서는 역전파(Backpropagation)로 기울기를 계산하고, 옵티마이저(Optimizer)가 이 기울기를 이용해 가중치와 편향을 업데이트한다.

- **Parameter**: 학습 과정에서 데이터에 맞게 조정되는 값
- **Weight**: 입력값이 결과에 미치는 영향을 조절하는 값
- **Bias**: 모델의 출력에 더해지는 값

### Batch Size, Step, Epoch

| 용어 | 의미 |
| --- | --- |
| Batch Size | 한 번의 학습 단계에서 모델에 입력하는 데이터 샘플 수 |
| Step | 하나의 배치를 처리하고 파라미터를 업데이트하는 한 번의 과정 |
| Epoch | Training 데이터 전체를 한 번 학습한 단위 |

하나의 Epoch에는 여러 Step이 포함될 수 있다. 학습은 여러 Epoch를 반복하면서 진행된다.

### Validation과 Overfitting(과적합)

학습 중에는 Training Loss뿐 아니라 Validation Loss도 확인한다.

- Training Loss: Training 데이터에 대한 손실
- Validation Loss: Validation 데이터에 대한 손실

일반적으로 학습이 진행되면 Training Loss가 감소한다. 하지만 학습을 지나치게 오래 진행하면 Training Loss는 계속 감소해도 Validation Loss가 다시 증가할 수 있다. 이를 과적합(Overfitting)이라고 한다.

```text
Loss
  ↑
  │  Validation Loss  \____/‾‾‾
  │
  │  Training Loss    \__________
  │
  └────────────────────────────→ Epoch
                         ↑
           Best Epoch (Validation Loss 최저점)
```

과적합이 발생하면 모델이 학습 데이터의 특징에 지나치게 맞춰져 새로운 데이터에 대한 성능이 떨어질 수 있다. 따라서 Validation Loss가 가장 낮은 시점 등을 참고해 적절한 학습 시점을 선택한다. 조기 종료(Early Stopping)는 검증 성능이 더 이상 좋아지지 않을 때 학습을 멈추는 방법이다.

### Inference(추론)

Inference는 학습이 끝난 모델(Trained Model)에 새로운 데이터를 입력해 예측 결과를 얻는 과정이다.

1. 학습에 사용하지 않은 새로운 데이터를 준비한다.
2. 새로운 데이터를 Trained Model에 입력한다.
3. 모델이 학습한 패턴을 바탕으로 결과를 예측한다.

Training은 모델의 파라미터를 학습하는 과정이고, Inference는 학습된 모델을 사용해 결과를 얻는 과정이다.

## 5. 머신러닝의 학습 유형

대표적인 학습 유형은 지도학습, 비지도학습, 강화학습이다.

| 유형 | 사용하는 데이터 | 목적 | 예시 |
| --- | --- | --- | --- |
| 지도학습(Supervised Learning) | 입력과 정답(Label) | 입력과 정답의 관계 학습 | 스팸 메일 분류, 집값 예측 |
| 비지도학습(Unsupervised Learning) | 정답이 없는 입력 데이터 | 데이터의 패턴이나 그룹 찾기 | 고객 군집화, 이상 탐지 |
| 강화학습(Reinforcement Learning) | 환경과 상호작용하며 얻는 보상 | 보상을 높이는 행동 전략 학습 | 게임, 로봇 제어 |

### 지도학습

정답이 있는 데이터를 사용한다. 모델은 입력과 정답 사이의 관계를 학습하고, 새로운 데이터가 들어오면 결과를 예측한다.

지도학습의 대표적인 문제는 분류(Classification)와 회귀(Regression)이다. 두 문제의 차이는 [03-classification-and-regression.md](03-classification-and-regression.md)에 정리했다.

### 비지도학습

정답(Label) 없이 데이터 안에 있는 구조나 관계를 찾는다.

- **군집화(Clustering)**: 비슷한 데이터끼리 그룹으로 묶는 방법
  - 알고리즘 예시: K-Means, 계층적 클러스터링
- **연관 분석(Association)**: 데이터 항목 사이의 연관 관계를 찾는 방법
- **차원 축소(Dimensionality Reduction)**: 데이터가 가진 Feature의 수를 줄여 핵심 정보를 더 간결하게 표현하는 방법
  - 알고리즘 예시: PCA(Principal Component Analysis, 주성분 분석)

PCA는 데이터를 여러 그룹으로 나누는 군집화 알고리즘이 아니라, 데이터의 차원을 줄이는 기법이다. 따라서 군집화 및 연관 분석과 구분해서 이해해야 한다.

구매 금액, 방문 빈도, 최근 구매 시점 등을 이용해 고객을 여러 그룹으로 나누는 것은 군집화의 예시다.

### 강화학습

에이전트가 환경과 상호작용하고, 행동의 결과로 받는 보상이나 벌점을 이용해 행동 전략을 학습한다.

- **State**: 현재 환경의 상태
- **Action**: 에이전트가 선택하는 행동
- **Reward**: 행동의 결과로 받는 보상 또는 벌점

탁구 로봇이라면 공의 위치·속도·회전이 State이고, 라켓 각도와 스윙 속도가 Action이다. 공을 성공적으로 받아넘기면 보상을 받고 실패하면 벌점을 받는다.

## 6. 파라미터와 하이퍼파라미터

모델을 학습할 때는 학습 과정에서 자동으로 조정되는 값과 학습 전에 설정하는 값을 구분해야 한다.

| 구분 | 의미 | 예시 |
| --- | --- | --- |
| Parameter(파라미터) | 학습 과정에서 데이터에 맞게 조정되는 값 | Weight, Bias |
| Hyperparameter(하이퍼파라미터) | 학습 전에 설정하거나 검증 결과를 바탕으로 조정하는 값 | Learning Rate, Batch Size, Epochs |

**주요 하이퍼파라미터**

- **Learning Rate**: 파라미터를 업데이트할 때 변경하는 크기
- **Batch Size**: 한 번의 학습 단계에서 사용하는 데이터 수. 자세한 동작은 [학습 과정](#batch-size-step-epoch)에서 설명한다.
- **Epochs**: Training 데이터 전체를 반복해서 학습하는 횟수. 자세한 동작은 [학습 과정](#batch-size-step-epoch)에서 설명한다.

Batch Size와 Epochs는 학습 루프를 설명할 때도 등장하지만, 여기서는 학습 전에 설정하는 하이퍼파라미터라는 관점에서 구분한다.

하이퍼파라미터는 데이터와 문제에 따라 적절한 값이 달라진다. 처음에는 기본값으로 실행하고, Validation 결과를 확인하면서 한 번에 하나씩 값을 변경해 비교하는 것이 좋다.