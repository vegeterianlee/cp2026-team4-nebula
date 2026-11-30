# Nebula 재현: 데이터셋과 전처리

이 문서는 Quo Vadis Speakeasy 데이터셋에 적용한 전처리, 그 결과로 얻은 데이터, 점검 과정에서 발견한 데이터셋 자체의 문제를 정리합니다.
재현 대상 논문은 Trizna et al., *Nebula: Self-Attention for Dynamic Malware Analysis*, IEEE TIFS 2024([코드](https://github.com/dtrizna/nebula))입니다.

## 1. 원본 데이터셋

- 출처: Hugging Face [`dtrizna/quovadis-speakeasy`](https://huggingface.co/datasets/dtrizna/quovadis-speakeasy) (Apache-2.0, 신청 불필요), 약 5.5 GB.
- 내용: 저자가 Speakeasy 에뮬레이터로 32비트 Windows PE 파일을 실행해 얻은 **행위 보고서(JSON)** 입니다. 데이터셋에는 보고서만 있고 악성 실행 파일 자체는 없습니다.
- 분할: 시간 기준입니다. 학습셋은 2022년 1월, 테스트셋은 2022년 4월에 수집되었습니다.
- 라벨: 폴더로 정해집니다. `report_clean`과 `report_windows_syswow64`는 정상(0), 나머지 7개 계열은 악성(1)입니다.

다운로드 명령:

```powershell
hf download dtrizna/quovadis-speakeasy --repo-type dataset --local-dir D:\data\quovadis-speakeasy
```

폴더 구조:

```
quovadis-speakeasy/
  windows_emulation_trainset/
    report_backdoor/0..16/*.json     # 주의: 이 두 폴더는 하위 폴더로 나뉘어 있음
    report_clean/0..16/*.json
    report_coinminer/*.json  ...  report_windows_syswow64/*.json
  windows_emulation_testset/
    report_*/*.json
```

JSON 파일 하나는 **진입점(entry point) 리스트**입니다. 리스트에는 프로그램 시작점 `module_entry`와 그 프로그램이 만든 스레드 `thread`가 들어 있습니다. 보고서의 약 93%는 진입점이 1개입니다. 진입점별 주요 필드는 다음과 같습니다.

| 필드 | 내용 | 등장 빈도 (테스트 보고서 291개 샘플링) |
|---|---|---|
| `apis` | API 호출 시퀀스. 각 항목에 `pc`, `api_name`, `args`, `ret_val` | 전부 |
| `ep_type`, `start_addr`, `ep_args`, `apihash`, `ret_val`, `error`, `dynamic_code_segments` | 진입점 종류, 주소, 에뮬레이션 오류 등 | 전부 |
| `registry_access` | 레지스트리 접근 | 약 12% |
| `file_access` | 파일 접근 | 약 12% |
| `network_events` | 네트워크 연결, DNS | 약 3% |
| `dropped_files`, `process_events`, `handled_exceptions` | 생성한 파일, 프로세스 이벤트, 예외 | 드묾 |

## 2. 전처리 과정

스크립트는 [`preprocess.py`](preprocess.py)입니다. 핵심 단계는 Nebula의 함수를 그대로 호출하므로(코드는 commit `1343ae1`에 고정) 논문과 같은 방식입니다.

1. **모든 보고서를 재귀적으로 읽기.** 학습셋의 `report_backdoor`, `report_clean`은 `0..16` 하위 폴더로 나뉘어 있습니다. 원본 저장소의 `read_and_filter_json_folders`는 `os.listdir`를 써서 이 파일들을 놓치기 때문에, 재귀적으로 읽도록 바꿨습니다.
2. **라벨 부여.** 최상위 폴더 이름으로 0(정상) 또는 1(악성)을 붙이고, 계열 이름과 파일 이름의 sha256도 함께 저장합니다.
3. **필드 선택과 정규화.** `PEDynamicFeatureExtractor.filter_and_normalize_report`를 호출합니다.
   - **9개 필드만 남깁니다**: `apis.api_name / args / ret_val`, `file_access.event / path`, `registry_access.event / path`, `network_events.traffic.server / port`. `pc` 주소, `error`, 접근 플래그, 프로토콜 등은 버립니다.
   - **진입점 합치기**: 시작점과 모든 스레드의 기록을 하나의 보고서로 이어 붙입니다.
   - **정규화**:
     - 경로: 소문자로 바꾸고, 드라이브 문자는 `<drive>`, 기본 계정이 아닌 사용자 이름은 `<user>`로 바꾸고, 환경 변수를 펼치고, 경로 안의 해시는 `<sha256>`, `<sha1>`, `<md5>`로 바꿉니다.
     - IP: 종류별로 `<lopIP>`, `<prvIP>`, `<pubIP>`로 바꿉니다.
     - DNS 질의: `.` 기준으로 나눕니다.
     - API 인자: 출력 가능한 ASCII 문자만 남깁니다.
     - 네트워크 트래픽: 최대 256개만 남깁니다.
   - **정보가 없는 샘플 제외**: `MSVBVM60.ordinal_100` 호출 하나만 있는 보고서는 버립니다. 이 데이터셋에서 실제로 제외된 샘플은 0개입니다.
4. **텍스트 정리.** 모두 소문자로 바꾸고, `" ' : , [ ] { } \ /`와 나머지 문장부호를 공백으로 바꾸고, 필드 이름(`api_name`, `args`, `path` 등)을 지웁니다.
5. **BPE 토큰화.** 저자가 학습한 SentencePiece BPE 어휘(50,000개, `nebula/objects`)로 토큰 번호를 얻습니다.
6. **자르기와 저장.** 샘플마다 최대 4,096 토큰을 저장하고(`uint16`, 모자라는 부분은 0으로 채움), 원래 전체 길이도 기록합니다. 베이스라인 모델은 논문과 같이 앞 512 토큰만 씁니다. 512 이후 토큰은 긴 시퀀스 실험용이라 전처리를 다시 돌릴 필요가 없습니다.

원본 저장소와 의도적으로 다르게 한 부분은 재귀 읽기(1단계)와 4,096 토큰까지 저장(6단계) 두 가지뿐입니다.

**예시**: 테스트셋의 ransomware 샘플 하나

```
원본 파일 4,001 바이트 (진입점 1개, API 호출 8번 후 에뮬레이션 오류)
→ 필드 선택 후: {"apis":[{"api_name":"msvcrt.__set_app_type","args":["0x1"],"ret_val":null}, ...]}
→ 텍스트 정리 후: apis msvcrt set app type 0x1 none msvcrt p fmode 0x45f0 ...
→ 토큰 42개: ▁apis ▁msvcrt ▁set ▁app ▁type ▁0x1 ▁none ▁msvcrt ▁p ▁fmode ▁0x45f0 ...
```

파일 접근 기록의 정규화 예시:

```
원본: {"event":"create","path":"C:\\Windows\\temp\\golfinfo.ini","open_flags":["OPEN_EXISTING"],"access_flags":["GENERIC_READ"]}
처리 후: {"event":"create","path":"<drive>\\windows\\temp\\golfinfo.ini"}
```

### 실행 방법

```powershell
python preprocess.py --data D:/data/quovadis-speakeasy --out data/processed --max-len 4096
```

프로세스 15개로 약 3.5분 걸립니다(테스트셋 55초, 학습셋 157초). 이 저장소의 루트가 Nebula 코드(commit `1343ae1`)이므로 `project/` 폴더에서 실행하면 되고, `pip install -e ..` 또는 `numpy pandas sentencepiece orjson nltk scikit-learn lief speakeasy-emulator` 패키지가 필요합니다.

> **데이터 위치**: npz 파일(약 54 MB)은 `.gitignore`에 따라 저장소에 올리지 않습니다. 공유 Drive에서 받아 `project/data/processed/`에 두거나 위 명령으로 직접 만들면 됩니다.

## 3. 출력

출력은 `data/processed/`에 저장됩니다.

| 파일 | 내용 |
|---|---|
| `trainset_bpe50k_len4096.npz` (44 MB) | 학습셋 |
| `testset_bpe50k_len4096.npz` (10 MB) | 테스트셋 |
| `preprocess_stats.json` | 분할별 통계 |

npz 파일마다 들어 있는 배열:

| 키 | 크기 / 타입 | 의미 |
|---|---|---|
| `X` | (N, 4096) `uint16` | 토큰 번호, 0은 패딩 |
| `y` | (N,) `int8` | 라벨, 0 = 정상, 1 = 악성 |
| `family` | (N,) str | 폴더 이름, 예: `report_ransomware` |
| `sha256` | (N,) str | 파일 이름에서 첫 번째 `.` 앞부분 |
| `lens` | (N,) `int32` | 자르기 전 전체 토큰 수 |

읽는 방법:

```python
import numpy as np
d = np.load("data/processed/trainset_bpe50k_len4096.npz")
X = d["X"][:, :512].astype(np.int64)   # 베이스라인은 앞 512 토큰 사용
y = d["y"].astype(np.float32)
```

### 통계

| | 학습셋 | 테스트셋 |
|---|---|---|
| 샘플 수 (유지 / 제외 / 오류) | 75,298 / 0 / 0 | 17,402 / 0 / 0 |
| 악성 / 정상 | 50,630 / 24,668 | 9,399 / 8,003 |
| 토큰 길이 중앙값 / 90 백분위 | 1,069 / 2,386 | 1,026 / 2,277 |
| **512 토큰 초과 비율** | **66.6%** | **63.5%** |
| 4,096 토큰 초과 비율 | 0.24% | 0.07% |

| 계열 | 라벨 | 학습셋 | 테스트셋 | 학습셋 길이 중앙값 | 학습셋 512 초과 비율 |
|---|---|---|---|---|---|
| report_clean | 정상 | 24,433 | 7,944 | 1,124 | 60.0% |
| report_windows_syswow64 | 정상 | 235 | 59 | 57 | 1.7% |
| report_backdoor | 악성 | 11,061 | 1,940 | 2,310 | 95.3% |
| report_coinminer | 악성 | 6,891 | 1,684 | 1,216 | 93.8% |
| report_dropper | 악성 | 8,243 | 252 | 123 | 38.5% |
| report_keylogger | 악성 | 4,378 | 1,041 | 1,676 | 83.9% |
| report_ransomware | 악성 | 9,627 | 2,139 | 949 | 56.5% |
| report_rat | 악성 | 1,697 | 1,258 | 1,132 | 85.5% |
| report_trojan | 악성 | 8,733 | 1,085 | 562 | 54.5% |

데이터셋 카드에는 학습셋이 75,301개로 적혀 있어 저희 수치보다 3개 많습니다(backdoor, clean, syswow64 각 1개). 이 차이는 에뮬레이션 실패 기록인 0바이트 `.err` 파일 3개 때문이며, 이 파일들은 JSON 보고서가 아닙니다.

## 4. 점검 결과와 알려진 문제

전처리 자체에 대한 점검은 모두 통과했습니다.
- 라벨과 폴더가 완전히 일치합니다.
- 토큰 번호는 모두 0–49,999 안에 있습니다.
- 오류가 나거나 제외된 샘플이 없습니다.

아래 문제들은 **원본 데이터셋 또는 Nebula의 원래 설계**에서 온 것이며, 전처리에서 생긴 문제가 아닙니다. 논문과 비교할 수 있도록 **데이터는 수정하지 않았고**, 실험과 분석에서 고려합니다.

### 4.1 중복 보고서가 많음 (원본 데이터셋)

학습셋을 단계별로 비교한 결과:

| 비교 단계 | 서로 다른 시퀀스 수 | 중복 그룹에 속한 샘플 |
|---|---|---|
| 원본 파일 바이트 단위 | 65,498 | 14.8% |
| 원본 행위 기록 (API + 파일 + 레지스트리 + 네트워크) | 60,872 | 21.4% |
| 필드 선택·정규화 후 | 60,872 | 21.4% |
| 전체 토큰 시퀀스 | 60,864 | 21.4% |
| 앞 512 토큰 | 55,358 | 27.8% |

- 샘플의 21.4%는 sha256이 달라(즉 서로 다른 프로그램) 보이지만, 에뮬레이션 결과 행위가 완전히 같습니다. 가장 큰 그룹은 dropper 1,286개로, 모두 똑같은 API 호출 210번을 기록했습니다.
- 전처리는 중복을 거의 늘리지 않습니다. 512 토큰으로 자르면 중복률이 약 6%p 더 올라갑니다. 예를 들어 ransomware 보고서 4,318개는 앞 512 토큰이 완전히 같습니다.
- **영향**: 논문처럼 무작위 3-fold로 나누면, fold마다 검증 샘플의 약 27%(악성은 약 35%)가 학습 fold에 똑같은 복사본을 갖습니다. 그래서 **검증셋 결과가 낙관적으로 나옵니다**. 베이스라인의 val TPR@1e-3은 0.744, test는 0.494인데, 이 차이에는 concept drift뿐 아니라 이 영향도 섞여 있습니다.
- **대응**: 논문 재현 때는 원래 분할을 그대로 씁니다. 하이퍼파라미터를 고를 때는 토큰 시퀀스 해시로 그룹을 묶어 검증셋을 나눠서(GroupKFold), 같은 보고서가 같은 fold에 들어가게 합니다.

### 4.2 학습셋과 테스트셋이 겹침 (원본 데이터셋)

- sha256 446개가 학습셋과 테스트셋에 모두 있습니다. 전부 keylogger이며, 테스트셋 keylogger의 43%에 해당합니다. 같은 파일을 두 번 에뮬레이션한 것이고, 토큰까지 완전히 같은 쌍은 5개뿐입니다.
- 테스트셋 샘플의 약 9.6%(정상 7.2%, 악성 11.7%)는 앞 512 토큰이 어떤 학습 샘플과 완전히 같습니다.
- **영향**: 테스트셋이 완전히 "미래의 새로운 샘플"은 아니며, keylogger 탐지율이 높게 나왔을 수 있습니다. 추가 분석에서는 겹치는 샘플을 뺀 테스트 결과도 함께 보고할 수 있습니다.

### 4.3 거의 비어 있는 보고서 (원본 데이터셋, 에뮬레이션 실패)

- 학습셋에서 원본 API 호출이 2번 이하인 보고서가 5,584개이고, 그중 ransomware가 4,021개입니다. 상당수에 `invalid_fetch`, `invalid_read` 같은 에뮬레이션 오류가 있습니다.
- 10 토큰 이하인 샘플: 학습셋 3,192개(그중 ransomware 2,846개, 학습셋 ransomware의 약 30%), 테스트셋 178개(그중 ransomware는 22개뿐).
- **영향**: 모델이 "보고서가 짧으면 ransomware"라는 지름길을 배울 수 있는데, 테스트셋에서는 이 지름길이 통하지 않습니다. ransomware 탐지율이 가장 낮은(약 0.80) 원인 중 하나일 수 있습니다.

### 4.4 입력은 같은데 라벨이 다름 (원본 데이터셋)

- 전체 토큰 시퀀스로 비교하면 학습셋에 이런 샘플이 1,118개 있고, 앞 512 토큰만 보면 1,177개입니다. 예를 들어 완전히 같은 42토큰 보고서 187개 중 162개는 정상, 25개는 악성입니다.
- 이 부분의 오류는 어떤 모델로도 없앨 수 없습니다.

### 4.5 `<unk>`와 패딩이 같은 번호 0을 씀 (Nebula 원래 설계)

- 저자의 SentencePiece 모델에서 `<unk>` 번호가 0인데, Nebula는 패딩에도 0을 씁니다.
- 학습 샘플의 약 66%는 실제 시퀀스 안에 0이 들어 있으며, 대부분 어휘에 없는 단독 문자 `j`에서 나옵니다.
- 저자의 체크포인트도 이렇게 학습되었기 때문에, 비교를 위해 수정하지 않았습니다.

### 4.6 전처리 규칙 자체의 한계 (Nebula 원래 설계, 개선 방향 후보)

- **필드 이름을 부분 문자열 치환으로 지워서** API 이름이 손상됩니다. 예를 들어 `args`를 지우면서 `msvcrt.__getmainargs`가 `getmain`이 됩니다.
- **IP만 정규화하고 도메인은 정규화하지 않습니다.** 예를 들어 WannaCry의 kill switch 도메인 `www.iuqerfsodp9ifjaposdfjhgosurijfaewrwergwea.com`이 그대로 남습니다.
- **API 인자에 실행할 때마다 바뀌는 메모리 주소가 많아서**(예: `0x1211fc8`) 토큰을 많이 차지합니다.
- **버려지는 필드에 보안상 의미 있는 정보가 있습니다.** 예: 파일 접근 플래그, `dropped_files`, `process_events`.

### 4.7 메타데이터의 작은 문제 (이 스크립트)

`report_windows_syswow64`의 파일 이름은 해시가 아니라 프로그램 이름이라서(예: `Windows.xxx.json`), 이 샘플들의 `sha256` 값은 실제로는 프로그램 이름이며 중복도 1개(`Windows`) 있습니다. 메타데이터에만 영향이 있고 학습과 평가에는 영향이 없습니다.

## 5. 분포 차이

- **계열마다 길이 차이가 큽니다**: dropper의 중앙값은 123 토큰, backdoor는 2,310 토큰입니다. 모델이 길이를 신호로 쓸 수 있습니다.
- **일부 계열은 1월과 4월 사이에 크게 바뀌었습니다**: keylogger의 512 토큰 초과 비율은 83.9%에서 17.1%로, dropper 샘플 수는 8,243개에서 252개로 줄었습니다.

## 6. 평가 코드

모든 실험은 [`eval.py`](eval.py)로 채점해서 결과를 바로 비교할 수 있게 합니다.

- **원래 logit**으로 채점하고, sigmoid 확률은 쓰지 않습니다. 넘긴 점수가 모두 [0, 1] 안에 있으면 경고가 나옵니다.
- TPR@FPR 계산 방식은 Nebula 저장소의 `get_tpr_at_fpr`와 같습니다. ROC 곡선에서 FPR이 목표값 이하인 점 중 TPR이 가장 높은 값을 씁니다.
- F1, Acc, 계열별 탐지율은 logit > 0을 기준으로 합니다.
- **모델을 하나 학습할 때마다 테스트셋 logit을 저장합니다**: `results/logits/<설정이름>_seed<S>_fold<K>.npy` (float32, 길이 17,402, 테스트 npz와 같은 순서).
- **개선 판정**: 두 설정에 공통으로 있는 (seed, fold) 쌍마다 차이를 구하고, 차이의 95% 신뢰구간이 전부 0보다 크면 개선으로 봅니다.

```powershell
python eval.py --base baseline                 # 설정 하나 요약
python eval.py --base baseline --new rankloss  # paired 비교
python test_eval.py                            # 자체 점검, 몇 초
```

Python에서 쓰는 방법:

```python
import eval as ev
y, fam = ev.load_test()
ev.evaluate(y, logits, fam)        # 모델 하나의 지표
ev.compare(y, ev.load_runs("baseline"), ev.load_runs("rankloss"))
```

검증: 저자 체크포인트로 테스트셋에서 TPR@1e-3 = 0.5185, AUC = 0.9586, F1 = 0.8854가 나와 베이스라인 노트북 결과와 같습니다.
