# Anime Action Scene Generator

**[Champ 영상 보기](results/champ_inuyasha.mp4)** · **[UniAnimate 영상 보기](results/unianimate_inuyasha.mp4)** · [FreeNoise 영상](results/champ_freenoise_inuyasha.mp4) · [발표 장표 4장](presentation/README.md) · [영상별 비교 기준](#결과-영상) · [로컬 실행](#빠른-시작) · [Colab](#colab-노트북)

참조 이미지 한 장과 동작 영상을 입력해 캐릭터의 외형을 유지하면서 동작을 재현하는 세 모델을 비교했다. 공개 가중치를 사용해 추가 학습 없이 추론했다.

<p align="center">
  <a href="results/champ_inuyasha.mp4"><img src="presentation/05.png" alt="동작 영상에서 추출한 관절과 인체 가이드를 생성 결과와 나란히 비교" width="100%"></a>
</p>

첫 영상에서는 회전할 때 팔과 옷의 경계를, 두 번째 영상에서는 시연 초반과 후반의 얼굴을 비교했다.

**KUBIG Conference · Multimodal Team**

## 결과 영상

| 모델 및 조건 | 영상에서 확인할 항목 |
| --- | --- |
| [Champ · 기본 설정](results/champ_inuyasha.mp4) | 참조 이미지, 생성 결과와 자세·깊이·표면 법선 가이드를 나란히 비교 |
| [UniAnimate](results/unianimate_inuyasha.mp4) | 참조 이미지, 2D 포즈, 생성 결과의 프레임별 변화 비교 |
| [Champ · FreeNoise](results/champ_freenoise_inuyasha.mp4) | 기본 설정 영상과 같은 구간에서 윤곽과 배경의 흔들림 확인 |

<p align="center">
  <a href="results/unianimate_inuyasha.mp4"><img src="presentation/06.png" alt="UniAnimate 시연 초반과 후반의 외형 비교" width="100%"></a>
</p>

**관찰 결과**　Champ에서는 동작을 따라가는 동안 프레임 사이의 떨림이 관찰됐다. 공개된 FreeNoise 적용 예시에서도 떨림이 남았다. UniAnimate의 일부 긴 시연에서는 후반부에 얼굴 형태가 달라졌다. 시연마다 인물과 동작이 달라 모델 구조가 떨림이나 외형 변화에 미치는 영향은 따로 추정하기 어렵다.

### 비교 실험의 해석 범위

- **모델 간 비교**　팀 발표의 수치 표는 원 논문의 벤치마크를 인용했다. 위 영상은 팀이 직접 생성한 정성 비교 자료다.
- **노이즈 초기화**　[실험 코드](3d/noise.py)에서 프레임 수가 기본 윈도 크기(24) 이하면 FreeNoise는 독립 노이즈와 동일한 경로로 실행된다. 긴 시퀀스 실험은 프레임 수와 윈도 크기, 시드를 함께 기록해야 한다.
- **후속 실험 제안**　같은 참조 이미지와 동작 영상으로 입력을 고정한 뒤 가이드 방식과 노이즈 초기화 방식을 분리해 비교한다. [발표 10쪽](presentation/10.png)

## 실험 조건

| 구현 | 동작 정보 | 확인한 항목 |
| --- | --- | --- |
| [Moore-AnimateAnyone](2d/README.md) | DWPose 2D 관절 좌표 | 회전과 가림이 있는 구간의 관절 위치 |
| [Champ](3d/README.md) | SMPL 기반 깊이·표면 법선·부위 구분과 포즈 | 신체 윤곽과 프레임 사이의 떨림 |
| [UniAnimate](unianimate/README.md) | DWPose와 비디오 확산 모델 | 긴 동작에서 참조 인물의 얼굴과 옷이 유지되는 구간 |

## 빠른 시작

<kbd>Python</kbd> <kbd>PyTorch</kbd> <kbd>Gradio</kbd>

각 예시는 저장소 최상위 폴더에서 시작한다. 서브모듈과 모델별 의존성은 [2D](2d/README.md), [3D](3d/README.md), [UniAnimate](unianimate/README.md)의 설치 절차를 따른다.

```bash
git submodule update --init --recursive
```

**2D (Moore-AnimateAnyone)**
```bash
cd 2d
python download_weights.py                                   # 가중치 ~15GB → ./weights
python run.py --ref character.png --video driving.mp4 --out result.mp4
python run.py --ref character.png --video driving.mp4 --out result_fn.mp4 --noise freenoise -L 48
```

**3D (Champ)**　`--video`에 SMPL 가이드 폴더 경로를 지정한다.
```bash
cd 3d
python download_weights.py
python run.py --ref character.png --video example_data/motions/motion-01 --out result.mp4
```

**UniAnimate**　가중치를 준비하고 참조 이미지에 맞춰 포즈를 정렬한 뒤 추론한다.
```bash
cd unianimate/UniAnimate
python run_align_pose.py --ref_name data/images/ref.jpg --source_video_paths data/videos/clip.mp4 --saved_pose_dir data/saved_pose/ref_clip
python inference.py --cfg configs/UniAnimate_infer_my.yaml
```

저장소 최상위 폴더에서 `python run_gradio.py`를 실행하면 Gradio 데모를 열 수 있다.

## Colab 노트북

### 2D Baseline (Moore-AnimateAnyone)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/goldkangsan/anime-action-scene/blob/main/colab_2d_baseline.ipynb)

### 3D Champ

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/goldkangsan/anime-action-scene/blob/main/colab_champ_inference.ipynb)

**실행 순서 (공통)**
```
셀 0 → 셀 1 → 셀 2 (pip 설치, 자동 재시작)
→ 셀 0 → 셀 1 → 셀 3 (import 테스트) → 이후 순서대로
```

## 노이즈 초기화 조건 (`--noise`)

초기 latent noise `(B, C, F, H/8, W/8)`의 프레임 축 `F`를 채우는 방식만 교체한다.
[2D](2d/noise.py)와 [3D](3d/noise.py)의 `prepare_latents`에서 초기 노이즈를 구성한다.

| 전략 | 방식 | 특징 |
|---|---|---|
| `iid` (기본) | 프레임마다 독립적으로 샘플링 | 인접 프레임에 다른 초기값 부여 |
| `repeat` | 첫 프레임의 노이즈를 전체에 복사 | 모든 프레임이 같은 초기값 공유 |
| `freenoise` | 이전 구간의 노이즈를 일부 섞어 재사용 | 윈도 크기를 초과하는 구간에서 적용 |

## 실험 환경

```
diffusers==0.24.0
transformers>=4.36.0,<4.40.0
huggingface_hub>=0.19.0,<0.23.0
accelerate
```

## 크레딧 · 라이선스

재현 기반: **Moore-AnimateAnyone · (원조) AnimateAnyone · Champ · AnimateDiff · DWPose · SMPL · Stable Diffusion**.
코드는 Apache-2.0(wrapper는 우리 것). 가중치 라이선스는 코드와 별개다 —
특히 SD1.5는 CreativeML OpenRAIL-M, SMPL body model은 별도 라이선스. 배포 전 각 모델 카드에서 최종 조건을 확인할 것.
