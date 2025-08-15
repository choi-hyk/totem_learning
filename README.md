- Python 3.11 권장

## **1. 가상환경 생성**

```powershell
py -3.11 -m venv venv
.\venv\Scripts\activate
python -V
```

## **2. PyTorch CUDA 12.1 설치**

PyTorch는 전용 인덱스에서 설치해야 함

```powershell
pip install --upgrade pip
pip install -r requirements.torch.txt --index-url https://download.pytorch.org/whl/cu121
```

## **3. 나머지 의존성 설치**

```powershell
pip install -r requirements.txt
```
