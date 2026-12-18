## Окружение

Из корня распакованного комплекта:

```bash
conda env create -f environment.yml
conda activate hse-fastapi
```


## Пример .py


```bash
python -m uvicorn 01_hello:app --port 8000
```

Запросы:

```bash
curl http://localhost:8000/
curl http://localhost:8000/hello/Liza
curl "http://localhost:8000/add?a=10&b=20"
```

Последний ответ: {"result":30}.
