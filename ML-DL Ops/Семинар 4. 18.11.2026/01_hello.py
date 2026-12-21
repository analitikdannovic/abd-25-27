from fastapi import FastAPI
app = FastAPI()

@app.get("/")
def hello():
    return {"message": "Привет!"}

@app.get("/hello/{name}")
def hello_name(name: str):
    return {"message": f"Привет, {name}!"}

@app.get("/add")
def add(a: int, b: int):
    return {"result": a + b}
