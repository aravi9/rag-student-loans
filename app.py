from api import app as fastapi_app
import uvicorn

app = fastapi_app


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
